import { type MutableRefObject, type RefObject, useMemo, useRef } from "react";
import { edgeTarget } from "../../data/edge";
import { computeTerritory, TERRITORY_STEP } from "../../data/game";
import { positionAt, smoothForDisplay } from "../../data/load";
import type { PlayerView } from "../../data/match";
import type { Hud, StageCue, StoryScene } from "../../data/storyScenes";
import { formatClock } from "../../data/trust";
import type { MatchData, Track } from "../../data/types";
import { heatFor, paintHeat } from "../../lib/heat";
import { clamp, easeInOutCubic, easeOutCubic, follow, lerp } from "../../lib/motion";
import { COLORS, drawPitch, fitPitch, kitColor, lightPool, type PitchView, vignette, youMark } from "../../lib/pitch";
import { type Engine, type TransitionName, transitionProgress } from "../../lib/storyEngine";
import { prepare, useElementSize } from "../../lib/canvas";

// One pitch at night for the whole story. Every scene is a state of this world (the light,
// who is lit, the colours on the turf, where the camera is), and the stage glides from one
// to the next, so a scene change reads as a camera move rather than a new page. The named
// transitions add the cut itself: floodlights warming up, flying into you, a team-colour
// wash, a slammed number, a chalk line, pulling back to your line of matches.

export interface StageHandle {
  draw: (dt: number) => void;
}

type Vals = Omit<StageCue, "replay" | "trail" | "trailSpan" | "ball"> & { ball: number };

/** How dark each cut dips at its midpoint, where the scene underneath changes. */
const DIP: Record<TransitionName, number> = {
  daybreak: 0.95,
  "portal-in": 0.55,
  wash: 0.18,
  rise: 0.45,
  line: 0.3,
  slam: 0.12,
  flaps: 0.4,
  "portal-out": 0.22,
  cut: 1,
};

const hex = (c: string): [number, number, number] => [parseInt(c.slice(1, 3), 16), parseInt(c.slice(3, 5), 16), parseInt(c.slice(5, 7), 16)];
const easeInCubic = (t: number) => t * t * t;
const VISIBLE_ROLES = new Set(["player", "player_review", "player_unreported", "keeper"]);

/** Floodlights coming on: a few stutters, then steady. */
function flicker(t: number): number {
  if (t < 0.08) return 0.7;
  if (t < 0.16) return 0.08;
  if (t < 0.3) return 0.9;
  if (t < 0.37) return 0.3;
  if (t < 0.5) return 0.85;
  return 1;
}

/** Where the pitch sits: centred in the space between the top bar and the words. */
function pitchBox(w: number, h: number, wordsTop: number): { x: number; y: number; w: number; h: number } {
  const bw = Math.min(w - 24, 620);
  const top = 92;
  const bottom = Math.max(top + 150, Math.min(h - 120, wordsTop - 24));
  const bh = Math.min(bottom - top, h * 0.5);
  return { x: (w - bw) / 2, y: top + (bottom - top - bh) / 2, w: bw, h: bh };
}

/** Dots on your line of matches, where the pitch pulls back to: today's dot and the next one sit mid-screen. */
function seasonLayout(w: number, y: number, matchNo: number) {
  const gap = Math.min(64, (w - 48) / 5);
  const slots = 6;
  const here = Math.min(slots - 2, Math.max(0, matchNo - 1));
  const xs = Array.from({ length: slots }, (_, i) => w / 2 + (i - here - 0.5) * gap);
  return { y, gap, slots, here, xs, dot: 34, left: 20, right: w - 20 };
}

export function StoryStage({
  data,
  view,
  scenes,
  engine,
  hud,
  words,
  handle,
  reduced,
  matchNo,
}: {
  data: MatchData;
  view: PlayerView;
  scenes: StoryScene[];
  engine: MutableRefObject<Engine>;
  hud: RefObject<HTMLElement | null>;
  /** the words' column: the pitch keeps clear of it */
  words: RefObject<HTMLElement | null>;
  handle: MutableRefObject<StageHandle | null>;
  reduced: boolean;
  matchNo: number;
}) {
  const wrap = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const size = useElementSize(wrap);
  const match = data.bundle.match;
  const field = match.field;

  const world = useMemo(() => {
    const territory = computeTerritory(data);
    const heat = document.createElement("canvas");
    paintHeat(heatFor(view.track, field), heat);
    const wash = document.createElement("canvas");
    wash.width = territory.nx;
    wash.height = territory.ny;
    const trail = smoothForDisplay(view.track, 3);
    // your ground covered up to each sample, scaled so it ends on the number the report shows
    const step = view.analysis.step;
    const cum = new Float32Array(step.length);
    let run = 0;
    for (let i = 0; i < step.length; i++) {
      if (Number.isFinite(step[i])) run += step[i];
      cum[i] = run;
    }
    const reported = typeof view.report.metrics.distance.value === "number" ? view.report.metrics.distance.value : null;
    const scale = reported && run > 0 ? reported / run : 1;
    const others = data.tracks
      .filter((t) => t.key !== view.report.key && (VISIBLE_ROLES.has(t.role) || t.role === "official"))
      .map((t) => ({ ...t, ...smoothForDisplay(t, 3) }));
    const colour = (t: Track) => (t.role === "official" ? COLORS.neutral : t.team ? kitColor(data.bundle.teams[t.team].kit) : COLORS.neutral);
    const teamA = hex(kitColor(data.bundle.teams.team_a.kit));
    const teamB = hex(kitColor(data.bundle.teams.team_b.kit));
    return { territory, heat, wash, trail, cum, scale, others, colour, teamA, teamB, target: edgeTarget(view.edge, field) };
  }, [data, view, field]);

  const st = useRef({
    v: { light: 0, lines: 0, crowd: 0, you: 0, territory: 0, heat: 0, ball: 0, target: 0, zoom: 1, lengths: 0, season: 0 } as Vals,
    matchT: 0,
    loopT: 0,
    beatKey: "",
    rise: 10,
    shake: 10,
    flash: 0,
    seenTrans: null as object | null,
    focus: null as { x: number; y: number } | null,
    hudText: "",
    clockT: 0,
    wordsTop: 0,
  });

  const drawFrame = (dt: number) => {
    const c = canvas.current;
    if (!c || size.w === 0) return;
    const ctx = prepare(c, size);
    if (!ctx) return;
    const e = engine.current;
    const scene = scenes[e.scene];
    const beat = scene.beats[e.beat];
    const cueNow = beat.cue;
    const p = e.p[e.beat] ?? 0;
    const s = st.current;
    const { w, h } = size;
    s.clockT += dt;

    // ---- the replay clock
    const key = `${e.scene}:${e.beat}`;
    if (key !== s.beatKey) {
      s.beatKey = key;
      s.loopT = 0;
    }
    let speedFactor = 1;
    if (cueNow.replay) {
      const r = cueNow.replay;
      if (r.mode === "beat") {
        s.matchT = lerp(r.from, r.to, easeInOutCubic(clamp(p, 0, 1)));
        speedFactor = (r.to - r.from) / Math.max(0.5, beat.dur);
      } else {
        s.loopT += dt * (r.speed ?? 1);
        const span = Math.max(0.5, r.to - r.from);
        s.matchT = r.from + (s.loopT % span);
        speedFactor = r.speed ?? 1;
      }
    }
    const matchT = clamp(s.matchT, 0, match.duration_s);

    // ---- glide every value toward this beat's cue
    const tr = e.trans;
    const tp = transitionProgress(e) ?? 0;
    if (tr && tr !== s.seenTrans && tr.switched) {
      s.seenTrans = tr;
      if (tr.name === "slam" && !tr.reverse && !reduced) {
        s.shake = 0;
        s.flash = 0.22;
      }
    }
    const v = s.v;
    const wasDark = v.light < 0.12;
    const quick = reduced ? 1 : follow(0.075, dt);
    const slow = reduced ? 1 : follow(0.045, dt);
    const targets: Vals = {
      light: cueNow.light,
      lines: cueNow.lines,
      crowd: cueNow.crowd,
      you: cueNow.you,
      territory: cueNow.territory,
      heat: cueNow.heat,
      ball: cueNow.ball === "none" ? 0 : 1,
      target: cueNow.target,
      zoom: cueNow.zoom,
      lengths: cueNow.lengths > 0 ? 1 : 0,
      season: cueNow.season,
    };
    (Object.keys(targets) as (keyof Vals)[]).forEach((k) => {
      const rate = k === "light" || k === "lines" || k === "season" ? slow : quick;
      v[k] = lerp(v[k], targets[k], rate);
    });
    if (wasDark && cueNow.light > 0.5 && !reduced) s.rise = 0;
    s.rise += dt;
    s.shake += dt;
    s.flash = Math.max(0, s.flash - dt * 1.2);
    const light = v.light * (s.rise < 0.6 ? flicker(s.rise) : 1);

    // ---- camera: the pitch glides to fill whatever room the words leave
    const top = words.current ? words.current.getBoundingClientRect().top : h * 0.62;
    s.wordsTop = s.wordsTop ? lerp(s.wordsTop, top, reduced ? 1 : follow(0.06, dt)) : top;
    const box = pitchBox(w, h, s.wordsTop);
    const v0: PitchView = (() => {
      const f = fitPitch(box.w, box.h, field, 6);
      return { ...f, ox: f.ox + box.x, oy: f.oy + box.y };
    })();
    const cx = v0.ox + v0.w / 2;
    const cy = v0.oy + v0.h / 2;
    const P = (x: number, y: number) => ({ x: v0.ox + x * v0.s, y: v0.oy + y * v0.s });
    const yourT =
      cueNow.trail === "grow"
        ? lerp(cueNow.trailSpan[0], cueNow.trailSpan[1], easeInOutCubic(clamp(p, 0, 1)))
        : cueNow.trail === "full"
          ? cueNow.trailSpan[1]
          : matchT;
    const yourPos = positionAt(view.track, yourT, data.hz) ?? (view.analysis.avg ? [view.analysis.avg.x, view.analysis.avg.y] : null);
    const want = yourPos ? P(yourPos[0], yourPos[1]) : { x: cx, y: cy };
    s.focus = s.focus ? { x: lerp(s.focus.x, want.x, quick), y: lerp(s.focus.y, want.y, quick) } : want;
    let zoom = v.zoom;
    if (tr && tr.name === "portal-in" && !reduced) {
      zoom *= tp < 0.5 ? lerp(1, 2.6, easeInCubic(tp * 2)) : lerp(0.72, 1, easeOutCubic((tp - 0.5) * 2));
    }
    const k = clamp((zoom - 1) / 0.6, 0, 1);
    const fx = s.focus.x;
    const fy = s.focus.y;
    const tx = lerp(fx, cx, k);
    const ty = lerp(fy, cy, k);

    // the pull-back: the whole pitch shrinks into today's dot on your line of matches
    const season = seasonLayout(w, box.y + box.h / 2, matchNo);
    const se = easeInOutCubic(clamp(v.season, 0, 1));
    const sScale = lerp(1, season.dot / v0.w, se);
    const sx = lerp(cx, season.xs[season.here], se);
    const sy = lerp(cy, season.y, se);

    // the lengths: the pitch becomes the first of many
    const lengthsN = cueNow.lengths || 0;
    const le = easeInOutCubic(clamp(v.lengths, 0, 1));
    const grid = lengthsN > 0 ? lengthsGrid(w, h, lengthsN, field.length_m / field.width_m) : null;
    const l0 = grid ? grid.tiles[0] : null;
    const lScale = l0 ? lerp(1, l0.w / v0.w, le) : 1;
    const lx = l0 ? lerp(cx, l0.x + l0.w / 2, le) : cx;
    const ly = l0 ? lerp(cy, l0.y + l0.h / 2, le) : cy;

    // ---- paint
    ctx.fillStyle = COLORS.dusk;
    ctx.fillRect(0, 0, w, h);
    const shakeAmp = s.shake < 0.35 ? (1 - s.shake / 0.35) * 7 : 0;
    ctx.save();
    if (shakeAmp > 0) ctx.translate((Math.random() - 0.5) * shakeAmp, (Math.random() - 0.5) * shakeAmp);

    ctx.save();
    // season and lengths act on the pitch as a whole; the camera acts inside it
    ctx.translate(sx + (lx - cx) * (1 - se), sy + (ly - cy) * (1 - se));
    ctx.scale(sScale * lScale, sScale * lScale);
    ctx.translate(-cx, -cy);
    ctx.translate(tx, ty);
    ctx.scale(zoom, zoom);
    ctx.translate(-fx, -fy);
    const unit = 1 / (zoom * sScale * lScale);

    // floodlight pools off the corners
    if (light > 0.01) {
      const r = v0.w * 0.62;
      for (const [x, y] of [
        [v0.ox - v0.w * 0.06, v0.oy - v0.h * 0.1],
        [v0.ox + v0.w * 1.06, v0.oy - v0.h * 0.1],
        [v0.ox - v0.w * 0.06, v0.oy + v0.h * 1.1],
        [v0.ox + v0.w * 1.06, v0.oy + v0.h * 1.1],
      ])
        lightPool(ctx, x, y, r, light * 0.5 * (1 - le) * (1 - se));
    }
    // turf, then the markings drawn in from the centre spot
    drawPitch(ctx, v0, field, { grass: light * 0.9, lines: 0 });
    if (v.lines > 0.01) {
      ctx.save();
      const half = (v0.w / 2 + 8) * easeOutCubic(clamp(v.lines, 0, 1));
      ctx.beginPath();
      ctx.rect(cx - half, v0.oy - 20, half * 2, v0.h + 40);
      ctx.clip();
      drawPitch(ctx, v0, field, { grass: 0, lines: 0.24 * Math.max(0.25, light) });
      ctx.restore();
    }

    // each team's colour over the ground it held at this moment
    if (v.territory > 0.01) {
      const T = world.territory;
      const pos = (matchT * data.hz) / TERRITORY_STEP;
      const i0 = clamp(Math.floor(pos), 0, T.frames.length - 1);
      const i1 = Math.min(T.frames.length - 1, i0 + 1);
      const mix = pos - i0;
      const wctx = world.wash.getContext("2d");
      if (wctx) {
        const img = wctx.createImageData(T.nx, T.ny);
        const a = T.frames[i0];
        const b = T.frames[i1];
        for (let q = 0; q < a.length; q++) {
          const val = a[q] + (b[q] - a[q]) * mix;
          const col = val >= 0 ? world.teamA : world.teamB;
          const alpha = clamp((Math.abs(val) - 0.08) / 0.6, 0, 1);
          img.data[q * 4] = col[0];
          img.data[q * 4 + 1] = col[1];
          img.data[q * 4 + 2] = col[2];
          img.data[q * 4 + 3] = Math.round(alpha * 200);
        }
        wctx.putImageData(img, 0, 0);
        ctx.save();
        if (tr && tr.name === "wash" && tr.switched && !reduced) {
          // the wash floods in from your end
          const reveal = easeInOutCubic(clamp((tp - 0.5) * 2, 0, 1));
          ctx.beginPath();
          ctx.rect(v0.ox - 2, v0.oy - 2, (v0.w + 4) * reveal, v0.h + 4);
          ctx.clip();
        }
        ctx.globalAlpha = v.territory * 0.62 * Math.max(0.3, light);
        ctx.imageSmoothingEnabled = true;
        ctx.drawImage(world.wash, v0.ox, v0.oy, v0.w, v0.h);
        ctx.restore();
      }
    }

    // where you played, rising off the turf
    if (v.heat > 0.01) {
      ctx.save();
      ctx.globalAlpha = clamp(v.heat, 0, 1) * 0.95;
      ctx.imageSmoothingEnabled = true;
      ctx.globalCompositeOperation = "lighter";
      const lift = (1 - easeOutCubic(clamp(v.heat, 0, 1))) * 18 * unit;
      ctx.drawImage(world.heat, v0.ox, v0.oy + lift, v0.w, v0.h);
      ctx.restore();
    }

    // the next edge's part of the pitch, marked in chalk-lime
    if (v.target > 0.01 && world.target.kind !== "none") {
      const ranges: [number, number][] =
        world.target.kind === "band" ? [[world.target.from, world.target.to]] : world.target.kind === "bands" ? world.target.ranges : [];
      ctx.save();
      for (const [from, to] of ranges) {
        const y0 = v0.oy + from * v0.s;
        const y1 = v0.oy + to * v0.s;
        ctx.fillStyle = `rgba(215,255,83,${0.11 * v.target})`;
        ctx.fillRect(v0.ox, y0, v0.w, y1 - y0);
        ctx.setLineDash([6 * unit, 6 * unit]);
        ctx.lineDashOffset = -s.clockT * 14 * unit;
        ctx.strokeStyle = `rgba(215,255,83,${0.75 * v.target})`;
        ctx.lineWidth = 1.4 * unit;
        ctx.strokeRect(v0.ox + 1 * unit, y0, v0.w - 2 * unit, y1 - y0);
      }
      ctx.restore();
    }

    // everyone else: a dot each, with a comet tail when the match runs fast
    if (v.crowd > 0.01 && light > 0.02) {
      const tail = speedFactor > 3 ? clamp(speedFactor * 0.12, 0.8, 18) : 0;
      for (const t of world.others) {
        const at = positionAt(t, matchT, data.hz);
        if (!at) continue;
        const col = world.colour(t);
        const alpha = v.crowd * Math.min(1, light) * (t.role === "official" ? 0.45 : 1);
        if (tail > 0) {
          // a long exposure: faint where they were, brighter where they've just been
          const i1 = Math.floor(matchT * data.hz);
          const i0 = Math.max(0, Math.floor((matchT - tail) * data.hz));
          const stride = Math.max(1, Math.floor((i1 - i0) / 40));
          const mid = i0 + Math.floor((i1 - i0) * 0.6);
          ctx.strokeStyle = col;
          ctx.lineWidth = 1.5 * unit;
          ctx.lineJoin = "round";
          for (const [from, a] of [
            [i0, 0.13],
            [mid, 0.3],
          ] as const) {
            ctx.beginPath();
            let pen = false;
            for (let i = from; i <= i1; i += stride) {
              const x = t.x[i];
              if (!Number.isFinite(x)) {
                pen = false;
                continue;
              }
              const q = P(x, t.y[i]);
              if (pen) ctx.lineTo(q.x, q.y);
              else ctx.moveTo(q.x, q.y);
              pen = true;
            }
            ctx.globalAlpha = alpha * a;
            ctx.stroke();
          }
        }
        const q = P(at[0], at[1]);
        ctx.globalAlpha = alpha;
        ctx.fillStyle = col;
        ctx.beginPath();
        ctx.arc(q.x, q.y, Math.max(2.4 * unit, v0.s * 0.42), 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.globalAlpha = 1;
    }

    // the ball: white, floodlight-coloured, never lime (lime is you)
    if (v.ball > 0.01 && cueNow.ball !== "none") {
      const ball = data.ball;
      const from = cueNow.ball === "spell" && cueNow.replay ? cueNow.replay.from : Math.max(0, matchT - clamp(speedFactor * 0.45, 1.2, 40));
      const i0 = Math.max(0, Math.floor(from * data.hz));
      const i1 = Math.min(ball.x.length - 1, Math.floor(matchT * data.hz));
      ctx.save();
      for (let i = i0; i <= i1; i += cueNow.ball === "spell" ? 1 : Math.max(1, Math.floor((i1 - i0) / 60))) {
        const x = ball.x[i];
        if (!Number.isFinite(x)) continue;
        const q = P(x, ball.y[i]);
        const age = (i1 - i) / Math.max(1, i1 - i0);
        ctx.globalAlpha = v.ball * Math.min(1, light + 0.2) * (cueNow.ball === "spell" ? 0.75 : 0.65 * (1 - age));
        ctx.fillStyle = COLORS.chalk;
        ctx.beginPath();
        ctx.arc(q.x, q.y, 1.15 * unit, 0, Math.PI * 2);
        ctx.fill();
      }
      const now = positionAt(ball, matchT, data.hz);
      if (now) {
        const q = P(now[0], now[1]);
        ctx.globalAlpha = v.ball;
        ctx.globalCompositeOperation = "lighter";
        const g = ctx.createRadialGradient(q.x, q.y, 0, q.x, q.y, 9 * unit);
        g.addColorStop(0, "rgba(255,250,236,0.85)");
        g.addColorStop(1, "rgba(255,250,236,0)");
        ctx.fillStyle = g;
        ctx.beginPath();
        ctx.arc(q.x, q.y, 9 * unit, 0, Math.PI * 2);
        ctx.fill();
        ctx.globalCompositeOperation = "source-over";
        ctx.fillStyle = "#fffaf0";
        ctx.beginPath();
        ctx.arc(q.x, q.y, 2.2 * unit, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    }

    // you: your line, then you
    if (cueNow.trail !== "none" && v.you > 0.01) {
      const span = cueNow.trailSpan;
      const end = cueNow.trail === "grow" ? yourT : span[1];
      const i0 = Math.max(0, Math.floor(span[0] * data.hz));
      const i1 = Math.min(world.trail.x.length - 1, Math.floor(end * data.hz));
      const stride = Math.max(1, Math.floor((i1 - i0) / 1400));
      ctx.save();
      ctx.beginPath();
      let pen = false;
      for (let i = i0; i <= i1; i += stride) {
        const x = world.trail.x[i];
        if (!Number.isFinite(x)) {
          pen = false;
          continue;
        }
        const q = P(x, world.trail.y[i]);
        if (pen) ctx.lineTo(q.x, q.y);
        else ctx.moveTo(q.x, q.y);
        pen = true;
      }
      ctx.lineJoin = "round";
      ctx.lineCap = "round";
      ctx.strokeStyle = COLORS.you;
      ctx.globalAlpha = 0.14 * v.you;
      ctx.lineWidth = 6 * unit;
      ctx.stroke();
      ctx.globalAlpha = 0.85 * v.you;
      ctx.lineWidth = 1.5 * unit;
      ctx.stroke();
      ctx.restore();
    }
    if (yourPos && v.you > 0.01 && light > 0.02) {
      const q = P(yourPos[0], yourPos[1]);
      youMark(ctx, q.x, q.y, Math.max(3.2 * unit, v0.s * 0.5), v.you * Math.min(1, light + 0.15));
    }
    ctx.restore();

    // the other lengths, piling up: slowly, then all at once
    if (grid && le > 0.02) {
      // a long run piles up slowly, then all at once; a few lengths simply arrive one by one
      const reveal = clamp(p * 1.15, 0, 1);
      const shown = Math.round(lengthsN * (lengthsN > 12 ? easeInCubic(reveal) : reveal));
      ctx.save();
      for (let i = 1; i < grid.tiles.length; i++) {
        const t = grid.tiles[i];
        const a = clamp(shown - i + 1, 0, 1) * le;
        if (a <= 0) continue;
        ctx.globalAlpha = a;
        ctx.strokeStyle = i < 3 ? "rgba(215,255,83,0.7)" : "rgba(232,237,240,0.42)";
        ctx.lineWidth = 1;
        ctx.strokeRect(t.x, t.y, t.w, t.h);
        ctx.beginPath();
        ctx.moveTo(t.x + t.w / 2, t.y);
        ctx.lineTo(t.x + t.w / 2, t.y + t.h);
        ctx.stroke();
      }
      ctx.restore();
      s.hudText = writeHud(hud, s.hudText, `×${Math.max(1, shown)}`);
    }

    // your line of matches: past, here, next
    if (se > 0.02) {
      ctx.save();
      ctx.globalAlpha = se;
      ctx.strokeStyle = "rgba(232,237,240,0.18)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(Math.max(season.left, season.xs[0] - season.gap), season.y);
      ctx.lineTo(season.right, season.y);
      ctx.stroke();
      ctx.font = "500 10px 'Geist Mono Variable', ui-monospace, monospace";
      ctx.textAlign = "center";
      season.xs.forEach((x, i) => {
        const n = matchNo - season.here + i;
        if (n < 1 || x < season.left + 6 || x > season.right - 6) return;
        if (i === season.here) {
          ctx.strokeStyle = "rgba(215,255,83,0.9)";
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.arc(x, season.y, season.dot * 0.72, 0, Math.PI * 2);
          ctx.stroke();
        } else if (i === season.here + 1) {
          const pulse = 0.5 + 0.5 * Math.sin(s.clockT * 3);
          ctx.setLineDash([3, 4]);
          ctx.strokeStyle = `rgba(232,237,240,${0.35 + 0.35 * pulse})`;
          ctx.beginPath();
          ctx.arc(x, season.y, 7 + pulse * 1.5, 0, Math.PI * 2);
          ctx.stroke();
          ctx.setLineDash([]);
        } else {
          ctx.fillStyle = i < season.here ? "rgba(232,237,240,0.7)" : "rgba(232,237,240,0.16)";
          ctx.beginPath();
          ctx.arc(x, season.y, i < season.here ? 4 : 2.5, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.fillStyle = i === season.here ? "rgba(215,255,83,0.95)" : "rgba(232,237,240,0.45)";
        ctx.fillText(String(n).padStart(2, "0"), x, season.y + season.dot * 0.72 + 16);
      });
      ctx.restore();
    }

    ctx.restore();

    // a chalk line sweeps across on the "line" cut
    if (tr && tr.name === "line" && !reduced) {
      const x = lerp(-20, w + 20, easeInOutCubic(tp));
      const g = ctx.createLinearGradient(x - 60, 0, x + 6, 0);
      g.addColorStop(0, "rgba(215,255,83,0)");
      g.addColorStop(1, "rgba(215,255,83,0.22)");
      ctx.fillStyle = g;
      ctx.fillRect(x - 60, 0, 66, h);
      ctx.fillStyle = "rgba(240,255,200,0.85)";
      ctx.fillRect(x, 0, 1.5, h);
    }

    vignette(ctx, w, h, 0.62);
    if (tr) {
      const d = 1 - Math.abs(2 * tp - 1);
      const dip = d * d * (3 - 2 * d) * DIP[tr.name] * (reduced ? 0 : 1);
      if (dip > 0.003) {
        ctx.fillStyle = `rgba(6,9,11,${dip})`;
        ctx.fillRect(0, 0, w, h);
      }
    }
    if (s.flash > 0.003) {
      ctx.fillStyle = `rgba(255,252,240,${s.flash})`;
      ctx.fillRect(0, 0, w, h);
    }

    // the counter in the corner
    if (!(grid && le > 0.02)) s.hudText = writeHud(hud, s.hudText, hudText(beat.hud, matchT, yourT, cueNow.trail === "grow"));
  };

  const hudText = (hudSpec: Hud, matchT: number, yourT: number, yourClock: boolean): string => {
    switch (hudSpec.kind) {
      case "text":
        return hudSpec.text;
      case "clock":
        return formatClock(yourClock ? yourT : matchT);
      case "metres": {
        const i = clamp(Math.floor(yourT * data.hz), 0, world.cum.length - 1);
        const m = Math.round((world.cum[i] * world.scale) / 10) * 10;
        return `${m.toLocaleString("en-GB")} M`;
      }
      case "share": {
        const arc = view.context.arc;
        const i = clamp(Math.floor(matchT * arc.hz), 0, arc.share.length - 1);
        return `${Math.round((arc.share[i] ?? 0.5) * 100)}% YOURS`;
      }
      case "lengths":
        return "×1";
    }
  };

  handle.current = { draw: drawFrame };

  return (
    <div ref={wrap} className="cs-stage" style={{ viewTransitionName: "story-cover" }} aria-hidden="true">
      <canvas ref={canvas} className="cs-canvas" />
    </div>
  );
}

function writeHud(el: RefObject<HTMLElement | null>, last: string, next: string): string {
  if (next !== last && el.current) el.current.textContent = next;
  return next;
}

/** N little pitches, laid out like a contact sheet. */
function lengthsGrid(w: number, h: number, n: number, aspect: number) {
  const area = { x: 20, y: Math.max(84, h * 0.11), w: w - 40, h: Math.max(160, h * 0.46) };
  const cols = n <= 4 ? n : Math.max(1, Math.min(n, Math.ceil(Math.sqrt((n * area.w) / (area.h * aspect)))));
  const rows = Math.ceil(n / cols);
  const cell = Math.min(area.w / cols, (area.h / rows) * aspect);
  const tw = cell * 0.84;
  const th = tw / aspect;
  const gx = area.x + (area.w - cols * cell) / 2;
  const gy = area.y + (area.h - rows * (cell / aspect)) / 2;
  const tiles = Array.from({ length: n }, (_, i) => {
    const r = Math.floor(i / cols);
    const c = i % cols;
    return { x: gx + c * cell + (cell - tw) / 2, y: gy + r * (cell / aspect) + (cell / aspect - th) / 2, w: tw, h: th };
  });
  return { tiles };
}
