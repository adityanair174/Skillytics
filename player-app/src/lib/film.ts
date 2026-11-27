import type { Span } from "../data/analysis";
import { edgeTarget } from "../data/edge";
import { positionAt, smoothForDisplay } from "../data/load";
import type { PlayerView } from "../data/match";
import { paceOf } from "../data/moments";
import { spanWords } from "../data/duration";
import { type Frame, buildStory } from "../data/story";
import { formatClock, formatSpeed, formatWorkRate, movementShown } from "../data/trust";
import type { MatchData } from "../data/types";
import { drawEdgeDiagram } from "./diagram";
import { heatFor, paintHeat } from "./heat";
import { clamp, easeInOutCubic, easeOutCubic, lerp, smoothstep } from "./motion";
import { COLORS, type PitchView, drawPitch, fitPitch, kitColor, lightPool, px, py, vignette, youMark } from "./pitch";

// The Match Film: a 9:16 video of the player's game, made to share. It is the story,
// cut down to its best lines, played over the top-down pitch. The privacy-safe version
// by design: no footage and no photos, so no one else's face is in it. The other
// players are dots. The next edge and the numbers stay out unless the player adds them.
// Every line comes from the story, so it passes the same trust gates as the app.

export const FILM_W = 1080;
export const FILM_H = 1920;
export const FILM_FPS = 30;

export interface FilmOptions {
  /** the name on the film, or null for "My game" */
  name: string | null;
  numbers: boolean;
  edge: boolean;
}

export type SceneKind = "title" | "match" | "moment" | "where" | "rhythm" | "numbers" | "edge" | "end";

export interface FilmScene {
  kind: SceneKind;
  start: number;
  end: number;
  kicker: string;
  lead: string;
  lit: string;
  sub: string;
  span?: Span;
  stats?: { value: string; label: string }[];
}

export interface FilmModel {
  scenes: FilmScene[];
  duration: number;
  /** top-right of every frame after the title, e.g. "ARJUN · GAME 4" */
  tag: string;
}

const LENGTH: Record<SceneKind, number> = { title: 3.4, match: 7.5, moment: 6.5, where: 6, rhythm: 5.5, numbers: 4.5, edge: 6, end: 4 };

export function buildFilm(data: MatchData, view: PlayerView, o: FilmOptions, story: Frame[] = buildStory(data, view)): FilmModel {
  const match = data.bundle.match;
  const frame = (kind: Frame["kind"]) => story.find((f) => f.kind === kind);
  const parts: Omit<FilmScene, "start" | "end">[] = [];
  const blank = { sub: "" };

  parts.push({ kind: "title", kicker: "Skillytics", lead: o.name ?? "My game", lit: match.title, sub: match.month });
  const open = frame("open");
  if (open) parts.push({ ...blank, kind: "match", kicker: `Your ${spanWords(match.duration_s)}`, lead: open.lead, lit: open.lit });
  const moment = frame("moment");
  if (moment?.clips[0]) parts.push({ ...blank, kind: "moment", kicker: "Your moment", lead: moment.lead, lit: moment.lit, span: moment.clips[0] });
  const where = frame("where");
  if (where && movementShown(view.report)) parts.push({ ...blank, kind: "where", kicker: "Where you played", lead: where.lead, lit: where.lit });
  const rhythm = frame("rhythm");
  if (rhythm) parts.push({ ...blank, kind: "rhythm", kicker: "Your rhythm", lead: rhythm.lead, lit: rhythm.lit });
  if (o.numbers) {
    const stats: { value: string; label: string }[] = [];
    const wr = formatWorkRate(view.report.metrics.work_rate);
    if (wr) stats.push({ value: `~${wr.value}`, label: "metres a minute" });
    const sp = formatSpeed(view.report.metrics.sustained_top_speed);
    if (sp) stats.push({ value: sp.kmh.replace(" km/h", ""), label: "km/h top speed" });
    if (stats.length) parts.push({ ...blank, kind: "numbers", kicker: "Your numbers", lead: "Estimates,", lit: "rounded.", stats });
  }
  if (o.edge && view.edge.id !== "baseline") parts.push({ ...blank, kind: "edge", kicker: "Next match", lead: view.edge.story[0], lit: view.edge.story[1] });
  const end = frame("end");
  parts.push({ ...blank, kind: "end", kicker: "", lead: end?.lead ?? `That's your ${match.title}.`, lit: end?.lit ?? "Every match adds a chapter." });

  let at = 0;
  const scenes = parts.map((p) => {
    const scene = { ...p, start: at, end: at + LENGTH[p.kind] };
    at = scene.end;
    return scene;
  });
  const tag = [o.name, match.title].filter(Boolean).join(" · ").toUpperCase();
  return { scenes, duration: at, tag };
}

/** Everything the frames draw from, worked out once. */
export interface FilmAssets {
  trail: { x: Float32Array; y: Float32Array };
  heat: HTMLCanvasElement | null;
  /** your pace in one-second bins, m/s */
  pace: number[];
  first: { x: number; y: number } | null;
}

export function prepareFilm(data: MatchData, view: PlayerView): FilmAssets {
  const field = data.bundle.match.field;
  let heat: HTMLCanvasElement | null = null;
  if (movementShown(view.report) && typeof document !== "undefined") {
    heat = document.createElement("canvas");
    paintHeat(heatFor(view.track, field), heat);
  }
  const pace: number[] = [];
  const step = Math.round(data.hz);
  for (let i = 0; i < view.analysis.speed.length; i += step) {
    let sum = 0;
    let n = 0;
    for (let k = i; k < Math.min(view.analysis.speed.length, i + step); k++) {
      const s = view.analysis.speed[k];
      if (Number.isFinite(s)) {
        sum += s;
        n += 1;
      }
    }
    pace.push(n ? sum / n : Number.NaN);
  }
  const i = view.track.x.findIndex((x) => Number.isFinite(x));
  return { trail: smoothForDisplay(view.track), heat, pace, first: i < 0 ? null : { x: view.track.x[i], y: view.track.y[i] } };
}

// ------------------------------------------------------------------ drawing

const SERIF = '"Fraunces Variable", Georgia, serif';
const SANS = '"Geist Variable", system-ui, sans-serif';
const MONO = '"Geist Mono Variable", ui-monospace, monospace';
const MARGIN = 72;
const PITCH_TOP = 820;
const PITCH_AREA = 760;
const PACE_FILL = { walk: "rgba(232,237,240,0.32)", jog: "rgba(215,255,83,0.5)", run: "rgba(215,255,83,0.88)", sprint: "#f4ffd0" } as const;

export const FILM_FONTS = [`420 80px ${SERIF}`, `600 30px ${SANS}`, `500 30px ${MONO}`];

function baseView(data: MatchData): PitchView {
  const v = fitPitch(FILM_W, PITCH_AREA, data.bundle.match.field, 60);
  return { ...v, oy: v.oy + PITCH_TOP };
}

function polyline(ctx: CanvasRenderingContext2D, v: PitchView, xs: Float32Array, ys: Float32Array, from: number, to: number) {
  ctx.beginPath();
  let pen = false;
  for (let i = Math.max(0, from); i <= Math.min(xs.length - 1, to); i++) {
    const x = xs[i];
    if (!Number.isFinite(x)) {
      pen = false;
      continue;
    }
    if (pen) ctx.lineTo(px(v, x), py(v, ys[i]));
    else ctx.moveTo(px(v, x), py(v, ys[i]));
    pen = true;
  }
  ctx.stroke();
}

/** The match at second `mt`: the others as dots, the ball, your trail and you in the light. */
function drawPlay(ctx: CanvasRenderingContext2D, data: MatchData, view: PlayerView, a: FilmAssets, v: PitchView, mt: number, trailFrom: number, k = 1) {
  const i = Math.floor(mt * data.hz);
  for (const tr of data.tracks) {
    if (tr.key === view.track.key || tr.role === "official") continue;
    const p = positionAt(tr, mt, data.hz);
    if (!p) continue;
    const kit = tr.team ? data.bundle.teams[tr.team].kit : null;
    ctx.fillStyle = kitColor(kit);
    ctx.globalAlpha = 0.75;
    ctx.beginPath();
    ctx.arc(px(v, p[0]), py(v, p[1]), 8 / k, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.globalAlpha = 1;
  const b = positionAt(data.ball, mt, data.hz);
  if (b) {
    ctx.fillStyle = "#ffffff";
    ctx.beginPath();
    ctx.arc(px(v, b[0]), py(v, b[1]), 5.5 / k, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.save();
  ctx.strokeStyle = COLORS.you;
  ctx.lineWidth = 5 / k;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.shadowColor = "rgba(215,255,83,0.6)";
  ctx.shadowBlur = 14;
  ctx.globalAlpha = 0.9;
  polyline(ctx, v, a.trail.x, a.trail.y, Math.floor(trailFrom * data.hz), i);
  ctx.restore();
  const me = positionAt(view.track, mt, data.hz);
  if (me) {
    lightPool(ctx, px(v, me[0]), py(v, me[1]), 170 / k, 0.9);
    youMark(ctx, px(v, me[0]), py(v, me[1]), 11 / k);
  }
}

function clock(ctx: CanvasRenderingContext2D, v: PitchView, mt: number, alpha: number) {
  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.font = `500 30px ${MONO}`;
  ctx.fillStyle = COLORS.chalkDim;
  ctx.textAlign = "right";
  ctx.fillText(formatClock(mt), v.ox + v.w, v.oy - 26);
  ctx.restore();
}

interface Run {
  text: string;
  color: string;
}

/** Words flowed into lines across two colours, the way the story sets "lead *lit*". */
function flow(ctx: CanvasRenderingContext2D, runs: Run[], max: number): Run[][] {
  const lines: Run[][] = [[]];
  let width = 0;
  const space = ctx.measureText(" ").width;
  for (const run of runs) {
    for (const word of run.text.split(/\s+/).filter(Boolean)) {
      const w = ctx.measureText(word).width;
      const line = lines[lines.length - 1];
      if (line.length && width + space + w > max) {
        lines.push([{ text: word, color: run.color }]);
        width = w;
      } else {
        line.push({ text: word, color: run.color });
        width += (line.length > 1 ? space : 0) + w;
      }
    }
  }
  return lines;
}

function drawLines(ctx: CanvasRenderingContext2D, lines: Run[][], x: number, y: number, lh: number, align: "left" | "center") {
  const space = ctx.measureText(" ").width;
  lines.forEach((line, li) => {
    const total = line.reduce((s, r, i) => s + ctx.measureText(r.text).width + (i ? space : 0), 0);
    let cx = align === "center" ? x - total / 2 : x;
    for (const r of line) {
      ctx.fillStyle = r.color;
      ctx.fillText(r.text, cx, y + li * lh);
      cx += ctx.measureText(r.text).width + space;
    }
  });
}

function sceneAt(model: FilmModel, t: number): FilmScene {
  return model.scenes.find((s) => t >= s.start && t < s.end) ?? model.scenes[model.scenes.length - 1];
}

export function drawFilm(ctx: CanvasRenderingContext2D, data: MatchData, view: PlayerView, model: FilmModel, a: FilmAssets, t: number): void {
  const field = data.bundle.match.field;
  const scene = sceneAt(model, t);
  const dur = scene.end - scene.start;
  const local = clamp(t - scene.start, 0, dur);
  const v = baseView(data);

  ctx.save();
  ctx.fillStyle = COLORS.dusk;
  ctx.fillRect(0, 0, FILM_W, FILM_H);
  const sky = ctx.createRadialGradient(FILM_W / 2, PITCH_TOP + PITCH_AREA / 2, 80, FILM_W / 2, PITCH_TOP + PITCH_AREA / 2, 900);
  sky.addColorStop(0, "rgba(255,233,184,0.07)");
  sky.addColorStop(1, "rgba(255,233,184,0)");
  ctx.fillStyle = sky;
  ctx.fillRect(0, 0, FILM_W, FILM_H);

  const fadeIn = smoothstep(0, 0.5, local);

  switch (scene.kind) {
    case "title": {
      const lit = smoothstep(0.2, 1.4, local);
      drawPitch(ctx, v, field, { grass: 0.25 + 0.4 * lit, lines: 0.06 + 0.14 * lit });
      if (a.first) {
        // the floodlight sweeps in from the touchline and finds you
        const e = easeInOutCubic(clamp((local - 0.3) / 1.8, 0, 1));
        const fx = lerp(v.ox - 120, px(v, a.first.x), e);
        const fy = lerp(v.oy + v.h + 60, py(v, a.first.y), e);
        lightPool(ctx, fx, fy, 260, 1.1);
        if (e > 0.96) youMark(ctx, px(v, a.first.x), py(v, a.first.y), 11, smoothstep(0.96, 1, e));
      }
      break;
    }
    case "match": {
      const mt = clamp((local - 0.3) / (dur - 0.8), 0, 1) * data.bundle.match.duration_s;
      drawPitch(ctx, v, field, { grass: 0.65, lines: 0.2 });
      drawPlay(ctx, data, view, a, v, mt, 0);
      clock(ctx, v, mt, fadeIn);
      break;
    }
    case "moment": {
      const span = scene.span ?? { start: 0, end: 10 };
      const mt = span.start + (span.end - span.start) * clamp((local - 0.8) / (dur - 1.4), 0, 1);
      // the camera leans in on where it happened
      let x0 = Infinity;
      let x1 = -Infinity;
      let y0 = Infinity;
      let y1 = -Infinity;
      for (let i = Math.floor(span.start * data.hz); i <= Math.min(a.trail.x.length - 1, Math.ceil(span.end * data.hz)); i++) {
        if (!Number.isFinite(a.trail.x[i])) continue;
        x0 = Math.min(x0, a.trail.x[i]);
        x1 = Math.max(x1, a.trail.x[i]);
        y0 = Math.min(y0, a.trail.y[i]);
        y1 = Math.max(y1, a.trail.y[i]);
      }
      const has = Number.isFinite(x0);
      const K = has ? clamp(Math.min(v.w / ((x1 - x0 + 12) * v.s), v.h / ((y1 - y0 + 12) * v.s)), 1, 1.8) : 1;
      const e = easeInOutCubic(clamp(local / 1.1, 0, 1));
      const k = lerp(1, K, e);
      const c = has ? { x: px(v, (x0 + x1) / 2), y: py(v, (y0 + y1) / 2) } : { x: v.ox + v.w / 2, y: v.oy + v.h / 2 };
      const A = { x: v.ox + v.w / 2, y: v.oy + v.h / 2 };
      ctx.save();
      ctx.beginPath();
      ctx.rect(v.ox, v.oy, v.w, v.h); // a camera crop inside the same frame
      ctx.clip();
      ctx.translate(lerp(0, A.x - K * c.x, e), lerp(0, A.y - K * c.y, e));
      ctx.scale(k, k);
      drawPitch(ctx, v, field, { grass: 0.65, lines: 0.2 });
      ctx.save();
      ctx.strokeStyle = "rgba(215,255,83,0.14)";
      ctx.lineWidth = 3 / k;
      polyline(ctx, v, a.trail.x, a.trail.y, 0, a.trail.x.length - 1);
      ctx.restore();
      drawPlay(ctx, data, view, a, v, mt, span.start, k);
      ctx.restore();
      clock(ctx, v, mt, fadeIn);
      break;
    }
    case "where": {
      drawPitch(ctx, v, field, { grass: 0.6, lines: 0.2 });
      ctx.save();
      ctx.strokeStyle = "rgba(215,255,83,0.16)";
      ctx.lineWidth = 2.5;
      polyline(ctx, v, a.trail.x, a.trail.y, 0, a.trail.x.length - 1);
      ctx.restore();
      if (a.heat) {
        const bloom = easeOutCubic(clamp((local - 0.3) / 2.6, 0, 1));
        ctx.save();
        ctx.globalAlpha = bloom;
        ctx.imageSmoothingEnabled = true;
        ctx.imageSmoothingQuality = "high";
        const grow = 0.94 + 0.06 * bloom;
        const w = v.w * grow;
        const h = v.h * grow;
        ctx.drawImage(a.heat, v.ox + (v.w - w) / 2, v.oy + (v.h - h) / 2, w, h);
        ctx.restore();
      }
      break;
    }
    case "rhythm": {
      drawPitch(ctx, v, field, { grass: 0.25, lines: 0.1 });
      const reveal = clamp((local - 0.4) / 3.2, 0, 1);
      const n = a.pace.length;
      const base = v.oy + v.h * 0.78;
      const bw = v.w / n;
      ctx.save();
      for (let i = 0; i < n; i++) {
        if (i / n > reveal) break;
        const s = a.pace[i];
        if (!Number.isFinite(s)) continue;
        const h = Math.max(6, Math.min(1, s / 7) * v.h * 0.62);
        ctx.fillStyle = PACE_FILL[paceOf(s)];
        ctx.fillRect(v.ox + i * bw + 1, base - h, Math.max(2, bw - 3), h);
      }
      ctx.strokeStyle = "rgba(232,237,240,0.25)";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(v.ox, base + 1);
      ctx.lineTo(v.ox + v.w, base + 1);
      ctx.stroke();
      ctx.globalAlpha = fadeIn;
      ctx.font = `600 26px ${SANS}`;
      const keys: [keyof typeof PACE_FILL, string][] = [["walk", "Walk"], ["jog", "Jog"], ["run", "Run"], ["sprint", "Sprint"]];
      let kx = v.ox;
      for (const [zone, label] of keys) {
        ctx.fillStyle = PACE_FILL[zone];
        ctx.fillRect(kx, base + 34, 22, 22);
        ctx.fillStyle = COLORS.chalkDim;
        ctx.fillText(label, kx + 32, base + 54);
        kx += 54 + ctx.measureText(label).width + 26;
      }
      ctx.restore();
      break;
    }
    case "numbers": {
      drawPitch(ctx, v, field, { grass: 0.2, lines: 0.08 });
      const stats = scene.stats ?? [];
      stats.forEach((s, i) => {
        const e = easeOutCubic(clamp((local - 0.3 - i * 0.35) / 0.8, 0, 1));
        const cx = stats.length === 1 ? FILM_W / 2 : FILM_W / 2 + (i === 0 ? -1 : 1) * 230;
        const cy = v.oy + v.h / 2 + (1 - e) * 30;
        ctx.save();
        ctx.globalAlpha = e;
        ctx.textAlign = "center";
        ctx.font = `420 170px ${SERIF}`;
        ctx.fillStyle = COLORS.you;
        ctx.fillText(s.value, cx, cy);
        ctx.font = `600 32px ${SANS}`;
        ctx.fillStyle = COLORS.chalk;
        ctx.fillText(s.label, cx, cy + 66);
        ctx.restore();
      });
      break;
    }
    case "edge": {
      ctx.save();
      ctx.translate(0, PITCH_TOP);
      drawEdgeDiagram(ctx, FILM_W, PITCH_AREA, {
        field,
        edge: view.edge,
        avg: view.analysis.avg,
        overlay: edgeTarget(view.edge, field),
        progress: easeInOutCubic(clamp((local - 0.6) / 1.6, 0, 1)),
        pad: 60,
        pulse: 0.5 + 0.5 * Math.sin(local * 2.2),
        background: false,
      });
      ctx.restore();
      break;
    }
    case "end": {
      const out = 1 - smoothstep(0, 0.8, local);
      if (out > 0.01) drawPitch(ctx, v, field, { grass: 0.65 * out, lines: 0.2 * out });
      break;
    }
  }

  vignette(ctx, FILM_W, FILM_H, 0.5);
  drawWords(ctx, model, scene, local, dur, t);
  ctx.restore();
}

function drawWords(ctx: CanvasRenderingContext2D, model: FilmModel, scene: FilmScene, local: number, dur: number, t: number) {
  const last = scene === model.scenes[model.scenes.length - 1];
  const inA = smoothstep(0, 0.55, local);
  const outA = last ? 1 : 1 - smoothstep(dur - 0.4, dur, local);
  const alpha = inA * outA;
  const rise = (1 - easeOutCubic(clamp(local / 0.7, 0, 1))) * 26;

  // the frame's furniture: wordmark and tag up top, the honesty line at the bottom
  if (scene.kind !== "title" && scene.kind !== "end") {
    const a = smoothstep(model.scenes[0].end, model.scenes[0].end + 0.6, t);
    ctx.save();
    ctx.globalAlpha = a;
    ctx.font = `500 26px ${MONO}`;
    ctx.fillStyle = COLORS.you;
    ctx.fillText("SKILLYTICS", MARGIN, 190);
    ctx.textAlign = "right";
    ctx.fillStyle = COLORS.chalkDim;
    ctx.fillText(model.tag, FILM_W - MARGIN, 190);
    ctx.textAlign = "center";
    ctx.font = `500 26px ${SANS}`;
    ctx.fillText("Estimated from two match cameras", FILM_W / 2, 1660);
    ctx.restore();
  }

  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.textBaseline = "alphabetic";
  if (scene.kind === "title") {
    ctx.textAlign = "left";
    ctx.font = `500 30px ${MONO}`;
    ctx.fillStyle = COLORS.you;
    ctx.fillText(scene.kicker.toUpperCase(), MARGIN, 360 + rise);
    ctx.font = `420 150px ${SERIF}`;
    const name = flow(ctx, [{ text: scene.lead, color: COLORS.chalk }], FILM_W - MARGIN * 2).slice(0, 2);
    drawLines(ctx, name, MARGIN, 520 + rise, 150, "left");
    const below = 520 + (name.length - 1) * 150 + 96 + rise;
    ctx.font = `420 64px ${SERIF}`;
    ctx.fillStyle = COLORS.you;
    ctx.fillText(scene.lit, MARGIN, below);
    ctx.font = `600 30px ${SANS}`;
    ctx.fillStyle = COLORS.chalkDim;
    ctx.fillText(scene.sub, MARGIN, below + 56);
  } else if (scene.kind === "end") {
    ctx.textAlign = "left";
    ctx.font = `420 92px ${SERIF}`;
    const lines = flow(ctx, [{ text: scene.lead, color: COLORS.chalk }, { text: scene.lit, color: COLORS.you }], FILM_W - MARGIN * 2);
    drawLines(ctx, lines, FILM_W / 2, 860 - (lines.length * 104) / 2 + rise, 104, "center");
    const mark = smoothstep(1, 1.8, local);
    ctx.globalAlpha = alpha * mark;
    ctx.textAlign = "center";
    ctx.font = `500 44px ${MONO}`;
    ctx.fillStyle = COLORS.you;
    ctx.letterSpacing = "14px";
    ctx.fillText("SKILLYTICS", FILM_W / 2 + 7, 1240);
    ctx.letterSpacing = "0px";
    ctx.font = `600 30px ${SANS}`;
    ctx.fillStyle = COLORS.chalkDim;
    ctx.fillText(model.tag, FILM_W / 2, 1300);
  } else {
    ctx.textAlign = "left";
    ctx.font = `500 28px ${MONO}`;
    ctx.fillStyle = COLORS.chalkDim;
    ctx.fillText(scene.kicker.toUpperCase(), MARGIN, 360 + rise);
    ctx.font = `420 80px ${SERIF}`;
    const lines = flow(ctx, [{ text: scene.lead, color: COLORS.chalk }, { text: scene.lit, color: COLORS.you }], FILM_W - MARGIN * 2).slice(0, 4);
    drawLines(ctx, lines, MARGIN, 470 + rise, 92, "left");
  }
  ctx.restore();
}
