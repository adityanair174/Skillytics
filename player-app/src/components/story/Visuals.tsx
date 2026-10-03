import { useEffect, useMemo, useRef, useState } from "react";
import type { Span } from "../../data/analysis";
import { type Session, sessionMinutes } from "../../data/edge";
import { computeTerritory, speedWave } from "../../data/game";
import type { Overlay } from "../../data/insights";
import { positionAt, smoothForDisplay } from "../../data/load";
import type { PlayerView } from "../../data/match";
import { dayLabel } from "../../data/plan";
import { formatClock, movementShown } from "../../data/trust";
import type { MatchData } from "../../data/types";
import { loadImage, prepare, supportsCanvasFilter, useElementSize } from "../../lib/canvas";
import { drawEdgeDiagram } from "../../lib/diagram";
import { type Prepared, prepareFrame } from "../../lib/frame";
import { type HeatGrid, accumulate, emptyHeat, heatFor, paintHeat } from "../../lib/heat";
import { easeInOutCubic, easeOutCubic, reducedMotionNow, useFrame } from "../../lib/motion";
import { COLORS, drawPitch, fitPitch, kitColor, lightPool, px, py, vignette, youMark } from "../../lib/pitch";
import { PitchCanvas } from "../PitchCanvas";

function useCanvas() {
  const wrap = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const size = useElementSize(wrap);
  return { wrap, canvas, size };
}

function avgOf(view: PlayerView) {
  return view.analysis.avg;
}

// ---------------------------------------------------------------- 01 · cold open

export function OpenVisual({ data, view }: { data: MatchData; view: PlayerView }) {
  const { wrap, canvas, size } = useCanvas();
  const [frame, setFrame] = useState<Prepared | null>(null);
  const layerRef = useRef<HTMLCanvasElement | null>(null);
  const t0 = useRef(performance.now());
  const person = data.bundle.claim.people.find((p) => p.key === view.report.key);

  useEffect(() => {
    let alive = true;
    loadImage(`${data.base}${data.bundle.claim.image}`).then((img) => alive && setFrame(prepareFrame(img)));
    return () => {
      alive = false;
    };
  }, [data]);

  useFrame(
    (_dt, now) => {
      const c = canvas.current;
      if (!c || !frame || size.w === 0) return;
      const ctx = prepare(c, size);
      if (!ctx) return;
      const W = size.w;
      const H = size.h;
      const s = Math.max(W / frame.w, H / frame.h) * 1.25;
      const box = person?.box ?? [frame.w / 2 - 20, frame.h / 2 - 40, frame.w / 2 + 20, frame.h / 2 + 40];
      const cx = ((box[0] + box[2]) / 2) * s;
      const cy = ((box[1] + box[3]) / 2) * s;
      const ox = Math.min(0, Math.max(W - frame.w * s, W / 2 - cx));
      const oy = Math.min(0, Math.max(H - frame.h * s, H / 2 - cy));
      ctx.fillStyle = "#0b1013";
      ctx.fillRect(0, 0, W, H);
      ctx.drawImage(frame.dark, ox, oy, frame.w * s, frame.h * s);
      // The light starts loose and wide, then settles on you.
      const k = reducedMotionNow() ? 1 : easeInOutCubic(Math.min(1, (now - t0.current) / 1800));
      const tx = cx + ox;
      const ty = cy + oy;
      const lx = W * 0.25 + (tx - W * 0.25) * k;
      const ly = H * 0.35 + (ty - H * 0.35) * k;
      const r = Math.max(46, (box[3] - box[1]) * s * (2.6 - 1.2 * k)) * (1 + 0.04 * Math.sin(now / 700));
      const layer = layerRef.current ?? document.createElement("canvas");
      layerRef.current = layer;
      const lctx = prepare(layer, size);
      if (lctx) {
        lctx.globalCompositeOperation = "source-over";
        lctx.clearRect(0, 0, W, H);
        lctx.drawImage(frame.lit, ox, oy, frame.w * s, frame.h * s);
        lctx.globalCompositeOperation = "destination-in";
        const g = lctx.createRadialGradient(lx, ly, 0, lx, ly, r);
        g.addColorStop(0, "rgba(0,0,0,1)");
        g.addColorStop(0.6, "rgba(0,0,0,0.85)");
        g.addColorStop(1, "rgba(0,0,0,0)");
        lctx.fillStyle = g;
        lctx.fillRect(0, 0, W, H);
        ctx.drawImage(layer, 0, 0, W, H);
      }
      lightPool(ctx, lx, ly, r * 1.1, 0.12);
      vignette(ctx, W, H, 0.65);
    },
    !!frame && size.w > 0,
  );

  return (
    <div ref={wrap} className="sv sv--photo">
      <canvas ref={canvas} role="img" aria-label="The camera frame from the match, with a light finding you in it." />
    </div>
  );
}

// ---------------------------------------------------------------- 02 · the game

export function GameVisual({ data, view, duration }: { data: MatchData; view: PlayerView; duration: number }) {
  const { wrap, canvas, size } = useCanvas();
  const small = useRef<HTMLCanvasElement | null>(null);
  const cursor = useRef<HTMLSpanElement>(null);
  const clockRef = useRef<HTMLSpanElement>(null);
  const territory = useMemo(() => computeTerritory(data), [data]);
  const start = useRef(performance.now());
  const field = data.bundle.match.field;
  const total = data.bundle.match.duration_s;
  const mine = view.report.team;
  const other = mine === "team_a" ? "team_b" : "team_a";
  const myColor = kitColor(data.bundle.teams[mine].kit);
  const theirColor = kitColor(data.bundle.teams[other].kit);
  const hex = (c: string) => [parseInt(c.slice(1, 3), 16), parseInt(c.slice(3, 5), 16), parseInt(c.slice(5, 7), 16)];
  const colA = hex(mine === "team_a" ? myColor : theirColor);
  const colB = hex(mine === "team_b" ? myColor : theirColor);
  const arc = view.context.arc;
  const playFor = Math.max(4, duration - 1.2);

  useFrame(
    (_dt, now) => {
      const c = canvas.current;
      if (!c || size.w === 0) return;
      const progress = reducedMotionNow() ? 1 : Math.min(1, (now - start.current) / 1000 / playFor);
      const t = progress * total;
      const ctx = prepare(c, size);
      if (!ctx) return;
      const v = fitPitch(size.w, size.h, field, 12);
      ctx.fillStyle = COLORS.dusk;
      ctx.fillRect(0, 0, size.w, size.h);
      drawPitch(ctx, v, field, { grass: 0.45, lines: 0.12 });
      const f = territory.frames;
      const idx = Math.min(f.length - 1, Math.floor((t * territory.hz)));
      const s = small.current ?? document.createElement("canvas");
      small.current = s;
      s.width = territory.nx;
      s.height = territory.ny;
      const sctx = s.getContext("2d");
      if (sctx) {
        const img = sctx.createImageData(territory.nx, territory.ny);
        f[idx].forEach((val, k) => {
          const col = val > 0 ? colA : colB;
          const a = Math.min(1, Math.abs(val) * 1.25);
          img.data[k * 4] = col[0];
          img.data[k * 4 + 1] = col[1];
          img.data[k * 4 + 2] = col[2];
          img.data[k * 4 + 3] = Math.round(a * a * 150);
        });
        sctx.putImageData(img, 0, 0);
        ctx.save();
        ctx.imageSmoothingEnabled = true;
        ctx.imageSmoothingQuality = "high";
        ctx.drawImage(s, v.ox, v.oy, v.w, v.h);
        ctx.restore();
      }
      vignette(ctx, size.w, size.h, 0.4);
      const p = positionAt(view.track, t, data.hz);
      if (p) youMark(ctx, px(v, p[0]), py(v, p[1]), Math.max(3.5, v.s * 0.3));
      if (cursor.current) cursor.current.style.left = `${progress * 100}%`;
      if (clockRef.current) clockRef.current.textContent = formatClock(t);
    },
    size.w > 0,
  );

  const ribbon = useMemo(() => {
    const n = arc.share.length;
    const pts = Array.from(arc.share, (s, k) => `${((k / (n - 1)) * 100).toFixed(2)},${(50 - (s - 0.5) * 90).toFixed(2)}`);
    return `M0,50 L${pts.join(" L")} L100,50 Z`;
  }, [arc]);

  return (
    <div className="sv-stack">
      <div ref={wrap} className="sv sv--pitch">
        <canvas ref={canvas} role="img" aria-label="Time-lapse of which team held which part of the pitch through the match." />
        <span ref={clockRef} className="sv-clock t-burn">0:00</span>
      </div>
      <div className="sv-ribbon">
        <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
          <defs>
            <clipPath id="story-top"><rect x="0" y="0" width="100" height="50" /></clipPath>
            <clipPath id="story-bottom"><rect x="0" y="50" width="100" height="50" /></clipPath>
          </defs>
          <path d={ribbon} fill={myColor} opacity="0.75" clipPath="url(#story-top)" />
          <path d={ribbon} fill={theirColor} opacity="0.45" clipPath="url(#story-bottom)" />
          <line x1="0" x2="100" y1="50" y2="50" stroke="rgba(232,237,240,0.25)" strokeWidth="0.6" vectorEffect="non-scaling-stroke" />
          {arc.turn !== null && (
            <line x1={(arc.turn / total) * 100} x2={(arc.turn / total) * 100} y1="0" y2="100" stroke="#E8EDF0" strokeOpacity="0.7" strokeWidth="1.4" strokeDasharray="3 3" vectorEffect="non-scaling-stroke" />
          )}
        </svg>
        <span ref={cursor} className="sv-cursor" aria-hidden="true" />
        <span className="sv-ribbon-key">
          <i style={{ background: myColor }} /> Your team
          <i style={{ background: theirColor }} /> Them
          {arc.turn !== null && <span className="sv-turn">The turn · {formatClock(arc.turn)}</span>}
        </span>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------- 03 · where you were

export function WhereVisual({ data, view }: { data: MatchData; view: PlayerView }) {
  const { wrap, canvas, size } = useCanvas();
  const field = data.bundle.match.field;
  const heat = useRef<{ grid: HeatGrid; small: HTMLCanvasElement; built: number; max: number } | null>(null);
  const partner = view.context.partner && view.context.partner.share >= 0.4 ? view.context.partner : null;
  const partnerTrack = partner ? data.byKey.get(partner.key) : null;
  const partnerAvg = useMemo(() => {
    if (!partnerTrack) return null;
    let sx = 0;
    let sy = 0;
    let n = 0;
    partnerTrack.x.forEach((x, i) => {
      if (Number.isFinite(x)) {
        sx += x;
        sy += partnerTrack.y[i];
        n += 1;
      }
    });
    return n ? { x: sx / n, y: sy / n } : null;
  }, [partnerTrack]);
  const kit = kitColor(data.bundle.teams[view.report.team].kit);

  useEffect(() => {
    const full = heatFor(view.track, field);
    const reduced = reducedMotionNow();
    heat.current = { grid: reduced ? full : emptyHeat(field), small: document.createElement("canvas"), built: reduced ? view.track.x.length : 0, max: full.max };
    paintHeat(heat.current.grid, heat.current.small, full.max);
  }, [view.track, field]);

  useFrame(
    (dt) => {
      const c = canvas.current;
      const h = heat.current;
      if (!c || !h || size.w === 0) return;
      if (h.built < view.track.x.length) {
        const next = Math.min(view.track.x.length, h.built + Math.ceil((view.track.x.length * dt) / 1.8));
        accumulate(h.grid, view.track, h.built, next);
        h.built = next;
        paintHeat(h.grid, h.small, h.max);
      }
      const ctx = prepare(c, size);
      if (!ctx) return;
      const v = fitPitch(size.w, size.h, field, 12);
      ctx.fillStyle = COLORS.dusk;
      ctx.fillRect(0, 0, size.w, size.h);
      drawPitch(ctx, v, field, { grass: 0.5, lines: 0.13 });
      ctx.save();
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = "high";
      if (supportsCanvasFilter(ctx)) {
        ctx.globalCompositeOperation = "lighter";
        ctx.globalAlpha = 0.55;
        ctx.filter = `blur(${Math.max(6, v.s * 0.9)}px)`;
        ctx.drawImage(h.small, v.ox, v.oy, v.w, v.h);
        ctx.filter = "none";
        ctx.globalAlpha = 1;
        ctx.globalCompositeOperation = "source-over";
      }
      ctx.drawImage(h.small, v.ox, v.oy, v.w, v.h);
      ctx.restore();
      const done = h.built >= view.track.x.length;
      const me = avgOf(view);
      if (done && me && partnerAvg) {
        ctx.save();
        ctx.setLineDash([3, 5]);
        ctx.strokeStyle = "rgba(215,255,83,0.5)";
        ctx.beginPath();
        ctx.moveTo(px(v, me.x), py(v, me.y));
        ctx.lineTo(px(v, partnerAvg.x), py(v, partnerAvg.y));
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.strokeStyle = kit;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(px(v, partnerAvg.x), py(v, partnerAvg.y), Math.max(7, v.s * 0.75), 0, Math.PI * 2);
        ctx.stroke();
        ctx.fillStyle = kit;
        ctx.beginPath();
        ctx.arc(px(v, partnerAvg.x), py(v, partnerAvg.y), Math.max(3, v.s * 0.28), 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      }
      if (done && me) youMark(ctx, px(v, me.x), py(v, me.y), Math.max(4, v.s * 0.32));
      vignette(ctx, size.w, size.h, 0.4);
    },
    size.w > 0,
  );

  const partnerPhoto = partner ? data.bundle.players.find((p) => p.key === partner.key)?.moments[1] : undefined;
  return (
    <div className="sv-stack">
      <div ref={wrap} className="sv sv--pitch">
        <canvas ref={canvas} role="img" aria-label="Where you spent your time, brighter where you were more often, with your nearest teammate ringed." />
      </div>
      {partnerPhoto && (
        <div className="sv-partner">
          <img src={`${data.base}${partnerPhoto.src}`} alt="Your nearest teammate for most of the match" width={40} height={50} />
          <span className="t-small">Your nearest teammate for most of the game.</span>
        </div>
      )}
    </div>
  );
}

// ---------------------------------------------------------------- 04 / 06 · clips

export function ClipVisual({ data, view, clips, speed, overlay, dim = true }: { data: MatchData; view: PlayerView; clips: Span[]; speed: number; overlay: Overlay; dim?: boolean }) {
  const [i, setI] = useState(0);
  const timer = useRef<number | undefined>(undefined);
  useEffect(() => () => window.clearTimeout(timer.current), []);
  const clip = clips[i] ?? clips[0];
  return (
    <div className="sv-stack">
      <div className="sv sv--clip">
        <PitchCanvas
          data={data}
          focusKey={view.report.key}
          mode="replay"
          window={clip}
          overlay={overlay}
          others={dim ? "dim" : "all"}
          speed={speed}
          trailSeconds={5}
          pad={12}
          ariaLabel={`Replay of ${formatClock(clip.start)} to ${formatClock(clip.end)}. You are the lit player.`}
          onEnded={() => {
            if (clips.length < 2) return;
            timer.current = window.setTimeout(() => setI((n) => (n + 1) % clips.length), 450);
          }}
        />
        <span className="sv-clock t-burn">
          {clips.length > 1 ? `${i + 1} / ${clips.length} · ` : ""}
          {formatClock(clip.start)}–{formatClock(clip.end)}
          {speed !== 1 ? ` · ${speed}×` : ""}
        </span>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------- 05 · rhythm

export function RhythmVisual({ data, view }: { data: MatchData; view: PlayerView }) {
  const { wrap, canvas, size } = useCanvas();
  const wave = useMemo(() => speedWave(view.analysis.speed, data.hz), [view.analysis.speed, data.hz]);
  const start = useRef(performance.now());
  const total = data.bundle.match.duration_s;
  const fastest = view.context.fastest;

  useFrame(
    (_dt, now) => {
      const c = canvas.current;
      if (!c || size.w === 0) return;
      const ctx = prepare(c, size);
      if (!ctx) return;
      const W = size.w;
      const H = size.h;
      const padL = 8;
      const padR = 54;
      const top = 18;
      const bottom = H - 26;
      const maxV = 7;
      const X = (t: number) => padL + (t / total) * (W - padL - padR);
      const Y = (v: number) => bottom - (Math.min(v, maxV) / maxV) * (bottom - top);
      ctx.clearRect(0, 0, W, H);
      ctx.font = "500 11px 'Geist Variable', system-ui, sans-serif";
      ctx.textBaseline = "middle";
      for (const [v, label] of [
        [2, "jog"],
        [4, "run"],
        [6, "sprint"],
      ] as const) {
        ctx.strokeStyle = "rgba(232,237,240,0.08)";
        ctx.setLineDash([2, 5]);
        ctx.beginPath();
        ctx.moveTo(padL, Y(v));
        ctx.lineTo(W - padR + 6, Y(v));
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = "rgba(138,154,163,0.9)";
        ctx.fillText(label, W - padR + 12, Y(v));
      }
      ctx.fillStyle = "rgba(138,154,163,0.9)";
      ctx.textBaseline = "alphabetic";
      ctx.fillText("0:00", padL, H - 6);
      ctx.textAlign = "right";
      ctx.fillText(formatClock(total), W - padR, H - 6);
      ctx.textAlign = "left";

      const progress = reducedMotionNow() ? 1 : easeOutCubic(Math.min(1, (now - start.current) / 2600));
      const upTo = Math.floor(progress * (wave.length - 1));
      // filled glow under the line, then the line itself; gaps stay gaps
      const segments: [number, number][][] = [];
      let seg: [number, number][] = [];
      for (let i = 0; i <= upTo; i++) {
        const v = wave[i];
        if (!Number.isFinite(v)) {
          if (seg.length) segments.push(seg);
          seg = [];
          continue;
        }
        seg.push([X(i / data.hz), Y(v)]);
      }
      if (seg.length) segments.push(seg);
      for (const s of segments) {
        if (s.length < 2) continue;
        const g = ctx.createLinearGradient(0, top, 0, bottom);
        g.addColorStop(0, "rgba(215,255,83,0.3)");
        g.addColorStop(1, "rgba(215,255,83,0)");
        ctx.fillStyle = g;
        ctx.beginPath();
        ctx.moveTo(s[0][0], bottom);
        for (const [x, y] of s) ctx.lineTo(x, y);
        ctx.lineTo(s[s.length - 1][0], bottom);
        ctx.closePath();
        ctx.fill();
        ctx.save();
        ctx.strokeStyle = "#D7FF53";
        ctx.lineWidth = 2;
        ctx.lineJoin = "round";
        ctx.shadowColor = "rgba(215,255,83,0.6)";
        ctx.shadowBlur = 10;
        ctx.beginPath();
        s.forEach(([x, y], k) => (k ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
        ctx.stroke();
        ctx.restore();
      }
      if (fastest !== null && fastest * data.hz <= upTo) {
        const i = Math.round(fastest * data.hz);
        const v = wave[i];
        if (Number.isFinite(v)) {
          youMark(ctx, X(fastest), Y(v), 4.5);
          ctx.fillStyle = "#D7FF53";
          ctx.font = "560 12px 'Geist Variable', system-ui, sans-serif";
          ctx.textAlign = X(fastest) > W * 0.7 ? "right" : "left";
          ctx.fillText(`fastest · ${formatClock(fastest)}`, X(fastest) + (ctx.textAlign === "right" ? -10 : 10), Y(v) - 10);
          ctx.textAlign = "left";
        }
      }
    },
    size.w > 0,
  );

  return (
    <div ref={wrap} className="sv sv--wave">
      <canvas ref={canvas} role="img" aria-label="Your speed through the match as a line: higher is faster, breaks are moments the cameras lost you." />
    </div>
  );
}

// ---------------------------------------------------------------- 07 / 09 · the edge diagram

export function EdgeVisual({ data, view, overlay, ghost = false }: { data: MatchData; view: PlayerView; overlay: Overlay; ghost?: boolean }) {
  const { wrap, canvas, size } = useCanvas();
  const start = useRef(performance.now());
  useFrame(
    (_dt, now) => {
      const c = canvas.current;
      if (!c || size.w === 0) return;
      const ctx = prepare(c, size);
      if (!ctx) return;
      const elapsed = (now - start.current) / 1000;
      const progress = reducedMotionNow() ? 1 : easeInOutCubic(Math.min(1, Math.max(0, (elapsed - 0.4) / 1.4)));
      drawEdgeDiagram(ctx, size.w, size.h, {
        field: data.bundle.match.field,
        edge: view.edge,
        avg: view.analysis.avg,
        overlay,
        progress,
        ghost,
        pad: 12,
        pulse: 0.5 + 0.5 * Math.sin(elapsed * 2.2),
      });
    },
    size.w > 0,
  );
  return (
    <div ref={wrap} className="sv sv--pitch">
      <canvas
        ref={canvas}
        role="img"
        aria-label={ghost ? "The same diagram, waiting for your next match." : "Your next edge as a diagram: where you were, and the run to make."}
      />
    </div>
  );
}

// ---------------------------------------------------------------- 08 · your week

export function WeekVisual({ sessions, mission, done, days, matchDay }: { sessions: Session[]; mission: string; done: Record<string, string>; days: Record<string, string>; matchDay: string | null }) {
  const day = (sessionId: string) => (days[sessionId] ? dayLabel(days[sessionId]) : "Any day");
  const training = sessions.filter((s) => s.id !== "primer");
  const primer = sessions.find((s) => s.id === "primer");
  return (
    <div className="sv-week">
      {training.map((s) => (
        <div key={s.id} className={`sv-day ${done[s.id] ? "is-done" : ""}`}>
          <span className="sv-day-name">{day(s.id)}</span>
          <strong>{s.title}</strong>
          <span className="sv-day-min">{sessionMinutes(s)} min</span>
        </div>
      ))}
      <div className="sv-day sv-day--match">
        <span className="sv-day-name">{matchDay ? `Match day · ${dayLabel(matchDay)}` : "Match day"}</span>
        <strong>{mission}</strong>
        {primer && <span className="sv-day-min">{sessionMinutes(primer)} min primer first</span>}
      </div>
    </div>
  );
}

/** Displays the player's whole match as a soft exposure behind the end frame. */
export function EndVisual({ data, view }: { data: MatchData; view: PlayerView }) {
  const { wrap, canvas, size } = useCanvas();
  const drawn = useMemo(() => smoothForDisplay(view.track, 3), [view.track]);
  useEffect(() => {
    const c = canvas.current;
    if (!c || size.w === 0) return;
    const ctx = prepare(c, size);
    if (!ctx) return;
    const v = fitPitch(size.w, size.h, data.bundle.match.field, 12);
    ctx.fillStyle = COLORS.dusk;
    ctx.fillRect(0, 0, size.w, size.h);
    drawPitch(ctx, v, data.bundle.match.field, { grass: 0.35, lines: 0.1 });
    if (!movementShown(view.report)) {
      vignette(ctx, size.w, size.h, 0.5);
      return;
    }
    ctx.save();
    ctx.globalCompositeOperation = "lighter";
    ctx.lineCap = "round";
    ctx.strokeStyle = "rgba(215,255,83,0.55)";
    ctx.lineWidth = Math.max(1.4, v.s * 0.12);
    ctx.beginPath();
    let pen = false;
    for (let i = 0; i < drawn.x.length; i++) {
      const x = drawn.x[i];
      if (!Number.isFinite(x)) {
        pen = false;
        continue;
      }
      if (pen) ctx.lineTo(px(v, x), py(v, drawn.y[i]));
      else ctx.moveTo(px(v, x), py(v, drawn.y[i]));
      pen = true;
    }
    ctx.stroke();
    ctx.restore();
    vignette(ctx, size.w, size.h, 0.5);
  }, [size, drawn, data]);
  return (
    <div ref={wrap} className="sv sv--pitch">
      <canvas ref={canvas} role="img" aria-label="Your whole match drawn as one line of light." />
    </div>
  );
}
