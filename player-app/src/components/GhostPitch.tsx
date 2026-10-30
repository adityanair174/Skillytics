import { useMemo, useRef, useState } from "react";
import { positionAt, smoothForDisplay } from "../data/load";
import type { Field, Track } from "../data/types";
import { formatClock } from "../data/trust";
import { prepare, useElementSize } from "../lib/canvas";
import { useFrame, useReducedMotion } from "../lib/motion";
import { COLORS, drawPitch, fitPitch, lightPool, px, py, vignette, youMark } from "../lib/pitch";

// Two of your games on one pitch, played together: you now in lime, you earlier as a
// faint white ghost. It's the same clock for both, not the same moments: two different
// games, side by side, so the shapes can be compared.

const TRAIL_S = 5;

interface Props {
  field: Field;
  now: { track: Track; hz: number; duration: number; label: string };
  then: { track: Track; hz: number; duration: number; label: string };
}

function line(ctx: CanvasRenderingContext2D, pts: { x: Float32Array; y: Float32Array }, from: number, to: number, X: (x: number) => number, Y: (y: number) => number) {
  ctx.beginPath();
  let pen = false;
  for (let i = Math.max(0, from); i <= Math.min(pts.x.length - 1, to); i++) {
    if (!Number.isFinite(pts.x[i])) {
      pen = false;
      continue;
    }
    if (pen) ctx.lineTo(X(pts.x[i]), Y(pts.y[i]));
    else ctx.moveTo(X(pts.x[i]), Y(pts.y[i]));
    pen = true;
  }
  ctx.stroke();
}

export function GhostPitch({ field, now, then }: Props) {
  const reduced = useReducedMotion();
  const wrap = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const size = useElementSize(wrap);
  const duration = Math.max(now.duration, then.duration);
  const [playing, setPlaying] = useState(!reduced);
  const [speed, setSpeed] = useState<1 | 3>(3);
  const [t, setT] = useState(reduced ? duration : 0);
  const tRef = useRef(t);
  const lastSet = useRef(0);
  const a = useMemo(() => smoothForDisplay(now.track, 3), [now.track]);
  const b = useMemo(() => smoothForDisplay(then.track, 3), [then.track]);

  const draw = (time: number) => {
    const c = canvas.current;
    if (!c || size.w === 0) return;
    const ctx = prepare(c, size);
    if (!ctx) return;
    const v = fitPitch(size.w, size.h, field, 16);
    const X = (x: number) => px(v, x);
    const Y = (y: number) => py(v, y);
    ctx.fillStyle = COLORS.dusk;
    ctx.fillRect(0, 0, size.w, size.h);
    drawPitch(ctx, v, field, { grass: 0.7, lines: 0.16 });
    ctx.save();
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    // the whole of each game, faint: the shape of it
    ctx.lineWidth = Math.max(1, v.s * 0.08);
    ctx.strokeStyle = "rgba(232,237,240,0.14)";
    line(ctx, b, 0, b.x.length - 1, X, Y);
    ctx.strokeStyle = "rgba(215,255,83,0.16)";
    line(ctx, a, 0, a.x.length - 1, X, Y);
    // the last few seconds of each, bright
    ctx.lineWidth = Math.max(1.6, v.s * 0.16);
    ctx.setLineDash([Math.max(2, v.s * 0.25), Math.max(3, v.s * 0.3)]);
    ctx.strokeStyle = "rgba(232,237,240,0.75)";
    line(ctx, b, Math.floor((time - TRAIL_S) * then.hz), Math.floor(time * then.hz), X, Y);
    ctx.setLineDash([]);
    ctx.strokeStyle = "rgba(215,255,83,0.9)";
    ctx.shadowColor = "rgba(215,255,83,0.5)";
    ctx.shadowBlur = 8;
    line(ctx, a, Math.floor((time - TRAIL_S) * now.hz), Math.floor(time * now.hz), X, Y);
    ctx.restore();
    const ghost = positionAt(then.track, Math.min(time, then.duration), then.hz);
    if (ghost) {
      ctx.save();
      ctx.strokeStyle = "rgba(232,237,240,0.9)";
      ctx.fillStyle = "rgba(232,237,240,0.18)";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(X(ghost[0]), Y(ghost[1]), Math.max(5, v.s * 0.4), 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }
    const me = positionAt(now.track, Math.min(time, now.duration), now.hz);
    if (me) {
      lightPool(ctx, X(me[0]), Y(me[1]), v.s * 3.5, 0.8);
      youMark(ctx, X(me[0]), Y(me[1]), Math.max(4.5, v.s * 0.34));
    }
    vignette(ctx, size.w, size.h, 0.45);
  };

  useFrame(
    (dt, stamp) => {
      if (playing) {
        tRef.current += dt * speed;
        if (tRef.current > duration + 1.5) tRef.current = 0;
      }
      draw(Math.min(tRef.current, duration));
      if (stamp - lastSet.current > 100) {
        lastSet.current = stamp;
        setT(tRef.current);
      }
    },
    size.w > 0,
  );

  const seek = (time: number) => {
    tRef.current = Math.max(0, Math.min(duration, time));
    setT(tRef.current);
  };

  return (
    <div className="gh-pitch">
      <div className="gh-canvas" ref={wrap}>
        <canvas ref={canvas} role="img" aria-label={`Your movement in ${now.label} in lime and in ${then.label} as a faint white ghost, played together on one pitch.`} />
        <span className="gh-legend" aria-hidden="true">
          <span className="gh-legend-now">{now.label}</span>
          <span className="gh-legend-then">{then.label}</span>
        </span>
      </div>
      <div className="tl-controls gh-controls">
        <button type="button" className="tl-play" onClick={() => setPlaying((p) => !p)} aria-label={playing ? "Pause" : "Play"}>
          {playing ? <span className="tl-pause" aria-hidden="true" /> : <span className="play-glyph" aria-hidden="true" />}
        </button>
        <button type="button" className="tl-speed" onClick={() => setSpeed((s) => (s === 3 ? 1 : 3))} aria-label={`Playback speed ${speed} times`}>
          {speed}×
        </button>
        <input
          className="gh-scrub"
          type="range"
          min={0}
          max={duration}
          step={0.1}
          value={Math.min(t, duration)}
          onChange={(e) => {
            setPlaying(false);
            seek(Number(e.currentTarget.value));
          }}
          aria-label="Time in both games"
        />
        <span className="tl-time">{formatClock(Math.min(t, duration))}</span>
      </div>
    </div>
  );
}
