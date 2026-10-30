import { useEffect, useMemo, useRef } from "react";
import { smoothForDisplay } from "../data/load";
import type { Field, Track } from "../data/types";
import { prepare, supportsCanvasFilter, useElementSize } from "../lib/canvas";
import { easeInOutCubic, reducedMotionNow, useFrame, useInView } from "../lib/motion";
import { drawPitch, fitPitch, px, py } from "../lib/pitch";

// The football fingerprint: the whole match as one long exposure. Every segment is a
// moment the cameras saw the player; brighter where they were moving faster.

interface Props {
  track: Track;
  speed: Float32Array;
  field: Field;
  /** Draw it in over ~3 s the first time it is seen (Progress). */
  develop?: boolean;
  lines?: number;
  /** just the light painting: no grass, the faintest lines */
  bare?: boolean;
  className?: string;
  ariaLabel: string;
  replayKey?: number;
}

export function renderExposure(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  drawn: { x: Float32Array; y: Float32Array },
  speed: Float32Array,
  field: Field,
  upTo: number,
  lines: number,
  pad: number,
  grass = 0.35,
) {
  const v = fitPitch(w, h, field, pad);
  ctx.fillStyle = "#0b1013";
  ctx.fillRect(0, 0, w, h);
  drawPitch(ctx, v, field, { grass, lines });
  const glow = supportsCanvasFilter(ctx);
  const pass = (blur: number, widthScale: number, alpha: number) => {
    ctx.save();
    ctx.globalCompositeOperation = "lighter";
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    if (blur > 0 && glow) ctx.filter = `blur(${blur}px)`;
    for (let i = 1; i <= upTo; i++) {
      const x0 = drawn.x[i - 1];
      const x1 = drawn.x[i];
      if (!Number.isFinite(x0) || !Number.isFinite(x1)) continue;
      const sp = Number.isFinite(speed[i]) ? speed[i] : 1.5;
      const t = Math.min(1, sp / 6);
      const r = Math.round(150 + 75 * t);
      const g = Math.round(200 + 55 * t);
      const b = Math.round(120 - 30 * t);
      ctx.strokeStyle = `rgba(${r},${g},${b},${alpha * (0.35 + 0.65 * t)})`;
      ctx.lineWidth = Math.max(1, v.s * (0.07 + 0.11 * t)) * widthScale;
      ctx.beginPath();
      ctx.moveTo(px(v, x0), py(v, drawn.y[i - 1]));
      ctx.lineTo(px(v, x1), py(v, drawn.y[i]));
      ctx.stroke();
    }
    ctx.restore();
  };
  if (glow) pass(Math.max(4, v.s * 0.5), 3, 0.35);
  pass(0, 1, 0.9);
  const vg = ctx.createRadialGradient(w / 2, h / 2, Math.min(w, h) * 0.3, w / 2, h / 2, Math.max(w, h) * 0.75);
  vg.addColorStop(0, "rgba(11,16,19,0)");
  vg.addColorStop(1, "rgba(11,16,19,0.7)");
  ctx.fillStyle = vg;
  ctx.fillRect(0, 0, w, h);
}

export function Exposure({ track, speed, field, develop = true, lines = 0.1, bare = false, className, ariaLabel, replayKey = 0 }: Props) {
  const wrapRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const size = useElementSize(wrapRef);
  const seen = useInView(wrapRef, "0px", true);
  const progress = useRef(develop ? 0 : 1);
  const drawn = useMemo(() => smoothForDisplay(track, 3), [track]);

  useEffect(() => {
    progress.current = develop && !reducedMotionNow() ? 0 : 1;
  }, [replayKey, develop]);

  const paint = () => {
    const canvas = canvasRef.current;
    if (!canvas || size.w === 0) return;
    const ctx = prepare(canvas, size);
    if (!ctx) return;
    const upTo = Math.floor(easeInOutCubic(progress.current) * (drawn.x.length - 1));
    renderExposure(ctx, size.w, size.h, drawn, speed, field, upTo, bare ? 0.05 : lines, Math.max(14, size.w * 0.04), bare ? 0 : 0.35);
  };

  useEffect(paint, [size, drawn, speed, field, lines, bare]); // eslint-disable-line react-hooks/exhaustive-deps

  useFrame(
    (dt) => {
      if (progress.current >= 1) return;
      progress.current = Math.min(1, progress.current + dt / 3);
      paint();
    },
    seen && size.w > 0,
  );

  return (
    <div ref={wrapRef} className={`exposure ${className ?? ""}`}>
      <canvas ref={canvasRef} role="img" aria-label={ariaLabel} />
    </div>
  );
}
