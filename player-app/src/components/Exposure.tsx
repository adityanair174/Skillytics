import { useEffect, useMemo, useRef } from "react";
import { smoothForDisplay } from "../data/load";
import type { Field, Track } from "../data/types";
import { type CanvasSize, prepare, supportsCanvasFilter, useElementSize } from "../lib/canvas";
import { easeInOutCubic, reducedMotionNow, useFrame, useInView } from "../lib/motion";
import { type PitchView, drawPitch, fitPitch, px, py } from "../lib/pitch";

// The football fingerprint: the whole match as one long exposure. Every segment is a
// moment the cameras saw the player; brighter where they were moving faster.
//
// Drawn so a whole match stays smooth. It used to redraw every segment on every frame of the
// draw-in, twice (the glow pass blurred once per segment): about 3 s a frame on a 24-minute
// match, so the page froze for over a minute. Now a long track is thinned to what the canvas
// can show, segments are stroked a brightness level at a time, the draw-in only adds the new
// stretch to two offscreen layers (thin lines, and thick ones for the glow), and each frame
// composes them with a single blur.

/** brightness steps a segment's speed is drawn in */
const LEVELS = 8;
/** a canvas a few hundred pixels wide can't show more than this */
export const MAX_SEGMENTS = 3000;
/** segments stroked together; separate blocks still add up where the track crosses itself */
const BLOCK = 120;

export interface Segments {
  x0: Float32Array;
  y0: Float32Array;
  x1: Float32Array;
  y1: Float32Array;
  /** brightness level 0..LEVELS-1, from the fastest speed inside the segment */
  level: Uint8Array;
  n: number;
}

/** The track as display segments: at most `max`, never bridging a moment the cameras lost the player. */
export function exposureSegments(drawn: { x: Float32Array; y: Float32Array }, speed: Float32Array, max = MAX_SEGMENTS): Segments {
  const n = drawn.x.length;
  const step = Math.max(1, Math.ceil(n / max));
  const cap = Math.ceil(n / step);
  const out: Segments = { x0: new Float32Array(cap), y0: new Float32Array(cap), x1: new Float32Array(cap), y1: new Float32Array(cap), level: new Uint8Array(cap), n: 0 };
  for (let i = step; i < n; i += step) {
    const a = i - step;
    let whole = true;
    let fastest = Number.NEGATIVE_INFINITY;
    for (let k = a; k <= i && whole; k++) {
      whole = Number.isFinite(drawn.x[k]) && Number.isFinite(drawn.y[k]);
      if (k > a && Number.isFinite(speed[k])) fastest = Math.max(fastest, speed[k]);
    }
    if (!whole) continue;
    const t = Math.min(1, (Number.isFinite(fastest) ? fastest : 1.5) / 6);
    const j = out.n++;
    out.x0[j] = drawn.x[a];
    out.y0[j] = drawn.y[a];
    out.x1[j] = drawn.x[i];
    out.y1[j] = drawn.y[i];
    out.level[j] = Math.min(LEVELS - 1, Math.floor(t * LEVELS));
  }
  return out;
}

function colour(level: number, alpha: number): string {
  const t = (level + 0.5) / LEVELS;
  const r = Math.round(150 + 75 * t);
  const g = Math.round(200 + 55 * t);
  const b = Math.round(120 - 30 * t);
  return `rgba(${r},${g},${b},${alpha * (0.35 + 0.65 * t)})`;
}

/** Adds segments [from, to) to a layer, one stroke per brightness level. */
function addSegments(ctx: CanvasRenderingContext2D, v: PitchView, seg: Segments, from: number, to: number, widthScale: number, alpha: number) {
  ctx.save();
  ctx.globalCompositeOperation = "lighter";
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  for (let level = 0; level < LEVELS; level++) {
    const path = new Path2D();
    let any = false;
    for (let i = from; i < to; i++) {
      if (seg.level[i] !== level) continue;
      path.moveTo(px(v, seg.x0[i]), py(v, seg.y0[i]));
      path.lineTo(px(v, seg.x1[i]), py(v, seg.y1[i]));
      any = true;
    }
    if (!any) continue;
    const t = (level + 0.5) / LEVELS;
    ctx.strokeStyle = colour(level, alpha);
    ctx.lineWidth = Math.max(1, v.s * (0.07 + 0.11 * t)) * widthScale;
    ctx.stroke(path);
  }
  ctx.restore();
}

interface Layers {
  key: string;
  seg: Segments;
  thin: CanvasRenderingContext2D;
  thick: CanvasRenderingContext2D;
  /** segments already on the layers */
  upTo: number;
}

function layer(size: CanvasSize): CanvasRenderingContext2D {
  const c = document.createElement("canvas");
  c.width = Math.max(1, Math.round(size.w * size.dpr));
  c.height = Math.max(1, Math.round(size.h * size.dpr));
  const ctx = c.getContext("2d")!;
  ctx.setTransform(size.dpr, 0, 0, size.dpr, 0, 0);
  return ctx;
}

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

export function Exposure({ track, speed, field, develop = true, lines = 0.1, bare = false, className, ariaLabel, replayKey = 0 }: Props) {
  const wrapRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const size = useElementSize(wrapRef);
  const seen = useInView(wrapRef, "0px", true);
  const progress = useRef(develop ? 0 : 1);
  const layers = useRef<Layers | null>(null);
  const drawn = useMemo(() => smoothForDisplay(track, 3), [track]);
  const seg = useMemo(() => exposureSegments(drawn, speed), [drawn, speed]);

  useEffect(() => {
    progress.current = develop && !reducedMotionNow() ? 0 : 1;
    layers.current = null;
  }, [replayKey, develop]);

  const paint = () => {
    const canvas = canvasRef.current;
    if (!canvas || size.w === 0) return;
    const ctx = prepare(canvas, size);
    if (!ctx) return;
    const v = fitPitch(size.w, size.h, field, Math.max(14, size.w * 0.04));
    const glow = supportsCanvasFilter(ctx);
    const key = `${size.w}x${size.h}@${size.dpr}`;
    let L = layers.current;
    if (!L || L.key !== key || L.seg !== seg) {
      L = { key, seg, thin: layer(size), thick: layer(size), upTo: 0 };
      layers.current = L;
    }
    // only the new stretch goes onto the layers
    const target = Math.floor(easeInOutCubic(progress.current) * seg.n);
    for (let from = L.upTo; from < target; from += BLOCK) {
      const to = Math.min(target, from + BLOCK);
      addSegments(L.thin, v, seg, from, to, 1, 0.9);
      if (glow) addSegments(L.thick, v, seg, from, to, 3, 0.35);
    }
    L.upTo = Math.max(L.upTo, target);

    const { w, h } = size;
    ctx.fillStyle = "#0b1013";
    ctx.fillRect(0, 0, w, h);
    drawPitch(ctx, v, field, { grass: bare ? 0 : 0.35, lines: bare ? 0.05 : lines });
    ctx.save();
    ctx.globalCompositeOperation = "lighter";
    if (glow) {
      ctx.filter = `blur(${Math.max(4, v.s * 0.5)}px)`;
      ctx.drawImage(L.thick.canvas, 0, 0, w, h);
      ctx.filter = "none";
    }
    ctx.drawImage(L.thin.canvas, 0, 0, w, h);
    ctx.restore();
    const vg = ctx.createRadialGradient(w / 2, h / 2, Math.min(w, h) * 0.3, w / 2, h / 2, Math.max(w, h) * 0.75);
    vg.addColorStop(0, "rgba(11,16,19,0)");
    vg.addColorStop(1, "rgba(11,16,19,0.7)");
    ctx.fillStyle = vg;
    ctx.fillRect(0, 0, w, h);
  };

  useEffect(paint, [size, seg, field, lines, bare]); // eslint-disable-line react-hooks/exhaustive-deps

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
