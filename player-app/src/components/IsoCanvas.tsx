import { useEffect, useRef } from "react";
import { reducedMotionNow, useInView } from "../lib/motion";

// A canvas for the 3D pitch pictures: it fills its box at the screen's sharpness, takes its
// size from a resize observer (no layout reads per frame), and plays `paint` from 0 to 1 over
// `duration` the first time it comes into view; without motion it's simply drawn finished.

export type Paint = (ctx: CanvasRenderingContext2D, width: number, height: number, t: number) => void;

export function IsoCanvas({ paint, label, className, duration = 1600 }: { paint: Paint; label: string; className?: string; duration?: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const box = useRef({ w: 0, h: 0, dpr: 1 });
  const t = useRef(reducedMotionNow() ? 1 : 0);
  const latest = useRef(paint);
  latest.current = paint;
  const seen = useInView(ref, "0px 0px -12% 0px", true);

  const draw = () => {
    const canvas = ref.current;
    const { w, h, dpr } = box.current;
    if (!canvas || !w || !h) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    latest.current(ctx, w, h, t.current);
  };

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const size = (w: number, h: number) => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      box.current = { w: Math.round(w), h: Math.round(h), dpr };
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
      draw();
    };
    const rect = canvas.getBoundingClientRect();
    size(rect.width, rect.height);
    if (!("ResizeObserver" in window)) return;
    const observer = new ResizeObserver(([entry]) => size(entry.contentRect.width, entry.contentRect.height));
    observer.observe(canvas);
    return () => observer.disconnect();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // redraw when what it shows changes
  useEffect(draw);

  useEffect(() => {
    if (!seen || t.current >= 1) return;
    let raf = 0;
    const start = performance.now() - t.current * duration;
    const tick = (now: number) => {
      t.current = Math.min(1, (now - start) / duration);
      draw();
      if (t.current < 1) raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [seen, duration]);

  return <canvas ref={ref} className={className} role="img" aria-label={label} />;
}
