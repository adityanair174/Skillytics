import { type RefObject, useEffect, useState } from "react";

export interface CanvasSize {
  w: number;
  h: number;
  dpr: number;
}

const MAX_DPR = 2;

/** Tracks an element's CSS size; the canvas draws at min(devicePixelRatio, 2). */
export function useElementSize(ref: RefObject<HTMLElement | null>): CanvasSize {
  const [size, setSize] = useState<CanvasSize>({ w: 0, h: 0, dpr: 1 });
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const measure = () => {
      const rect = el.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, MAX_DPR);
      setSize((prev) =>
        Math.abs(prev.w - rect.width) < 0.5 && Math.abs(prev.h - rect.height) < 0.5 && prev.dpr === dpr
          ? prev
          : { w: rect.width, h: rect.height, dpr },
      );
    };
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, [ref]);
  return size;
}

/** Sizes the backing store and returns a context in CSS pixels. */
export function prepare(canvas: HTMLCanvasElement, size: CanvasSize): CanvasRenderingContext2D | null {
  const bw = Math.max(1, Math.round(size.w * size.dpr));
  const bh = Math.max(1, Math.round(size.h * size.dpr));
  if (canvas.width !== bw || canvas.height !== bh) {
    canvas.width = bw;
    canvas.height = bh;
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  ctx.setTransform(size.dpr, 0, 0, size.dpr, 0, 0);
  return ctx;
}

export function supportsCanvasFilter(ctx: CanvasRenderingContext2D): boolean {
  return typeof (ctx as unknown as { filter?: unknown }).filter === "string";
}

export function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.decoding = "async";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`image ${src}`));
    img.src = src;
  });
}
