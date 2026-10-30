import type { Field, Track } from "../data/types";
import { smoothstep } from "./motion";

// "Where you were most is where the light is brightest": density rendered as a
// light pool (deep lime at the falloff, lime-white at the core), never a rainbow.

export interface HeatGrid {
  nx: number;
  ny: number;
  cell: number;
  data: Float32Array;
  max: number;
}

export function emptyHeat(field: Field, cell = 0.5): HeatGrid {
  const nx = Math.ceil(field.length_m / cell);
  const ny = Math.ceil(field.width_m / cell);
  return { nx, ny, cell, data: new Float32Array(nx * ny), max: 0 };
}

/** Adds samples [from, to) of a track with a Gaussian kernel. */
export function accumulate(grid: HeatGrid, track: Track, from: number, to: number, sigma = 1.6): void {
  const { nx, ny, cell, data } = grid;
  const radius = Math.ceil((sigma * 2.6) / cell);
  const inv = 1 / (2 * sigma * sigma);
  for (let i = Math.max(0, from); i < Math.min(to, track.x.length); i++) {
    const x = track.x[i];
    if (!Number.isFinite(x)) continue;
    const y = track.y[i];
    const cx = Math.floor(x / cell);
    const cy = Math.floor(y / cell);
    for (let gy = Math.max(0, cy - radius); gy <= Math.min(ny - 1, cy + radius); gy++) {
      const dy = (gy + 0.5) * cell - y;
      for (let gx = Math.max(0, cx - radius); gx <= Math.min(nx - 1, cx + radius); gx++) {
        const dx = (gx + 0.5) * cell - x;
        const v = data[gy * nx + gx] + Math.exp(-(dx * dx + dy * dy) * inv);
        data[gy * nx + gx] = v;
        if (v > grid.max) grid.max = v;
      }
    }
  }
}

export function heatFor(track: Track, field: Field, from = 0, to = track.x.length): HeatGrid {
  const grid = emptyHeat(field);
  accumulate(grid, track, from, to);
  return grid;
}

/** Paints the grid into a small canvas, one pixel per cell; caller scales it up smoothly. */
export function paintHeat(grid: HeatGrid, target: HTMLCanvasElement, normaliseTo = grid.max): void {
  target.width = grid.nx;
  target.height = grid.ny;
  const ctx = target.getContext("2d");
  if (!ctx) return;
  const img = ctx.createImageData(grid.nx, grid.ny);
  const max = normaliseTo || 1;
  for (let i = 0; i < grid.data.length; i++) {
    const d = Math.min(1, grid.data[i] / max);
    const a = smoothstep(0.03, 0.75, d);
    const core = smoothstep(0.45, 1, d);
    // deep lime (120,170,30) -> lime (215,255,83) -> lime-white
    const r = 120 + (215 - 120) * smoothstep(0.1, 0.7, d) + 30 * core;
    const g = 170 + (255 - 170) * smoothstep(0.1, 0.6, d);
    const b = 30 + (83 - 30) * smoothstep(0.15, 0.8, d) + 140 * core;
    img.data[i * 4] = Math.min(255, r);
    img.data[i * 4 + 1] = Math.min(255, g);
    img.data[i * 4 + 2] = Math.min(255, b);
    img.data[i * 4 + 3] = Math.round(255 * Math.min(0.92, a * 0.95));
  }
  ctx.putImageData(img, 0, 0);
}
