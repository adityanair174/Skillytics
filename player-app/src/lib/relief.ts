import type { Field } from "../data/types";
import type { HeatGrid } from "./heat";

// The card's picture: where you played, cut as a contour model. One plate per zone (a share
// of the time at your busiest spot), stacked like a topographic model on a small night pitch
// and drawn with the website's camera: isometric, looking down from a corner. Every match
// raises it a little (platesFor in data/tiers.ts); the top plate, where you spent most time,
// is the lit one. The same drawing as the card on skillytics.pro, from your own match.

export const LEVELS = [0.08, 0.16, 0.26, 0.38, 0.52, 0.68, 0.84];
export const RELIEF_HEIGHT = 5.6;
const TURF_DEPTH = 0.7;
const MARGIN = 0.8;

type RGB = [number, number, number];
type Point3 = [number, number, number];

export interface ReliefField {
  nx: number;
  ny: number;
  /** metres between samples */
  step: number;
  values: Float32Array;
}

export interface Wall {
  ax: number;
  ay: number;
  bx: number;
  by: number;
  nx: number;
  ny: number;
}

export interface ReliefModel {
  field: Field;
  grid: ReliefField;
  walls: Wall[][];
  peak: [number, number];
}

const lerp = (a: number, b: number, u: number) => a + (b - a) * u;
const clamp = (v: number, lo = 0, hi = 1) => Math.min(hi, Math.max(lo, v));
const smooth = (u: number) => {
  const x = clamp(u);
  return x * x * (3 - 2 * x);
};

/** The heat as shares of its busiest spot, upsampled twice so the plates' edges come out smooth.
 *  Sample (gx, gy) sits at ((gx / 2 + 0.5) cell, (gy / 2 + 0.5) cell) metres. */
export function reliefField(heat: HeatGrid): ReliefField {
  const { nx, ny, data } = heat;
  const max = heat.max || 1;
  const mx = nx * 2 - 1;
  const my = ny * 2 - 1;
  const values = new Float32Array(mx * my);
  const at = (x: number, y: number) => data[y * nx + x] / max;
  for (let y = 0; y < my; y++) {
    const y0 = y >> 1;
    const y1 = Math.min(ny - 1, y0 + (y & 1));
    const v = (y & 1) * 0.5;
    for (let x = 0; x < mx; x++) {
      const x0 = x >> 1;
      const x1 = Math.min(nx - 1, x0 + (x & 1));
      const u = (x & 1) * 0.5;
      const top = at(x0, y0) * (1 - u) + at(x1, y0) * u;
      const bottom = at(x0, y1) * (1 - u) + at(x1, y1) * u;
      values[y * mx + x] = top * (1 - v) + bottom * v;
    }
  }
  return { nx: mx, ny: my, step: heat.cell / 2, values };
}

const toMetres = (grid: ReliefField, gx: number, gy: number): [number, number] => [(gx + 1) * grid.step, (gy + 1) * grid.step];

/** Marching squares: where the field crosses `level`, as segments in grid units. */
export function contourSegments(grid: ReliefField, level: number): [[number, number], [number, number]][] {
  const { nx, ny, values } = grid;
  const out: [[number, number], [number, number]][] = [];
  const at = (x: number, y: number) => values[y * nx + x];
  const cross = (p: number, q: number) => (level - p) / (q - p);
  for (let y = 0; y < ny - 1; y++) {
    for (let x = 0; x < nx - 1; x++) {
      const a = at(x, y);
      const b = at(x + 1, y);
      const c = at(x + 1, y + 1);
      const d = at(x, y + 1);
      const code = (a >= level ? 8 : 0) | (b >= level ? 4 : 0) | (c >= level ? 2 : 0) | (d >= level ? 1 : 0);
      if (code === 0 || code === 15) continue;
      const top = (): [number, number] => [x + cross(a, b), y];
      const right = (): [number, number] => [x + 1, y + cross(b, c)];
      const bottom = (): [number, number] => [x + cross(d, c), y + 1];
      const left = (): [number, number] => [x, y + cross(a, d)];
      switch (code) {
        case 1: case 14: out.push([left(), bottom()]); break;
        case 2: case 13: out.push([bottom(), right()]); break;
        case 3: case 12: out.push([left(), right()]); break;
        case 4: case 11: out.push([top(), right()]); break;
        case 6: case 9: out.push([top(), bottom()]); break;
        case 7: case 8: out.push([left(), top()]); break;
        case 5: out.push([left(), bottom()], [top(), right()]); break;
        case 10: out.push([left(), top()], [bottom(), right()]); break;
        default: break;
      }
    }
  }
  return out;
}

/** The field's value at a point in metres (bilinear). */
export function sampleAt(grid: ReliefField, x: number, y: number): number {
  const fx = x / grid.step - 1;
  const fy = y / grid.step - 1;
  const x0 = Math.floor(fx);
  const y0 = Math.floor(fy);
  if (x0 < 0 || y0 < 0 || x0 >= grid.nx - 1 || y0 >= grid.ny - 1) return 0;
  const u = fx - x0;
  const v = fy - y0;
  const at = (gx: number, gy: number) => grid.values[gy * grid.nx + gx];
  return (at(x0, y0) * (1 - u) + at(x0 + 1, y0) * u) * (1 - v) + (at(x0, y0 + 1) * (1 - u) + at(x0 + 1, y0 + 1) * u) * v;
}

/** Every plate's walls in metres, each turned so the plate is on the same hand, with the way it faces out. */
export function reliefModel(heat: HeatGrid, field: Field): ReliefModel {
  const grid = reliefField(heat);
  const walls = LEVELS.map((level) =>
    contourSegments(grid, level).map(([p, q]) => {
      let [ax, ay] = toMetres(grid, p[0], p[1]);
      let [bx, by] = toMetres(grid, q[0], q[1]);
      const length = Math.hypot(bx - ax, by - ay) || 1;
      let nx = (by - ay) / length;
      let ny = -(bx - ax) / length;
      const probe = grid.step * 1.2;
      if (sampleAt(grid, (ax + bx) / 2 + nx * probe, (ay + by) / 2 + ny * probe) >= level) {
        nx = -nx;
        ny = -ny;
      }
      if ((bx - ax) * ny - (by - ay) * nx < 0) [ax, ay, bx, by] = [bx, by, ax, ay];
      return { ax, ay, bx, by, nx, ny };
    }),
  );
  let best = 0;
  heat.data.forEach((v, i) => {
    if (v > heat.data[best]) best = i;
  });
  const peak: [number, number] = [((best % heat.nx) + 0.5) * heat.cell, (Math.floor(best / heat.nx) + 0.5) * heat.cell];
  return { field, grid, walls, peak };
}

/** Each plate's bottom and top (metres) with `plates` of them up: a plate rises from the one below. */
export function terraces(plates: number, count = LEVELS.length, height = RELIEF_HEIGHT) {
  const step = height / count;
  let below = 0;
  return Array.from({ length: count }, (_, k) => {
    const grow = smooth(plates - k);
    const plate = { bottom: below, top: below + step * grow, grow };
    below = plate.top;
    return plate;
  });
}

// ---------- The camera ----------

export interface View {
  scale: number;
  tilt: number;
  at: (x: number, y: number, z?: number) => [number, number];
  facing: (nx: number, ny: number) => number;
  side: (nx: number, ny: number) => number;
}

/** Looking down from a corner (turned about 38°, down about 40°), fitted so every point in `extent` is in the box. */
export function reliefView(field: Field, box: { x: number; y: number; w: number; h: number }, extent: Point3[], turn: number, tilt: number): View {
  const cx = field.length_m / 2;
  const cy = field.width_m / 2;
  const cosT = Math.cos(turn);
  const sinT = Math.sin(turn);
  const sinE = Math.sin(tilt);
  const cosE = Math.cos(tilt);
  const plane = (x: number, y: number, z = 0): [number, number] => {
    const dx = x - cx;
    const dy = y - cy;
    return [dx * cosT - dy * sinT, (dx * sinT + dy * cosT) * sinE - z * cosE];
  };
  let u0 = Infinity;
  let u1 = -Infinity;
  let v0 = Infinity;
  let v1 = -Infinity;
  for (const [x, y, z] of extent) {
    const [u, v] = plane(x, y, z);
    u0 = Math.min(u0, u);
    u1 = Math.max(u1, u);
    v0 = Math.min(v0, v);
    v1 = Math.max(v1, v);
  }
  const scale = Math.min(box.w / (u1 - u0), box.h / (v1 - v0));
  const ox = box.x + (box.w - (u1 - u0) * scale) / 2 - u0 * scale;
  const oy = box.y + (box.h - (v1 - v0) * scale) / 2 - v0 * scale;
  return {
    scale,
    tilt,
    at: (x, y, z = 0) => {
      const [u, v] = plane(x, y, z);
      return [ox + u * scale, oy + v * scale];
    },
    facing: (nx, ny) => nx * sinT + ny * cosT,
    side: (nx, ny) => nx * cosT - ny * sinT,
  };
}

// ---------- Drawing ----------

const LIME: RGB = [203, 250, 115];
const PAPER: RGB = [238, 238, 229];
const DUSK: RGB = [22, 38, 25];
const TURF = { top: [17, 27, 19] as RGB, lit: [12, 19, 14] as RGB, dark: [7, 11, 8] as RGB };
const rgba = ([r, g, b]: RGB, a = 1) => `rgba(${r},${g},${b},${a.toFixed(3)})`;
const mix = (a: RGB, b: RGB, u: number): RGB => [0, 1, 2].map((i) => Math.round(lerp(a[i], b[i], u))) as RGB;
const darker = (c: RGB, amount: number): RGB => c.map((v) => Math.round(v * (1 - amount))) as RGB;
export const hexRGB = (hex: string): RGB => {
  const v = hex.replace("#", "");
  return [0, 2, 4].map((i) => Number.parseInt(v.slice(i, i + 2), 16)) as RGB;
};

/** A plate's colour: dusk green where you only passed through, rising to lime at the top,
 *  all leaning a little towards the level's colour (as the website card's tint does). */
export function plateColour(k: number, count: number, tint: RGB): RGB {
  const base = k === count - 1 ? LIME : mix(DUSK, LIME, 0.1 + 0.6 * (k / (count - 1)) ** 1.4);
  return mix(base, tint, k === count - 1 ? 0.35 : 0.22);
}

const turfOf = (field: Field) => ({ x0: -MARGIN, x1: field.length_m + MARGIN, y0: -MARGIN, y1: field.width_m + MARGIN });

export function reliefExtent(model: ReliefModel): Point3[] {
  const t = turfOf(model.field);
  const ground: [number, number][] = [[t.x0, t.y0], [t.x1, t.y0], [t.x1, t.y1], [t.x0, t.y1]];
  return [...ground.map(([x, y]): Point3 => [x, y, 0]), ...ground.map(([x, y]): Point3 => [x, y, -TURF_DEPTH]), [model.peak[0], model.peak[1], RELIEF_HEIGHT + 0.6]];
}

/** The camera for a card of this size: `pointer` (-0.5..0.5) turns it a little. */
export function cardView(model: ReliefModel, width: number, height: number, pointer = 0): View {
  const pad = Math.max(10, width * 0.05);
  return reliefView(model.field, { x: pad, y: pad * 1.3, w: width - pad * 2, h: height - pad * 2.3 }, reliefExtent(model), 0.66 + pointer * 0.3, 0.7);
}

function path(ctx: CanvasRenderingContext2D, view: View, points: [number, number, number?][]) {
  ctx.beginPath();
  points.forEach(([x, y, z = 0], i) => {
    const [sx, sy] = view.at(x, y, z);
    if (i === 0) ctx.moveTo(sx, sy);
    else ctx.lineTo(sx, sy);
  });
}

/** Paints one zone's area flat at height z, one canvas pixel per sample. */
function plateTop(grid: ReliefField, level: number, colour: RGB): HTMLCanvasElement {
  const canvas = document.createElement("canvas");
  canvas.width = grid.nx;
  canvas.height = grid.ny;
  const ctx = canvas.getContext("2d");
  if (!ctx) return canvas;
  const image = ctx.createImageData(grid.nx, grid.ny);
  grid.values.forEach((v, i) => {
    if (v >= level) image.data.set([colour[0], colour[1], colour[2], 255], i * 4);
  });
  ctx.putImageData(image, 0, 0);
  return canvas;
}

const topsCache = new WeakMap<ReliefModel, Map<string, HTMLCanvasElement[]>>();
function topsFor(model: ReliefModel, tint: RGB): HTMLCanvasElement[] {
  const key = tint.join();
  let byTint = topsCache.get(model);
  if (!byTint) topsCache.set(model, (byTint = new Map()));
  let tops = byTint.get(key);
  if (!tops) {
    tops = LEVELS.map((level, k) => plateTop(model.grid, level, mix(plateColour(k, LEVELS.length, tint), PAPER, k === LEVELS.length - 1 ? 0 : 0.08)));
    byTint.set(key, tops);
  }
  return tops;
}

export interface ReliefOptions {
  /** the level's colour, which the plates lean towards */
  tint: RGB;
  /** -0.5..0.5, from the pointer */
  pointer?: number;
  /** mark the top plate "Most time here" once it's up */
  label?: boolean;
}

/** Draws the model into a canvas context already scaled to CSS pixels (width x height). */
export function drawRelief(ctx: CanvasRenderingContext2D, width: number, height: number, model: ReliefModel, plates: number, { tint, pointer = 0, label = true }: ReliefOptions) {
  const unit = width / 320;
  const view = cardView(model, width, height, pointer);
  const { field } = model;
  ctx.clearRect(0, 0, width, height);
  const glow = ctx.createRadialGradient(width * 0.5, height * 0.45, 0, width * 0.5, height * 0.5, Math.max(width, height) * 0.75);
  glow.addColorStop(0, "#142316");
  glow.addColorStop(1, "#070c08");
  ctx.fillStyle = glow;
  ctx.fillRect(0, 0, width, height);

  // the turf: the sides you can see (the left one lighter), its top, then the lines
  const t = turfOf(field);
  const sides: { normal: [number, number]; from: [number, number]; to: [number, number] }[] = [
    { normal: [0, 1], from: [t.x0, t.y1], to: [t.x1, t.y1] },
    { normal: [1, 0], from: [t.x1, t.y1], to: [t.x1, t.y0] },
    { normal: [0, -1], from: [t.x1, t.y0], to: [t.x0, t.y0] },
    { normal: [-1, 0], from: [t.x0, t.y0], to: [t.x0, t.y1] },
  ];
  ctx.lineWidth = 0.8;
  for (const { normal, from, to } of sides) {
    if (view.facing(...normal) <= 0.001) continue;
    path(ctx, view, [[...from, 0], [...to, 0], [...to, -TURF_DEPTH], [...from, -TURF_DEPTH]]);
    ctx.closePath();
    ctx.fillStyle = rgba(view.side(...normal) < 0 ? TURF.lit : TURF.dark);
    ctx.fill();
    ctx.strokeStyle = rgba(PAPER, 0.12);
    ctx.stroke();
  }
  path(ctx, view, [[t.x0, t.y0], [t.x1, t.y0], [t.x1, t.y1], [t.x0, t.y1]]);
  ctx.closePath();
  ctx.fillStyle = rgba(TURF.top);
  ctx.fill();
  ctx.strokeStyle = rgba(PAPER, 0.12);
  ctx.stroke();
  const L = field.length_m;
  const W = field.width_m;
  const ring = (cx: number, cy: number, r: number, a0: number, a1: number, steps = 40) =>
    Array.from({ length: steps + 1 }, (_, i): [number, number] => {
      const a = lerp(a0, a1, i / steps);
      return [cx + r * Math.cos(a), cy + r * Math.sin(a)];
    });
  ctx.strokeStyle = rgba(PAPER, 0.18);
  ctx.lineWidth = unit;
  for (const points of [
    [[0, 0], [L, 0], [L, W], [0, W], [0, 0]] as [number, number][],
    [[field.halfway_x_m, 0], [field.halfway_x_m, W]] as [number, number][],
    ring(field.halfway_x_m, W / 2, 3, 0, Math.PI * 2, 64),
    ring(0, field.goal_centre_y_m, 4.5, -Math.PI / 2, Math.PI / 2),
    ring(L, field.goal_centre_y_m, 4.5, Math.PI / 2, Math.PI * 1.5),
  ]) {
    path(ctx, view, points);
    ctx.stroke();
  }

  // the plates, bottom up: walls in three tones by the way they face, the top, the edge
  const tops = topsFor(model, tint);
  const levels = terraces(plates);
  const last = LEVELS.length - 1;
  model.walls.forEach((walls, k) => {
    const { bottom, top, grow } = levels[k];
    if (grow <= 0.001) return;
    const colour = plateColour(k, LEVELS.length, tint);
    const tones: Wall[][] = [[], [], []];
    for (const wall of walls) {
      if (view.facing(wall.nx, wall.ny) <= 0) continue;
      const side = view.side(wall.nx, wall.ny);
      tones[side < -0.35 ? 0 : side < 0.35 ? 1 : 2].push(wall);
    }
    tones.forEach((batch, tone) => {
      if (!batch.length) return;
      ctx.beginPath();
      for (const w of batch) {
        const a0 = view.at(w.ax, w.ay, bottom);
        const b0 = view.at(w.bx, w.by, bottom);
        const b1 = view.at(w.bx, w.by, top);
        const a1 = view.at(w.ax, w.ay, top);
        ctx.moveTo(a0[0], a0[1]);
        ctx.lineTo(b0[0], b0[1]);
        ctx.lineTo(b1[0], b1[1]);
        ctx.lineTo(a1[0], a1[1]);
        ctx.closePath();
      }
      ctx.fillStyle = rgba(darker(colour, [0.3, 0.48, 0.64][tone]));
      ctx.fill();
    });
    const [ox, oy] = view.at(0, 0, top);
    const [ax, ay] = view.at(1, 0, top);
    const [bx, by] = view.at(0, 1, top);
    ctx.save();
    ctx.globalAlpha = clamp(grow * 1.6);
    ctx.transform(ax - ox, ay - oy, bx - ox, by - oy, ox, oy);
    const step = model.grid.step;
    ctx.drawImage(tops[k], step / 2, step / 2, model.grid.nx * step, model.grid.ny * step);
    ctx.restore();
    ctx.strokeStyle = rgba(k === last ? LIME : mix(colour, LIME, 0.35), (0.4 + 0.07 * k) * grow);
    ctx.lineWidth = (0.7 + 0.1 * k) * unit;
    ctx.beginPath();
    for (const w of walls) {
      const s = view.at(w.ax, w.ay, top);
      const e = view.at(w.bx, w.by, top);
      ctx.moveTo(s[0], s[1]);
      ctx.lineTo(e[0], e[1]);
    }
    ctx.stroke();
  });

  // the busiest spot, marked on the top plate once it's there
  const marked = clamp(plates - last);
  if (label && marked > 0) {
    const [px, py] = view.at(model.peak[0], model.peak[1], levels[last].top);
    ctx.globalAlpha = marked;
    ctx.fillStyle = rgba(LIME);
    ctx.beginPath();
    ctx.arc(px, py, 2.8 * unit, 0, Math.PI * 2);
    ctx.fill();
    const size = Math.max(8, 8.5 * unit);
    ctx.font = `500 ${size.toFixed(1)}px "DM Mono", ui-monospace, monospace`;
    const text = "MOST TIME HERE";
    const wide = ctx.measureText(text).width;
    let lx = px + 13 * unit;
    let ly = py + 3 * unit;
    if (lx + wide > width - 10) {
      lx = px - wide / 2;
      ly = py + 14 * unit + size;
    }
    ctx.fillStyle = "rgba(7, 12, 8, .6)";
    ctx.fillRect(lx - 4 * unit, ly - size, wide + 8 * unit, size + 4 * unit);
    ctx.fillStyle = rgba(PAPER, 0.92);
    ctx.fillText(text, lx, ly);
    ctx.globalAlpha = 1;
  }
}
