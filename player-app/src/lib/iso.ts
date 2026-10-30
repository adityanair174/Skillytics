import type { Field } from "../data/types";

// The pitch on match day, as skillytics.pro draws it: one camera looking down from a corner
// (no perspective), solids shaded by the way they face the light from the left, and one lit
// part. Shared by the Passport card's zones (lib/relief.ts), "Where you played" and the
// match-day plan, so every 3D pitch in the app is the same pitch.

export type RGB = [number, number, number];
export type Point3 = [number, number, number];

export const LIME: RGB = [203, 250, 115];
export const PAPER: RGB = [238, 238, 229];
export const SHADOW: RGB = [0, 0, 0];
const TURF = { top: [17, 27, 19] as RGB, lit: [12, 19, 14] as RGB, dark: [7, 11, 8] as RGB };
const METAL = { top: [66, 74, 67] as RGB, lit: [44, 51, 46] as RGB, dark: [25, 30, 27] as RGB };
const LENS = { top: LIME, lit: [166, 210, 92] as RGB, dark: [104, 138, 58] as RGB };
export const TURF_DEPTH = 0.7;

const lerp = (a: number, b: number, u: number) => a + (b - a) * u;
export const rgba = ([r, g, b]: RGB, a = 1) => `rgba(${r},${g},${b},${a.toFixed(3)})`;
export const mix = (a: RGB, b: RGB, u: number): RGB => [0, 1, 2].map((i) => Math.round(lerp(a[i], b[i], u))) as RGB;
export const darker = (c: RGB, amount: number): RGB => c.map((v) => Math.round(v * (1 - amount))) as RGB;
export const hexRGB = (hex: string): RGB => {
  const v = hex.replace("#", "");
  return [0, 2, 4].map((i) => Number.parseInt(v.slice(i, i + 2), 16)) as RGB;
};

export interface View {
  scale: number;
  turn: number;
  tilt: number;
  at: (x: number, y: number, z?: number) => [number, number];
  /** how near a point on the pitch is to the viewer: paint the nearer ones later */
  depth: (x: number, y: number) => number;
  /** how far a face with outward normal (nx, ny) turns towards the viewer (> 0 is seen) */
  facing: (nx: number, ny: number) => number;
  /** which way that face points on screen, -1 (left) to 1 (right) */
  side: (nx: number, ny: number) => number;
}

/** Turned `turn` about the pitch, looking down at `tilt`, fitted so every point in `extent` is in the box. */
export function isoView(field: Field, box: { x: number; y: number; w: number; h: number }, extent: Point3[], turn: number, tilt: number): View {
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
    turn,
    tilt,
    at: (x, y, z = 0) => {
      const [u, v] = plane(x, y, z);
      return [ox + u * scale, oy + v * scale];
    },
    depth: (x, y) => (x - cx) * sinT + (y - cy) * cosT,
    facing: (nx, ny) => nx * sinT + ny * cosT,
    side: (nx, ny) => nx * cosT - ny * sinT,
  };
}

export function shape(ctx: CanvasRenderingContext2D, view: View, points: (readonly [number, number] | readonly [number, number, number])[]) {
  ctx.beginPath();
  points.forEach((p, i) => {
    const [sx, sy] = view.at(p[0], p[1], p[2] ?? 0);
    if (i === 0) ctx.moveTo(sx, sy);
    else ctx.lineTo(sx, sy);
  });
}

/** The ground the pitch is marked on, `margin` metres past the lines (`near` in front of the near touchline). */
export const turfOf = (field: Field, margin = 0.8, near = margin) => ({ x0: -margin, x1: field.length_m + margin, y0: -margin, y1: field.width_m + near });

/** The night backdrop, the turf (the sides you can see, then its top) and the pitch's lines. */
export function drawSlab(ctx: CanvasRenderingContext2D, view: View, field: Field, width: number, height: number, margin = 0.8, near = margin) {
  const unit = width / 320;
  const glow = ctx.createRadialGradient(width * 0.5, height * 0.45, 0, width * 0.5, height * 0.5, Math.max(width, height) * 0.75);
  glow.addColorStop(0, "#142316");
  glow.addColorStop(1, "#070c08");
  ctx.fillStyle = glow;
  ctx.fillRect(0, 0, width, height);
  const t = turfOf(field, margin, near);
  const sides: { normal: [number, number]; from: [number, number]; to: [number, number] }[] = [
    { normal: [0, 1], from: [t.x0, t.y1], to: [t.x1, t.y1] },
    { normal: [1, 0], from: [t.x1, t.y1], to: [t.x1, t.y0] },
    { normal: [0, -1], from: [t.x1, t.y0], to: [t.x0, t.y0] },
    { normal: [-1, 0], from: [t.x0, t.y0], to: [t.x0, t.y1] },
  ];
  ctx.lineWidth = 0.8;
  for (const { normal, from, to } of sides) {
    if (view.facing(...normal) <= 0.001) continue;
    shape(ctx, view, [[...from, 0], [...to, 0], [...to, -TURF_DEPTH], [...from, -TURF_DEPTH]]);
    ctx.closePath();
    ctx.fillStyle = rgba(view.side(...normal) < 0 ? TURF.lit : TURF.dark);
    ctx.fill();
    ctx.strokeStyle = rgba(PAPER, 0.12);
    ctx.stroke();
  }
  shape(ctx, view, [[t.x0, t.y0], [t.x1, t.y0], [t.x1, t.y1], [t.x0, t.y1]]);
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
    shape(ctx, view, points);
    ctx.stroke();
  }
}

/** A solid box (centre and half sizes in metres, turned `yaw` about the upright). */
function block(ctx: CanvasRenderingContext2D, view: View, [cx, cy, cz]: Point3, [hx, hy, hz]: Point3, yaw: number, tones: { top: RGB; lit: RGB; dark: RGB }, alpha: number) {
  const c = Math.cos(yaw);
  const s = Math.sin(yaw);
  const at = (f: number, w: number, z: number): Point3 => [cx + f * c - w * s, cy + f * s + w * c, cz + z];
  const face = (points: Point3[], colour: RGB) => {
    shape(ctx, view, points);
    ctx.closePath();
    ctx.fillStyle = rgba(colour, alpha);
    ctx.fill();
    ctx.strokeStyle = rgba(PAPER, 0.24 * alpha);
    ctx.lineWidth = 0.8;
    ctx.stroke();
  };
  const sides: { normal: [number, number]; from: [number, number]; to: [number, number] }[] = [
    { normal: [c, s], from: [hx, -hy], to: [hx, hy] },
    { normal: [-s, c], from: [hx, hy], to: [-hx, hy] },
    { normal: [-c, -s], from: [-hx, hy], to: [-hx, -hy] },
    { normal: [s, -c], from: [-hx, -hy], to: [hx, -hy] },
  ];
  for (const { normal, from, to } of sides) {
    if (view.facing(...normal) <= 0.001) continue;
    face([at(from[0], from[1], hz), at(to[0], to[1], hz), at(to[0], to[1], -hz), at(from[0], from[1], -hz)], view.side(...normal) < 0 ? tones.lit : tones.dark);
  }
  face([at(-hx, -hy, hz), at(hx, -hy, hz), at(hx, hy, hz), at(-hx, hy, hz)], tones.top);
}

/** A goal on its line (end -1 is x = 0, 1 is x = length): posts, crossbar, a frame sloping back, a net. */
export function drawGoal(ctx: CanvasRenderingContext2D, view: View, field: Field, end: -1 | 1) {
  const x = end < 0 ? 0 : field.length_m;
  const depth = 1.2;
  const height = Math.min(2.13, field.goal_width_m * 0.45);
  const backH = height * 0.52;
  const bx = x + end * depth;
  const a = field.goal_centre_y_m - field.goal_width_m / 2;
  const b = field.goal_centre_y_m + field.goal_width_m / 2;
  const stroke = (points: Point3[]) => {
    shape(ctx, view, points);
    ctx.stroke();
  };
  ctx.save();
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.strokeStyle = rgba(PAPER, 0.12);
  ctx.lineWidth = 0.8;
  for (let i = 1; i < 8; i++) {
    const y = lerp(a, b, i / 8);
    stroke([[x, y, height], [bx, y, backH], [bx, y, 0]]);
  }
  ctx.strokeStyle = rgba(PAPER, 0.5);
  ctx.lineWidth = Math.max(1.2, view.scale * 0.08);
  for (const y of [a, b]) stroke([[x, y, 0], [x, y, height], [bx, y, backH], [bx, y, 0], [x, y, 0]]);
  stroke([[x, a, height], [x, b, height]]);
  stroke([[bx, a, backH], [bx, b, backH]]);
  ctx.restore();
}

/** Where the cameras stand: one mast at the halfway line behind the near touchline. */
export const mastOf = (field: Field) => ({ x: field.halfway_x_m, y: field.width_m + 1.6, height: 6, arm: 0.9 });

/** The mast: a base plate, the recorder box, the pole and an arm with the two cameras, lit while they film. */
export function drawMast(ctx: CanvasRenderingContext2D, view: View, field: Field, lit: number) {
  const { x, y, height, arm } = mastOf(field);
  block(ctx, view, [x, y, 0.08], [0.5, 0.5, 0.08], 0, METAL, 1);
  block(ctx, view, [x, y - 0.24, 1.55], [0.2, 0.11, 0.28], 0, METAL, 1);
  const [px, base] = view.at(x, y, 0.16);
  const [, tip] = view.at(x, y, height);
  const half = Math.max(1.4, view.scale * 0.11);
  ctx.fillStyle = rgba(METAL.lit);
  ctx.fillRect(px - half, tip, half, base - tip);
  ctx.fillStyle = rgba(METAL.dark);
  ctx.fillRect(px, tip, half, base - tip);
  const tones = { top: mix(METAL.top, LENS.top, lit), lit: mix(METAL.lit, LENS.lit, lit), dark: mix(METAL.dark, LENS.dark, lit) };
  const third = field.length_m / 4;
  const cameras: Point3[] = [[x - arm, y, height], [x + arm, y, height]];
  const camera = ([cx, cy, cz]: Point3, aimX: number) => {
    if (lit > 0) {
      const [sx, sy] = view.at(cx, cy, cz);
      ctx.fillStyle = rgba(LIME, 0.14 * lit);
      ctx.beginPath();
      ctx.arc(sx, sy, Math.max(9, view.scale * 0.9), 0, Math.PI * 2);
      ctx.fill();
    }
    block(ctx, view, [cx, cy, cz], [0.42, 0.19, 0.19], Math.atan2(field.width_m / 2 - cy, aimX - cx), tones, 1);
  };
  camera(cameras[0], x - third);
  block(ctx, view, [x, y, height], [arm, 0.09, 0.09], 0, METAL, 1);
  camera(cameras[1], x + third);
}

/** A player standing on the pitch: a shadow, a body and a head (lit for "you"). `size` draws them
 *  larger than life where the picture is small next to its words (the saved mission card). */
export function drawFigure(ctx: CanvasRenderingContext2D, view: View, x: number, y: number, colour: RGB, lit = false, size = 1) {
  const [fx, fy] = view.at(x, y, 0);
  const r = Math.max(2.4, view.scale * 0.27) * size;
  const [, hips] = view.at(x, y, 0.28 * size);
  const [, shoulders] = view.at(x, y, 1.12 * size);
  const [, head] = view.at(x, y, 1.6 * size);
  ctx.fillStyle = rgba(SHADOW, 0.5);
  ctx.beginPath();
  ctx.ellipse(fx, fy, r * 1.6, r * 1.6 * Math.sin(view.tilt), 0, 0, Math.PI * 2);
  ctx.fill();
  if (lit) {
    ctx.fillStyle = rgba(LIME, 0.2);
    ctx.beginPath();
    ctx.arc(fx, hips, r * 2.8, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.lineCap = "round";
  for (const [c, w, a] of [[SHADOW, r * 2 + 2, 0.55], [colour, r * 2, 1]] as [RGB, number, number][]) {
    ctx.strokeStyle = rgba(c, a);
    ctx.lineWidth = w;
    ctx.beginPath();
    ctx.moveTo(fx, hips);
    ctx.lineTo(fx, shoulders);
    ctx.stroke();
  }
  ctx.lineCap = "butt";
  ctx.fillStyle = rgba(SHADOW, 0.55);
  ctx.beginPath();
  ctx.arc(fx, head, r * 0.82 + 1, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = rgba(colour);
  ctx.beginPath();
  ctx.arc(fx, head, r * 0.82, 0, Math.PI * 2);
  ctx.fill();
}
