import type { Field } from "../data/types";

// Top-down pitch as the touchline cameras see it: x runs left -> right along the
// length, y runs from the far touchline (top) to the camera side (bottom).

export interface PitchView {
  ox: number;
  oy: number;
  s: number; // CSS px per metre
  w: number;
  h: number;
}

export function fitPitch(cw: number, ch: number, field: Field, pad = 18): PitchView {
  const s = Math.max(1, Math.min((cw - pad * 2) / field.length_m, (ch - pad * 2) / field.width_m));
  const w = field.length_m * s;
  const h = field.width_m * s;
  return { ox: (cw - w) / 2, oy: (ch - h) / 2, s, w, h };
}

export const px = (v: PitchView, x: number) => v.ox + x * v.s;
export const py = (v: PitchView, y: number) => v.oy + y * v.s;

export const COLORS = {
  dusk: "#0E1418",
  duskLift: "#161E23",
  grassNight: "#233029",
  grassDeep: "#18211C",
  floodlight: "#FFE9B8",
  sodium: "#FF9E3D",
  /** you, on every pitch */
  you: "#D7FF53",
  youCore: "#F7FFE0",
  chalk: "#E8EDF0",
  chalkDim: "#8A9AA3",
  kitRed: "#B0838A",
  kitBlue: "#7698B3",
  neutral: "#5D6B72",
};

export function kitColor(kit: "red" | "blue" | null | undefined): string {
  return kit === "red" ? COLORS.kitRed : kit === "blue" ? COLORS.kitBlue : COLORS.neutral;
}

interface PitchStyle {
  grass?: number; // 0..1 how much grass shows through the dark
  lines?: number; // line alpha
}

export function drawPitch(ctx: CanvasRenderingContext2D, v: PitchView, field: Field, style: PitchStyle = {}): void {
  const grass = style.grass ?? 1;
  const lines = style.lines ?? 0.2;
  const { ox, oy, w, h, s } = v;

  if (grass > 0) {
    ctx.save();
    ctx.globalAlpha = grass;
    const g = ctx.createLinearGradient(0, oy, 0, oy + h);
    g.addColorStop(0, COLORS.grassDeep);
    g.addColorStop(1, COLORS.grassNight);
    ctx.fillStyle = g;
    ctx.fillRect(ox, oy, w, h);
    // Mowing stripes, the way the turf actually reads from the cameras.
    const stripe = field.length_m / 14;
    ctx.fillStyle = "rgba(232,237,240,0.022)";
    for (let i = 0; i < 14; i += 2) ctx.fillRect(ox + i * stripe * s, oy, stripe * s, h);
    ctx.restore();
  }

  ctx.save();
  ctx.strokeStyle = `rgba(232,237,240,${lines})`;
  ctx.lineWidth = Math.max(1, s * 0.09);
  ctx.strokeRect(ox, oy, w, h);
  ctx.beginPath();
  ctx.moveTo(px(v, field.halfway_x_m), oy);
  ctx.lineTo(px(v, field.halfway_x_m), oy + h);
  ctx.stroke();
  ctx.fillStyle = `rgba(232,237,240,${lines})`;
  ctx.beginPath();
  ctx.arc(px(v, field.halfway_x_m), py(v, field.goal_centre_y_m), Math.max(1.5, s * 0.18), 0, Math.PI * 2);
  ctx.fill();
  // Goal mouths, drawn just outside the end lines.
  const g0 = py(v, field.goal_centre_y_m - field.goal_width_m / 2);
  const g1 = py(v, field.goal_centre_y_m + field.goal_width_m / 2);
  const depth = Math.max(3, s * 0.9);
  ctx.lineWidth = Math.max(1.2, s * 0.12);
  ctx.strokeStyle = `rgba(232,237,240,${Math.min(1, lines * 1.6)})`;
  ctx.beginPath();
  ctx.moveTo(ox, g0);
  ctx.lineTo(ox - depth, g0);
  ctx.lineTo(ox - depth, g1);
  ctx.lineTo(ox, g1);
  ctx.moveTo(ox + w, g0);
  ctx.lineTo(ox + w + depth, g0);
  ctx.lineTo(ox + w + depth, g1);
  ctx.lineTo(ox + w, g1);
  ctx.stroke();
  ctx.restore();
}

/** Darkens the frame edges: every frame is composed the way a floodlight composes. */
export function vignette(ctx: CanvasRenderingContext2D, w: number, h: number, strength = 0.55): void {
  const g = ctx.createRadialGradient(w / 2, h / 2, Math.min(w, h) * 0.25, w / 2, h / 2, Math.max(w, h) * 0.75);
  g.addColorStop(0, "rgba(14,20,24,0)");
  g.addColorStop(1, `rgba(14,20,24,${strength})`);
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, w, h);
}

/** A pool of floodlight: white core with a hint of lime at the falloff. Drawn additively. */
export function lightPool(ctx: CanvasRenderingContext2D, x: number, y: number, r: number, intensity = 1): void {
  if (intensity <= 0.001 || r <= 0) return;
  ctx.save();
  ctx.globalCompositeOperation = "lighter";
  const g = ctx.createRadialGradient(x, y, 0, x, y, r);
  g.addColorStop(0, `rgba(240,248,228,${0.3 * intensity})`);
  g.addColorStop(0.35, `rgba(222,240,190,${0.14 * intensity})`);
  g.addColorStop(0.7, `rgba(215,255,83,${0.045 * intensity})`);
  g.addColorStop(1, "rgba(215,255,83,0)");
  ctx.fillStyle = g;
  ctx.beginPath();
  ctx.arc(x, y, r, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}

/** The player: lime core, white-hot centre, soft bloom. */
export function youMark(ctx: CanvasRenderingContext2D, x: number, y: number, r: number, alpha = 1): void {
  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.globalCompositeOperation = "lighter";
  const bloom = ctx.createRadialGradient(x, y, 0, x, y, r * 3.2);
  bloom.addColorStop(0, "rgba(215,255,83,0.5)");
  bloom.addColorStop(1, "rgba(215,255,83,0)");
  ctx.fillStyle = bloom;
  ctx.beginPath();
  ctx.arc(x, y, r * 3.2, 0, Math.PI * 2);
  ctx.fill();
  ctx.globalCompositeOperation = "source-over";
  ctx.fillStyle = COLORS.you;
  ctx.beginPath();
  ctx.arc(x, y, r, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = COLORS.dusk;
  ctx.beginPath();
  ctx.arc(x, y, r * 0.42, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}
