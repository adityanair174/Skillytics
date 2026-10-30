import type { Overlay } from "../data/insights";
import type { Field } from "../data/types";
import { LIME, PAPER, type Point3, type View, drawFigure, drawGoal, drawMast, drawSlab, isoView, mastOf, rgba, shape, turfOf, TURF_DEPTH } from "./iso";

// The match-day plan on the pitch: your next match, as skillytics.pro draws it. The turf, the
// goals, the mast with its two cameras switching on; the strip your edge is about, lit on the
// ground; you standing where you usually play; and the run to try, drawn into the strip. The
// spot is yours (your average position); the run is a suggestion, never a prediction.

type Pt = { x: number; y: number };

/** turf in front of the near touchline, where the mast stands */
const NEAR = 2.4;

/** The strips (across the pitch's width, along its length) an edge is about. */
export function targetStrips(overlay: Overlay): [number, number][] {
  if (overlay.kind === "band" && overlay.axis === "y") return [[overlay.from, overlay.to]];
  if (overlay.kind === "bands" && overlay.axis === "y") return overlay.ranges;
  return [];
}

/** Where the run to try ends: the nearest point a metre and a half inside the nearest strip,
 *  a little forward of where you start. Null when you're already in it (or there's no strip). */
export function runTarget(you: Pt | null, strips: [number, number][], field: Field): Pt | null {
  if (!you || !strips.length) return null;
  let best: Pt | null = null;
  let bestDistance = Infinity;
  for (const [from, to] of strips) {
    if (you.y >= from && you.y <= to) return null;
    const inside = Math.min(1.5, (to - from) / 2);
    const y = you.y < from ? from + inside : to - inside;
    const distance = Math.abs(y - you.y);
    if (distance < bestDistance) {
      bestDistance = distance;
      best = { x: Math.min(field.length_m - 1.5, Math.max(1.5, you.x + Math.min(4, distance * 0.6))), y };
    }
  }
  return best;
}

export interface MatchDayFrame {
  strips: [number, number][];
  you: Pt | null;
  target: Pt | null;
  /** 0..1: the cameras switching on */
  lit: number;
  /** 0..1: how much of the run is drawn */
  run: number;
  /** 0..1: the strip lighting up */
  glow: number;
  /** how far the camera looks down (radians); steeper fills a tall picture */
  tilt?: number;
  /** how much larger than life to draw you (1 = true size) */
  figure?: number;
}

function extentOf(field: Field): Point3[] {
  const t = turfOf(field, 0.8, NEAR);
  const mast = mastOf(field);
  const ground: [number, number][] = [[t.x0, t.y0], [t.x1, t.y0], [t.x1, t.y1], [t.x0, t.y1]];
  return [...ground.map(([x, y]): Point3 => [x, y, 0]), ...ground.map(([x, y]): Point3 => [x, y, -TURF_DEPTH]), [mast.x, mast.y, mast.height + 0.5], [0, 0, 2], [field.length_m, 0, 2]];
}

export function matchDayView(field: Field, width: number, height: number, tilt = 0.62): View {
  const pad = Math.max(8, width * 0.04);
  return isoView(field, { x: pad, y: pad, w: width - pad * 2, h: height - pad * 2 }, extentOf(field), 0.66, tilt);
}

const quad = (a: Pt, c: Pt, b: Pt, t: number): Pt => ({
  x: (1 - t) * (1 - t) * a.x + 2 * (1 - t) * t * c.x + t * t * b.x,
  y: (1 - t) * (1 - t) * a.y + 2 * (1 - t) * t * c.y + t * t * b.y,
});

export function drawMatchDay(ctx: CanvasRenderingContext2D, width: number, height: number, field: Field, frame: MatchDayFrame) {
  const view = matchDayView(field, width, height, frame.tilt);
  // line widths and dashes grow with the picture (the saved mission card is 960 px wide)
  const unit = Math.max(1, width / 360);
  ctx.clearRect(0, 0, width, height);
  // the mast stands on the turf in front of the near touchline
  drawSlab(ctx, view, field, width, height, 0.8, NEAR);

  // the strip your edge is about, lit on the ground
  for (const [from, to] of frame.strips) {
    shape(ctx, view, [[0, from], [field.length_m, from], [field.length_m, to], [0, to]]);
    ctx.closePath();
    ctx.fillStyle = rgba(LIME, 0.1 * frame.glow);
    ctx.fill();
    ctx.setLineDash([3 * unit, 5 * unit]);
    ctx.strokeStyle = rgba(LIME, 0.45 * frame.glow);
    ctx.lineWidth = unit;
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // the run to try: a dashed curve from you into the strip, with an arrowhead
  const { you, target } = frame;
  if (you && target && frame.run > 0) {
    const control = { x: you.x + (target.x - you.x) * 0.15, y: you.y + (target.y - you.y) * 0.75 };
    const count = Math.max(2, Math.round(32 * frame.run));
    const points = Array.from({ length: count + 1 }, (_, i) => quad(you, control, target, (i / count) * frame.run));
    ctx.save();
    ctx.setLineDash([7 * unit, 7 * unit]);
    ctx.lineCap = "round";
    ctx.strokeStyle = rgba(LIME, 0.9);
    ctx.lineWidth = 2 * unit;
    shape(ctx, view, points.map((p) => [p.x, p.y] as const));
    ctx.stroke();
    ctx.setLineDash([]);
    if (frame.run >= 0.98) {
      const [ex, ey] = view.at(target.x, target.y);
      const prev = quad(you, control, target, 0.92);
      const [px, py] = view.at(prev.x, prev.y);
      const angle = Math.atan2(ey - py, ex - px);
      ctx.fillStyle = rgba(LIME, 0.9);
      ctx.beginPath();
      const head = 9 * unit;
      ctx.moveTo(ex + Math.cos(angle) * head, ey + Math.sin(angle) * head);
      ctx.lineTo(ex + Math.cos(angle + 2.5) * head, ey + Math.sin(angle + 2.5) * head);
      ctx.lineTo(ex + Math.cos(angle - 2.5) * head, ey + Math.sin(angle - 2.5) * head);
      ctx.fill();
    }
    ctx.restore();
  }

  // everything standing, back to front: the goals, the mast and you
  const mast = mastOf(field);
  const standing: { depth: number; draw: () => void }[] = [
    { depth: view.depth(0, field.goal_centre_y_m), draw: () => drawGoal(ctx, view, field, -1) },
    { depth: view.depth(field.length_m, field.goal_centre_y_m), draw: () => drawGoal(ctx, view, field, 1) },
    { depth: view.depth(mast.x, mast.y), draw: () => drawMast(ctx, view, field, frame.lit) },
  ];
  if (you) standing.push({ depth: view.depth(you.x, you.y), draw: () => drawFigure(ctx, view, you.x, you.y, LIME, true, frame.figure ?? 1) });
  standing.sort((a, b) => a.depth - b.depth).forEach(({ draw }) => draw());
  // a quiet ring where the run ends
  if (target && frame.run >= 0.98) {
    ctx.strokeStyle = rgba(PAPER, 0.5);
    ctx.lineWidth = unit;
    shape(ctx, view, Array.from({ length: 33 }, (_, i) => [target.x + 0.9 * Math.cos((i / 32) * Math.PI * 2), target.y + 0.9 * Math.sin((i / 32) * Math.PI * 2)] as const));
    ctx.stroke();
  }
}
