import { positionAt } from "../data/load";
import type { Field, Track } from "../data/types";
import type { Prepared } from "./frame";
import { type Fit, type Pt, project } from "./homography";
import { clamp, easeInOutCubic, easeOutCubic, lerp, smoothstep } from "./motion";
import { drawPitch, fitPitch, lightPool, px, py, vignette, youMark } from "./pitch";

// The arrival, the moment Find yourself is built around. Once you confirm it's you,
// everything else in the frame falls dark, the camera pushes in, and a lime trail leaves
// your feet in the real frame: where you came from and where you went next, growing out
// of the second we found you. Then the turf itself folds flat into the top-down pitch,
// the trail still drawing as it goes, until your whole game is laid out.
//
// The fold uses a camera-to-pitch mapping fitted from the players' feet (lib/homography).
// Without a good fit it cross-fades instead.

/** when "There you are" comes in */
export const ARRIVE_AT = 4;
/** when the whole trail is drawn */
export const SETTLED_AT = 6.6;

export interface Arrival {
  frame: Prepared;
  /** how the frame sat on screen when you were found */
  cam: { s: number; offY: number; pan: number };
  fit: Fit | null;
  field: Field;
  track: Track;
  /** the track smoothed for drawing */
  trail: { x: Float32Array; y: Float32Array };
  hz: number;
  /** the frame's second */
  t0: number;
  duration: number;
  /** your box in the frame, frame pixels */
  box: [number, number, number, number];
  /** the light's radius on screen when you confirmed */
  lightR: number;
}

/** Seconds of your game drawn either side of the found moment, by time since you confirmed. */
export function trailExtent(tau: number, full: number): number {
  if (tau < 1) return 0;
  if (tau < 2.6) return 4 * easeOutCubic((tau - 1) / 1.6);
  if (tau < ARRIVE_AT) return 4 + 6 * ((tau - 2.6) / (ARRIVE_AT - 2.6));
  return Math.min(full, 10 + Math.max(0, full - 10) * easeInOutCubic(clamp((tau - ARRIVE_AT) / (SETTLED_AT - ARRIVE_AT), 0, 1)));
}

/**
 * What the turf-glow layer (lib/turfGlow) shows at this moment: where the pitch sits, which
 * stretch of the trail has been laid out, and how strongly, once the turf has folded flat.
 */
export function arrivalGlow(a: Arrival, w: number, h: number, tau: number): { view: { ox: number; oy: number; s: number }; lo: number; hi: number; amount: number } {
  const v = fitPitch(w, h, a.field, Math.max(24, w * 0.06));
  const m = easeInOutCubic(clamp((tau - 2.4) / 1.6, 0, 1));
  const ext = trailExtent(tau, Math.max(a.t0, a.duration - a.t0));
  const n = a.trail.x.length;
  return {
    view: { ox: v.ox, oy: v.oy, s: v.s },
    lo: Math.max(0, Math.floor((a.t0 - ext) * a.hz)),
    hi: ext > 0 ? Math.min(n - 1, Math.ceil((a.t0 + ext) * a.hz)) : -1,
    amount: smoothstep(0.8, 1, m),
  };
}

const lerpPt = (a: Pt, b: Pt, t: number): Pt => ({ x: lerp(a.x, b.x, t), y: lerp(a.y, b.y, t) });

/** One textured triangle: the part of the frame at `s0..s2` drawn at `d0..d2`. */
function drawTri(ctx: CanvasRenderingContext2D, img: CanvasImageSource, s0: Pt, s1: Pt, s2: Pt, d0: Pt, d1: Pt, d2: Pt) {
  const den = s0.x * (s1.y - s2.y) + s1.x * (s2.y - s0.y) + s2.x * (s0.y - s1.y);
  if (Math.abs(den) < 1e-6) return;
  const a = (d0.x * (s1.y - s2.y) + d1.x * (s2.y - s0.y) + d2.x * (s0.y - s1.y)) / den;
  const c = (d0.x * (s2.x - s1.x) + d1.x * (s0.x - s2.x) + d2.x * (s1.x - s0.x)) / den;
  const e = (d0.x * (s1.x * s2.y - s2.x * s1.y) + d1.x * (s2.x * s0.y - s0.x * s2.y) + d2.x * (s0.x * s1.y - s1.x * s0.y)) / den;
  const b = (d0.y * (s1.y - s2.y) + d1.y * (s2.y - s0.y) + d2.y * (s0.y - s1.y)) / den;
  const d = (d0.y * (s2.x - s1.x) + d1.y * (s0.x - s2.x) + d2.y * (s1.x - s0.x)) / den;
  const f = (d0.y * (s1.x * s2.y - s2.x * s1.y) + d1.y * (s2.x * s0.y - s0.x * s2.y) + d2.y * (s0.x * s1.y - s1.x * s0.y)) / den;
  // grow the clip a hair past each edge so neighbouring triangles don't show seams
  const cx = (d0.x + d1.x + d2.x) / 3;
  const cy = (d0.y + d1.y + d2.y) / 3;
  const grow = (p: Pt) => {
    const dx = p.x - cx;
    const dy = p.y - cy;
    const len = Math.hypot(dx, dy) || 1;
    return { x: p.x + (dx / len) * 0.8, y: p.y + (dy / len) * 0.8 };
  };
  const [g0, g1, g2] = [grow(d0), grow(d1), grow(d2)];
  ctx.save();
  ctx.beginPath();
  ctx.moveTo(g0.x, g0.y);
  ctx.lineTo(g1.x, g1.y);
  ctx.lineTo(g2.x, g2.y);
  ctx.closePath();
  ctx.clip();
  ctx.transform(a, b, c, d, e, f);
  ctx.drawImage(img, 0, 0);
  ctx.restore();
}

export function drawArrival(ctx: CanvasRenderingContext2D, a: Arrival, w: number, h: number, tau: number): void {
  const { field, fit, frame } = a;
  const v = fitPitch(w, h, field, Math.max(24, w * 0.06));
  const dark = smoothstep(0, 0.8, tau);
  const push = easeInOutCubic(clamp((tau - 0.2) / 1.6, 0, 1));
  const m = easeInOutCubic(clamp((tau - 2.4) / 1.6, 0, 1));
  const [bx0, by0, bx1, by1] = a.box;
  const foot = { x: (bx0 + bx1) / 2, y: by1 };
  const centre = { x: (bx0 + bx1) / 2, y: (by0 + by1) / 2 };

  // camera space: frame pixels -> screen, pushing in on your feet and drifting them to centre
  const base = (p: Pt): Pt => ({ x: p.x * a.cam.s - a.cam.pan, y: p.y * a.cam.s + a.cam.offY });
  const F = base(foot);
  const zoom = 1 + 0.65 * push;
  const shift = { x: (w / 2 - F.x) * push * 0.6, y: (h * 0.56 - F.y) * push * 0.6 };
  const cam = (p: Pt): Pt => {
    const q = base(p);
    return { x: F.x + (q.x - F.x) * zoom + shift.x, y: F.y + (q.y - F.y) * zoom + shift.y };
  };
  const onPitch = (p: Pt): Pt => ({ x: px(v, p.x), y: py(v, p.y) });

  const me = positionAt(a.track, a.t0, a.hz);
  const mePitch: Pt | null = me ? { x: me[0], y: me[1] } : fit ? project(fit.h, foot) : null;
  // nudge the trail so it leaves exactly from your feet, whatever the fit's local error
  const anchor = fit && mePitch ? project(fit.inv, mePitch) : null;
  const nudge = anchor ? { x: foot.x - anchor.x, y: foot.y - anchor.y } : { x: 0, y: 0 };

  ctx.fillStyle = "#0b1013";
  ctx.fillRect(0, 0, w, h);

  // 1 · the frame: everything but you falls dark as the camera pushes in
  const frameA = fit ? 1 - smoothstep(0, 0.25, m) : 1 - smoothstep(0, 0.7, m);
  if (frameA > 0.01) {
    ctx.save();
    ctx.translate(F.x + shift.x, F.y + shift.y);
    ctx.scale(zoom, zoom);
    ctx.translate(-F.x, -F.y);
    const dw = frame.w * a.cam.s;
    const dh = frame.h * a.cam.s;
    ctx.globalAlpha = frameA * (1 - 0.65 * dark);
    ctx.drawImage(frame.dark, -a.cam.pan, a.cam.offY, dw, dh);
    const c = base(centre);
    const r = lerp(a.lightR, Math.max(46, (by1 - by0) * a.cam.s * 1.05), dark);
    ctx.save();
    ctx.beginPath();
    ctx.arc(c.x, c.y, r, 0, Math.PI * 2);
    ctx.clip();
    ctx.globalAlpha = frameA;
    ctx.drawImage(frame.lit, -a.cam.pan, a.cam.offY, dw, dh);
    const soft = ctx.createRadialGradient(c.x, c.y, r * 0.45, c.x, c.y, r);
    soft.addColorStop(0, "rgba(11,16,19,0)");
    soft.addColorStop(1, `rgba(11,16,19,${0.55 + 0.3 * dark})`);
    ctx.fillStyle = soft;
    ctx.fillRect(c.x - r, c.y - r, r * 2, r * 2);
    ctx.restore();
    ctx.restore();
  }

  // 2 · the turf folds flat: the frame on a mesh over the pitch, from camera to top-down
  if (fit && m > 0 && m < 1) {
    const alpha = smoothstep(0, 0.2, m) * (1 - smoothstep(0.55, 1, m));
    if (alpha > 0.01) {
      ctx.save();
      ctx.globalAlpha = alpha * 0.3; // dim: the world stays dark while it folds, you stay lit
      const nx = 12;
      const ny = 8;
      const margin = 2;
      const grid: { s: Pt | null; d: Pt }[][] = [];
      for (let j = 0; j <= ny; j++) {
        const row: { s: Pt | null; d: Pt }[] = [];
        for (let i = 0; i <= nx; i++) {
          const P = { x: -margin + ((field.length_m + 2 * margin) * i) / nx, y: -margin + ((field.width_m + 2 * margin) * j) / ny };
          const s = project(fit.inv, P);
          row.push({ s, d: s ? lerpPt(cam(s), onPitch(P), m) : onPitch(P) });
        }
        grid.push(row);
      }
      for (let j = 0; j < ny; j++) {
        for (let i = 0; i < nx; i++) {
          const [p00, p10, p01, p11] = [grid[j][i], grid[j][i + 1], grid[j + 1][i], grid[j + 1][i + 1]];
          if (!p00.s || !p10.s || !p01.s || !p11.s) continue;
          drawTri(ctx, frame.lit, p00.s, p10.s, p11.s, p00.d, p10.d, p11.d);
          drawTri(ctx, frame.lit, p00.s, p11.s, p01.s, p00.d, p11.d, p01.d);
        }
      }
      ctx.restore();
    }
  }

  // 3 · the pitch the app knows, arriving underneath the fold
  const pitchA = fit ? smoothstep(0.45, 1, m) : smoothstep(0.3, 1, m);
  if (pitchA > 0.01) {
    ctx.save();
    ctx.globalAlpha = pitchA;
    drawPitch(ctx, v, field, { grass: 0.8, lines: 0.16 });
    ctx.restore();
  }

  // 4 · the trail, out of your feet in both directions of time
  const full = Math.max(a.t0, a.duration - a.t0);
  const ext = trailExtent(tau, full);
  const where = (i: number): Pt | null => {
    const P = { x: a.trail.x[i], y: a.trail.y[i] };
    if (!Number.isFinite(P.x)) return null;
    if (m >= 1) return onPitch(P);
    if (!fit) return m > 0.5 ? onPitch(P) : null;
    const s = project(fit.inv, P);
    if (!s) return onPitch(P);
    return lerpPt(cam({ x: s.x + nudge.x, y: s.y + nudge.y }), onPitch(P), m);
  };
  if (ext > 0) {
    const n = a.trail.x.length;
    const i0 = Math.max(0, Math.floor((a.t0 - ext) * a.hz));
    const i1 = Math.min(n - 1, Math.ceil((a.t0 + ext) * a.hz));
    ctx.save();
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.strokeStyle = "rgba(215,255,83,0.82)";
    ctx.lineWidth = lerp(3.2 * zoom * 0.8, Math.max(1.6, v.s * 0.16), m);
    ctx.shadowColor = "rgba(215,255,83,0.65)";
    ctx.shadowBlur = 10;
    ctx.beginPath();
    let pen = false;
    for (let i = i0; i <= i1; i++) {
      const p = where(i);
      if (!p) {
        pen = false;
        continue;
      }
      if (pen) ctx.lineTo(p.x, p.y);
      else ctx.moveTo(p.x, p.y);
      pen = true;
    }
    ctx.stroke();
    ctx.restore();
    // the two growing ends glow while the game is still being laid out
    if (ext < full) {
      for (const i of [i0, i1]) {
        const p = where(i);
        if (p) lightPool(ctx, p.x, p.y, 26, 0.7);
      }
    }
  }

  // 5 · you, at the second we found you
  const you = mePitch ? lerpPt(cam(foot), onPitch(mePitch), fit ? m : smoothstep(0.3, 1, m)) : cam(foot);
  const youA = smoothstep(0.5, 1.1, tau);
  lightPool(ctx, you.x, you.y, lerp((by1 - by0) * a.cam.s * zoom * 1.1, v.s * 4, m), 0.5 + 0.4 * youA);
  if (youA > 0.01) youMark(ctx, you.x, you.y, lerp(6, Math.max(4.5, v.s * 0.34), m), youA);
  vignette(ctx, w, h, lerp(0.7, 0.6, m));
}
