import type { Box, Cam, Footage } from "../data/replay";

// The follow-cam: a virtual camera operator for the replay footage. From where a player's box
// is in each camera (replay.json, ten times a second) it plans a shot for one stretch of the
// match: which camera to use, and a window that frames the player, glides with them, leaves a
// little room in the direction they're running, and cuts (never pans) when the other camera
// sees them better. It plans from the whole stretch at once, the way an editor would, so the
// frame never lags behind the player. Coordinates are the footage's frame (replay.json `frame`).

export interface Crop {
  x: number;
  y: number;
  w: number;
  h: number;
}

/** How tight the shot is: the window is this many player-heights tall ("wide" = the whole frame height). */
export type Zoom = "close" | "follow" | "wide";
export const ZOOM_HEIGHTS: Record<Zoom, number> = { close: 6, follow: 9, wide: Number.POSITIVE_INFINITY };
/** Never tighter than this many frame pixels: the replay footage is 720p, and closer only adds blur. */
export const MIN_WINDOW = 330;

export interface ShotPlan {
  hz: number;
  /** first sample of the plan */
  i0: number;
  frame: [number, number];
  /** output width / height */
  aspect: number;
  /** the camera on screen at each sample */
  cam: Cam[];
  /** where the window is centred and how tall it is, smoothed, at each sample */
  cx: Float32Array;
  cy: Float32Array;
  h: Float32Array;
  /** 1 where the camera on screen sees the player at that sample */
  seen: Uint8Array;
}

export interface ShotAt {
  cam: Cam;
  crop: Crop;
  /** the player's box at that moment in the camera on screen, null while it can't see them */
  box: Box | null;
}

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

/** The window around one box, before any smoothing. */
export function cropFor(box: Box, frame: [number, number], aspect: number, zoom: Zoom): Crop {
  const fh = frame[1];
  const tall = Math.max(8, box[3] - box[1]);
  const h = clamp(tall * ZOOM_HEIGHTS[zoom], Math.min(fh, MIN_WINDOW), fh);
  return fitWindow((box[0] + box[2]) / 2, (box[1] + box[3]) / 2, h, frame, aspect);
}

/** A window of height h centred on (cx, cy), the output's shape, slid (never squashed) inside the frame. */
export function fitWindow(cx: number, cy: number, h: number, frame: [number, number], aspect: number): Crop {
  const [fw, fh] = frame;
  let hh = Math.min(h, fh);
  let w = hh * aspect;
  if (w > fw) {
    w = fw;
    hh = w / aspect;
  }
  return { x: clamp(cx - w / 2, 0, fw - w), y: clamp(cy - hh / 2, 0, fh - hh), w, h: hh };
}

function boxIn(b: Int16Array, i: number): Box | null {
  if (4 * i + 3 >= b.length || b[4 * i] < 0) return null;
  return [b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]];
}

/** Gaussian smoothing of v over [a, b), sigma in samples; NaN-free input. */
function smoothSpan(v: Float32Array, a: number, b: number, sigma: number): void {
  if (b - a < 2 || sigma <= 0) return;
  const r = Math.ceil(sigma * 2.5);
  const weights = Array.from({ length: 2 * r + 1 }, (_, k) => Math.exp(-((k - r) ** 2) / (2 * sigma * sigma)));
  const src = v.slice(a, b);
  for (let i = a; i < b; i++) {
    let sum = 0;
    let wsum = 0;
    for (let k = -r; k <= r; k++) {
      const j = i + k;
      if (j < a || j >= b) continue;
      const w = weights[k + r];
      sum += src[j - a] * w;
      wsum += w;
    }
    v[i] = sum / wsum;
  }
}

/**
 * Plans the shot for [t0, t1]. The camera is the replay's own steadied choice (footage.auto);
 * through moments neither camera has the player, the shot holds where it was.
 */
export function planShot(footage: Footage, t0: number, t1: number, aspect: number, zoom: Zoom = "follow"): ShotPlan | null {
  const { hz, frame, n } = footage;
  const i0 = clamp(Math.floor(t0 * hz), 0, n - 1);
  const i1 = clamp(Math.ceil(t1 * hz), 0, n - 1);
  const len = i1 - i0 + 1;
  if (len < 2) return null;

  // 1. The camera at each sample: the replay's choice, held through gaps.
  const cam: Cam[] = new Array(len);
  const firstCam = footage.auto.slice(i0, i1 + 1).find((c): c is Cam => !!c);
  if (!firstCam) return null;
  let current: Cam = firstCam;
  for (let k = 0; k < len; k++) {
    const c = footage.auto[i0 + k];
    if (c) current = c;
    cam[k] = current;
  }

  // 2. Where the window wants to be at each sample the camera sees the player.
  const cx = new Float32Array(len).fill(Number.NaN);
  const cy = new Float32Array(len).fill(Number.NaN);
  const h = new Float32Array(len).fill(Number.NaN);
  const seen = new Uint8Array(len);
  for (let k = 0; k < len; k++) {
    const box = boxIn(footage.boxes[cam[k]], i0 + k);
    if (!box) continue;
    const c = cropFor(box, frame, aspect, zoom);
    cx[k] = (box[0] + box[2]) / 2;
    cy[k] = (box[1] + box[3]) / 2;
    h[k] = c.h;
    seen[k] = 1;
  }

  // 3. One camera at a time: fill its gaps, lead the runner, smooth. Cuts stay cuts.
  let a = 0;
  while (a < len) {
    let b = a + 1;
    while (b < len && cam[b] === cam[a]) b++;
    fillSpan(cx, a, b);
    fillSpan(cy, a, b);
    fillSpan(h, a, b);
    if (Number.isFinite(cx[a])) {
      leadSpan(cx, a, b, hz, frame[0]);
      smoothSpan(cx, a, b, 0.4 * hz);
      smoothSpan(cy, a, b, 0.4 * hz);
      smoothSpan(h, a, b, 1.0 * hz);
    }
    a = b;
  }

  // 4. A camera that never saw the player in this stretch (all gap) borrows its neighbour's frame centre.
  for (let k = 0; k < len; k++) {
    if (Number.isFinite(cx[k])) continue;
    cx[k] = frame[0] / 2;
    cy[k] = frame[1] / 2;
    h[k] = frame[1];
  }
  return { hz, i0, frame, aspect, cam, cx, cy, h, seen };
}

/** Linear fill inside [a, b): gaps between known samples are bridged; the ends hold. */
function fillSpan(v: Float32Array, a: number, b: number): void {
  let last = -1;
  for (let k = a; k < b; k++) {
    if (!Number.isFinite(v[k])) continue;
    if (last < 0) for (let j = a; j < k; j++) v[j] = v[k];
    else for (let j = last + 1; j < k; j++) v[j] = v[last] + ((v[k] - v[last]) * (j - last)) / (k - last);
    last = k;
  }
  if (last >= 0) for (let j = last + 1; j < b; j++) v[j] = v[last];
}

/** Room ahead of the runner: shift the centre a little the way they're heading (we know where they go next). */
function leadSpan(cx: Float32Array, a: number, b: number, hz: number, frameW: number): void {
  const k = Math.max(1, Math.round(0.3 * hz));
  const src = cx.slice(a, b);
  const limit = frameW * 0.05;
  for (let i = a; i < b; i++) {
    const p = Math.max(a, i - k);
    const q = Math.min(b - 1, i + k);
    if (q <= p) continue;
    const velocity = (src[q - a] - src[p - a]) / ((q - p) / hz);
    cx[i] = src[i - a] + clamp(velocity * 0.35, -limit, limit);
  }
}

/** The shot at second t: eased between samples of one camera, a clean cut where the camera changes. */
export function shotAt(plan: ShotPlan, footage: Footage, t: number): ShotAt {
  const f = clamp(t * plan.hz - plan.i0, 0, plan.cam.length - 1);
  const k = Math.floor(f);
  const j = Math.min(plan.cam.length - 1, k + 1);
  const u = plan.cam[j] === plan.cam[k] ? f - k : 0;
  const mix = (v: Float32Array) => v[k] + (v[j] - v[k]) * u;
  const cam = plan.cam[k];
  const crop = fitWindow(mix(plan.cx), mix(plan.cy), mix(plan.h), plan.frame, plan.aspect);
  const b = footage.boxes[cam];
  const box = plan.seen[k] || plan.seen[j] ? boxEased(b, plan.i0 + k, plan.i0 + j, u) : null;
  return { cam, crop, box };
}

function boxEased(b: Int16Array, i: number, j: number, u: number): Box | null {
  const p = boxIn(b, i);
  const q = boxIn(b, j);
  if (p && q) return [p[0] + (q[0] - p[0]) * u, p[1] + (q[1] - p[1]) * u, p[2] + (q[2] - p[2]) * u, p[3] + (q[3] - p[3]) * u];
  return p ?? q;
}

/** Share of [t0, t1] in which some camera has the player: a moment worth showing is mostly in view. */
export function seenShare(footage: Footage, t0: number, t1: number): number {
  const i0 = clamp(Math.floor(t0 * footage.hz), 0, footage.n - 1);
  const i1 = clamp(Math.ceil(t1 * footage.hz), 0, footage.n - 1);
  let seen = 0;
  for (let i = i0; i <= i1; i++) if (footage.auto[i]) seen++;
  return seen / (i1 - i0 + 1);
}
