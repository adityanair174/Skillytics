// Descriptive analysis of one player's trusted positions.
// These numbers drive *where to look* (bands, windows, colour of a trail); they are
// never shown as measurements. Shown numbers come only from the pipeline's metrics.

import type { Field, Track } from "./types";

export const REPORT_SPEED_CAP_MPS = 9.5; // mirrors product_pipeline distance_metrics
const WINDOW_S = 15;

export type Band = "far" | "centre" | "near";
export type Third = "left" | "middle" | "right";

export interface Span {
  start: number; // seconds
  end: number;
}

export interface PlayerAnalysis {
  present: number;
  observedS: number;
  avg: { x: number; y: number } | null;
  ellipse: { rx: number; ry: number; angle: number } | null;
  bands: Record<Band, number>; // share of present samples, 0..1
  thirds: Record<Third, number>;
  /** smoothed speed per sample in m/s, NaN where unknown */
  speed: Float32Array;
  /** distance per step (sample i-1 -> i), NaN where the step is not trustworthy */
  step: Float32Array;
  busiest: (Span & { rate: number; typical: number }) | null;
  halves: { firstRate: number; secondRate: number; firstSeen: number; secondSeen: number } | null;
  /** continuous stretches spent in each band, longest first */
  bandRuns: Record<Band, Span[]>;
  thirdRuns: Record<Third, Span[]>;
  /** fraction of pitch cells (1 m) the player visited */
  reach: number;
}

export function bandOf(y: number, field: Field): Band {
  const w = field.width_m / 3;
  return y < w ? "far" : y < 2 * w ? "centre" : "near";
}

export function thirdOf(x: number, field: Field): Third {
  const l = field.length_m / 3;
  return x < l ? "left" : x < 2 * l ? "middle" : "right";
}

export function bandSpan(band: Band, field: Field): [number, number] {
  const w = field.width_m / 3;
  return band === "far" ? [0, w] : band === "centre" ? [w, 2 * w] : [2 * w, field.width_m];
}

export function thirdSpan(third: Third, field: Field): [number, number] {
  const l = field.length_m / 3;
  return third === "left" ? [0, l] : third === "middle" ? [l, 2 * l] : [2 * l, field.length_m];
}

function runs<K extends string>(labels: (K | null)[], hz: number, minS: number): Record<K, Span[]> {
  const out = {} as Record<K, Span[]>;
  let current: K | null = null;
  let start = 0;
  let gap = 0;
  const close = (endIndex: number) => {
    if (current == null) return;
    const span = { start: start / hz, end: endIndex / hz };
    if (span.end - span.start >= minS) (out[current] ??= []).push(span);
  };
  labels.forEach((label, i) => {
    if (label === current) {
      gap = 0;
      return;
    }
    if (label == null && current != null && gap < Math.round(hz)) {
      gap += 1; // ride through gaps under a second
      return;
    }
    close(i - gap);
    current = label;
    start = i;
    gap = 0;
  });
  close(labels.length - gap);
  for (const key of Object.keys(out) as K[]) out[key].sort((a, b) => b.end - b.start - (a.end - a.start));
  return out;
}

export function analysePlayer(track: Track, hz: number, field: Field): PlayerAnalysis {
  const n = track.x.length;
  const speed = new Float32Array(n).fill(Number.NaN);
  const step = new Float32Array(n).fill(Number.NaN);
  const maxStep = REPORT_SPEED_CAP_MPS / hz;

  let present = 0;
  let sx = 0;
  let sy = 0;
  const bandCount: Record<Band, number> = { far: 0, centre: 0, near: 0 };
  const thirdCount: Record<Third, number> = { left: 0, middle: 0, right: 0 };
  const bandLabels: (Band | null)[] = [];
  const thirdLabels: (Third | null)[] = [];
  const cells = new Set<number>();

  for (let i = 0; i < n; i++) {
    const x = track.x[i];
    const y = track.y[i];
    if (!Number.isFinite(x)) {
      bandLabels.push(null);
      thirdLabels.push(null);
      continue;
    }
    present += 1;
    sx += x;
    sy += y;
    const band = bandOf(y, field);
    const third = thirdOf(x, field);
    bandCount[band] += 1;
    thirdCount[third] += 1;
    bandLabels.push(band);
    thirdLabels.push(third);
    cells.add(Math.floor(x) * 100 + Math.floor(y));
    if (i > 0 && Number.isFinite(track.x[i - 1])) {
      const d = Math.hypot(x - track.x[i - 1], y - track.y[i - 1]);
      if (d <= maxStep) step[i] = d;
    }
  }

  // Speed from a +/-2 sample chord: steadier than per-step differences.
  for (let i = 2; i < n - 2; i++) {
    if (Number.isFinite(track.x[i - 2]) && Number.isFinite(track.x[i + 2]) && Number.isFinite(track.x[i])) {
      const v = Math.hypot(track.x[i + 2] - track.x[i - 2], track.y[i + 2] - track.y[i - 2]) / (4 / hz);
      speed[i] = Math.min(v, REPORT_SPEED_CAP_MPS);
    }
  }

  const avg = present ? { x: sx / present, y: sy / present } : null;
  let ellipse: PlayerAnalysis["ellipse"] = null;
  if (avg && present > 10) {
    let cxx = 0;
    let cyy = 0;
    let cxy = 0;
    for (let i = 0; i < n; i++) {
      if (!Number.isFinite(track.x[i])) continue;
      const dx = track.x[i] - avg.x;
      const dy = track.y[i] - avg.y;
      cxx += dx * dx;
      cyy += dy * dy;
      cxy += dx * dy;
    }
    cxx /= present;
    cyy /= present;
    cxy /= present;
    const tr = cxx + cyy;
    const det = cxx * cyy - cxy * cxy;
    const l1 = tr / 2 + Math.sqrt(Math.max(0, (tr * tr) / 4 - det));
    const l2 = tr / 2 - Math.sqrt(Math.max(0, (tr * tr) / 4 - det));
    ellipse = { rx: Math.sqrt(Math.max(l1, 0)), ry: Math.sqrt(Math.max(l2, 0)), angle: 0.5 * Math.atan2(2 * cxy, cxx - cyy) };
  }

  // Busiest 15 s: ground per observed second inside a sliding window.
  const win = Math.round(WINDOW_S * hz);
  const rates: { start: number; rate: number }[] = [];
  for (let s = 0; s + win <= n; s += Math.round(hz)) {
    let dist = 0;
    let seen = 0;
    for (let i = s; i < s + win; i++) {
      if (Number.isFinite(step[i])) {
        dist += step[i];
        seen += 1;
      }
    }
    if (seen >= win * 0.6) rates.push({ start: s, rate: dist / (seen / hz) });
  }
  let busiest: PlayerAnalysis["busiest"] = null;
  if (rates.length >= 3) {
    const sorted = [...rates].sort((a, b) => a.rate - b.rate);
    const typical = sorted[Math.floor(sorted.length / 2)].rate;
    const best = rates.reduce((a, b) => (b.rate > a.rate ? b : a));
    busiest = { start: best.start / hz, end: (best.start + win) / hz, rate: best.rate, typical };
  }

  const half = Math.floor(n / 2);
  const halfStats = (from: number, to: number) => {
    let dist = 0;
    let seen = 0;
    for (let i = from; i < to; i++) {
      if (Number.isFinite(step[i])) {
        dist += step[i];
        seen += 1;
      }
    }
    return { rate: seen ? dist / (seen / hz) : 0, seen: seen / (to - from) };
  };
  const first = halfStats(1, half);
  const second = halfStats(half, n);

  return {
    present,
    observedS: present / hz,
    avg,
    ellipse,
    bands: {
      far: present ? bandCount.far / present : 0,
      centre: present ? bandCount.centre / present : 0,
      near: present ? bandCount.near / present : 0,
    },
    thirds: {
      left: present ? thirdCount.left / present : 0,
      middle: present ? thirdCount.middle / present : 0,
      right: present ? thirdCount.right / present : 0,
    },
    speed,
    step,
    busiest,
    halves: { firstRate: first.rate, secondRate: second.rate, firstSeen: first.seen, secondSeen: second.seen },
    bandRuns: runs(bandLabels, hz, 2.5),
    thirdRuns: runs(thirdLabels, hz, 2.5),
    reach: cells.size / (Math.ceil(field.length_m) * Math.ceil(field.width_m)),
  };
}
