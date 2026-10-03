// A plane-to-plane mapping between the camera picture and the pitch, fitted from the
// players themselves: where each one's feet are in the frame, and where the tracker put
// them on the pitch at that second. It only drives the Find yourself transition (the
// trail at your feet, the turf folding flat), so a metre or so of fisheye error at the
// frame's edges is fine; nothing is measured with it.

export interface Pt {
  x: number;
  y: number;
}

/** Row-major 3x3, h[8] = 1. */
export type Mat3 = number[];

export function project(h: Mat3, p: Pt): Pt | null {
  const w = h[6] * p.x + h[7] * p.y + h[8];
  if (Math.abs(w) < 1e-9) return null;
  return { x: (h[0] * p.x + h[1] * p.y + h[2]) / w, y: (h[3] * p.x + h[4] * p.y + h[5]) / w };
}

function mul(a: Mat3, b: Mat3): Mat3 {
  const out = new Array(9).fill(0);
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) for (let k = 0; k < 3; k++) out[r * 3 + c] += a[r * 3 + k] * b[k * 3 + c];
  return out;
}

export function invert(h: Mat3): Mat3 | null {
  const [a, b, c, d, e, f, g, i, j] = h;
  const A = e * j - f * i;
  const B = -(d * j - f * g);
  const C = d * i - e * g;
  const det = a * A + b * B + c * C;
  if (Math.abs(det) < 1e-12) return null;
  const inv = [A, -(b * j - c * i), b * f - c * e, B, a * j - c * g, -(a * f - c * d), C, -(a * i - b * g), a * e - b * d].map((v) => v / det);
  return inv.map((v) => v / inv[8]);
}

/** Moves points to mean 0, mean distance sqrt(2): keeps the solve well conditioned. */
function normaliser(points: Pt[]): Mat3 {
  const mx = points.reduce((s, p) => s + p.x, 0) / points.length;
  const my = points.reduce((s, p) => s + p.y, 0) / points.length;
  const md = points.reduce((s, p) => s + Math.hypot(p.x - mx, p.y - my), 0) / points.length || 1;
  const k = Math.SQRT2 / md;
  return [k, 0, -k * mx, 0, k, -k * my, 0, 0, 1];
}

/** Solves A x = b (n x n) by Gaussian elimination with partial pivoting. */
function solve(A: number[][], b: number[]): number[] | null {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col++) {
    let pivot = col;
    for (let r = col + 1; r < n; r++) if (Math.abs(M[r][col]) > Math.abs(M[pivot][col])) pivot = r;
    if (Math.abs(M[pivot][col]) < 1e-12) return null;
    [M[col], M[pivot]] = [M[pivot], M[col]];
    for (let r = col + 1; r < n; r++) {
      const f = M[r][col] / M[col][col];
      for (let c = col; c <= n; c++) M[r][c] -= f * M[col][c];
    }
  }
  const x = new Array(n).fill(0);
  for (let r = n - 1; r >= 0; r--) {
    let s = M[r][n];
    for (let c = r + 1; c < n; c++) s -= M[r][c] * x[c];
    x[r] = s / M[r][r];
  }
  return x;
}

/** Least-squares homography taking `src` to `dst` (at least four pairs, not all in a line). */
export function fitHomography(src: Pt[], dst: Pt[]): Mat3 | null {
  if (src.length < 4 || src.length !== dst.length) return null;
  const ts = normaliser(src);
  const td = normaliser(dst);
  const s = src.map((p) => project(ts, p) as Pt);
  const d = dst.map((p) => project(td, p) as Pt);
  // h33 = 1: two equations per pair in the other eight unknowns, solved via the normal equations
  const AtA = Array.from({ length: 8 }, () => new Array(8).fill(0));
  const Atb = new Array(8).fill(0);
  const add = (row: number[], rhs: number) => {
    for (let r = 0; r < 8; r++) {
      Atb[r] += row[r] * rhs;
      for (let c = 0; c < 8; c++) AtA[r][c] += row[r] * row[c];
    }
  };
  s.forEach((p, i) => {
    const q = d[i];
    add([p.x, p.y, 1, 0, 0, 0, -q.x * p.x, -q.x * p.y], q.x);
    add([0, 0, 0, p.x, p.y, 1, -q.y * p.x, -q.y * p.y], q.y);
  });
  const x = solve(AtA, Atb);
  if (!x) return null;
  const tdInv = invert(td);
  if (!tdInv) return null;
  const h = mul(mul(tdInv, [...x, 1]), ts);
  return h.map((v) => v / h[8]);
}

export interface Fit {
  /** camera picture -> pitch */
  h: Mat3;
  /** pitch -> camera picture */
  inv: Mat3;
  /** median error of the pairs it kept, in pitch units */
  median: number;
  used: number;
}

/** Fits, drops pairs far worse than the rest (a tracker slip, a box cut by the frame edge), fits again. */
export function fitRobust(src: Pt[], dst: Pt[]): Fit | null {
  let keep = src.map((_, i) => i);
  let h: Mat3 | null = null;
  let errors: number[] = [];
  for (let pass = 0; pass < 2; pass++) {
    h = fitHomography(
      keep.map((i) => src[i]),
      keep.map((i) => dst[i]),
    );
    if (!h) return null;
    const fitted = h;
    errors = keep.map((i) => {
      const p = project(fitted, src[i]);
      return p ? Math.hypot(p.x - dst[i].x, p.y - dst[i].y) : Number.POSITIVE_INFINITY;
    });
    const median = [...errors].sort((a, b) => a - b)[Math.floor(errors.length / 2)];
    const next = keep.filter((_, k) => errors[k] <= Math.max(1.5, median * 3));
    if (next.length === keep.length || next.length < 5) break;
    keep = next;
  }
  if (!h) return null;
  const inv = invert(h);
  if (!inv) return null;
  const sorted = [...errors].sort((a, b) => a - b);
  return { h, inv, median: sorted[Math.floor(sorted.length / 2)], used: errors.length };
}
