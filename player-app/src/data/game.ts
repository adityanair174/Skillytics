// Game context: what happened around the player, so a story can say what it meant.
// Everything here is derived from positions (directional) and, with the user's
// sign-off, ball *position* as context only. Touches, possession and passing stay
// withheld: nothing here counts or attributes ball events.

import type { Span } from "./analysis";
import type { Field, MatchData, TeamId, Track } from "./types";

// ---------------------------------------------------------------- territory

const CELL = 1;
const SIGMA = 3.2;
export const TERRITORY_STEP = 2; // every 2nd sample: 5 Hz keyframes

export interface TerritoryField {
  nx: number;
  ny: number;
  /** per keyframe control in -1..1 (+ = team_a) */
  frames: Float32Array[];
  /** per keyframe team_a share of the contested pitch, 0..1 */
  share: Float32Array;
  hz: number;
}

const territoryCache = new WeakMap<MatchData, TerritoryField>();

/** Per-team Gaussian influence on a 1 m grid, zero-phase smoothed in time. */
export function computeTerritory(data: MatchData): TerritoryField {
  const cached = territoryCache.get(data);
  if (cached) return cached;
  const { field } = data.bundle.match;
  const nx = Math.ceil(field.length_m / CELL);
  const ny = Math.ceil(field.width_m / CELL);
  const players = data.tracks.filter((t) => t.team === "team_a" || t.team === "team_b");
  const inv = 1 / (2 * SIGMA * SIGMA);
  const raw: Float32Array[] = [];
  for (let i = 0; i < data.n; i += TERRITORY_STEP) {
    const a = new Float32Array(nx * ny);
    const b = new Float32Array(nx * ny);
    for (const p of players) {
      const x = p.x[i];
      if (!Number.isFinite(x)) continue;
      const y = p.y[i];
      const target = p.team === "team_a" ? a : b;
      for (let gy = 0; gy < ny; gy++) {
        const dy = gy + 0.5 - y;
        for (let gx = 0; gx < nx; gx++) {
          const dx = gx + 0.5 - x;
          target[gy * nx + gx] += Math.exp(-(dx * dx + dy * dy) * inv);
        }
      }
    }
    const c = new Float32Array(nx * ny);
    for (let k = 0; k < c.length; k++) c[k] = (a[k] - b[k]) / (a[k] + b[k] + 0.15);
    raw.push(c);
  }
  const alpha = 0.22;
  const fwd = raw.map((f) => new Float32Array(f));
  for (let t = 1; t < fwd.length; t++) for (let k = 0; k < fwd[t].length; k++) fwd[t][k] = fwd[t - 1][k] + alpha * (raw[t][k] - fwd[t - 1][k]);
  const frames = fwd.map((f) => new Float32Array(f));
  for (let t = frames.length - 2; t >= 0; t--)
    for (let k = 0; k < frames[t].length; k++) frames[t][k] = frames[t + 1][k] + alpha * (fwd[t][k] - frames[t + 1][k]);
  const share = new Float32Array(frames.length);
  frames.forEach((f, t) => {
    let pa = 0;
    let pb = 0;
    for (const v of f) {
      if (v > 0.1) pa += 1;
      else if (v < -0.1) pb += 1;
    }
    share[t] = pa + pb ? pa / (pa + pb) : 0.5;
  });
  const out = { nx, ny, frames, share, hz: data.hz / TERRITORY_STEP };
  territoryCache.set(data, out);
  return out;
}

// ---------------------------------------------------------------- the game's arc

export type ArcKind = "lost-grip" | "took-over" | "held" | "chased" | "level";

export interface GameArc {
  kind: ArcKind;
  /** focus team's smoothed share of contested ground, 5 Hz */
  share: Float32Array;
  hz: number;
  /** seconds; when the balance of the game changed hands, if it did */
  turn: number | null;
  /** seconds the opening phase lasted */
  opening: number;
}

function movingAverage(values: Float32Array, half: number): Float32Array {
  const out = new Float32Array(values.length);
  for (let i = 0; i < values.length; i++) {
    let sum = 0;
    let n = 0;
    for (let k = Math.max(0, i - half); k <= Math.min(values.length - 1, i + half); k++) {
      sum += values[k];
      n += 1;
    }
    out[i] = sum / n;
  }
  return out;
}

const ON_TOP = 0.6;
const BEHIND = 0.4;

export function gameArc(data: MatchData, focusTeam: TeamId): GameArc {
  const territory = computeTerritory(data);
  const hz = territory.hz;
  const mine = territory.share.map((s) => (focusTeam === "team_a" ? s : 1 - s));
  // the first seconds are tracking warm-up: start the arc once enough players are seen
  const share = movingAverage(mine, Math.round(3 * hz));
  const n = share.length;
  const lead = Math.min(n, Math.round(15 * hz));
  let openingMean = 0;
  for (let i = 0; i < lead; i++) openingMean += share[i];
  openingMean /= Math.max(1, lead);
  const mean = share.reduce((a, b) => a + b, 0) / Math.max(1, n);

  const startedOnTop = openingMean >= ON_TOP;
  const startedBehind = openingMean <= BEHIND;
  let turn: number | null = null;
  if (startedOnTop || startedBehind) {
    for (let i = lead; i < n; i++) {
      const crossed = startedOnTop ? share[i] < ON_TOP - 0.02 : share[i] > BEHIND + 0.02;
      if (!crossed) continue;
      let after = 0;
      for (let k = i; k < n; k++) after += share[k];
      after /= n - i;
      const changed = startedOnTop ? after < 0.55 : after > 0.45;
      if (changed && n - i >= 8 * hz) {
        turn = i / hz;
        break;
      }
    }
  }
  let kind: ArcKind;
  if (turn !== null) kind = startedOnTop ? "lost-grip" : "took-over";
  else if (mean >= 0.58) kind = "held";
  else if (mean <= 0.42) kind = "chased";
  else kind = "level";
  return { kind, share, hz, turn, opening: turn ?? n / hz };
}

// ---------------------------------------------------------------- ball spells (context only)

export type Side = "far" | "near";
export type Response = "followed" | "stayed" | "other" | "unseen";

export interface BallSpell extends Span {
  side: Side;
  response: Response;
}

const MIN_SPELL_S = 1.5;
const BRIDGE_S = 0.5;

/** Spells where the ball sat near a touchline, and what the player did while it was there. */
export function ballSpells(data: MatchData, track: Track): BallSpell[] {
  const W = data.bundle.match.field.width_m;
  const hz = data.hz;
  const sideOf = (y: number): Side | null => (y < W / 3 ? "far" : y > (2 * W) / 3 ? "near" : null);
  const spells: BallSpell[] = [];
  let side: Side | null = null;
  let start = 0;
  let lastHit = 0;
  const close = (end: number) => {
    if (side && (end - start) / hz >= MIN_SPELL_S) spells.push({ side, start: start / hz, end: end / hz, response: "unseen" });
  };
  for (let i = 0; i < data.n; i++) {
    const by = data.ball.y[i];
    const s = Number.isFinite(by) ? sideOf(by) : null;
    if (s && s === side) {
      lastHit = i;
      continue;
    }
    if (s === null && side && i - lastHit <= BRIDGE_S * hz) continue;
    close(lastHit + 1);
    side = s;
    start = i;
    lastHit = i;
  }
  close(lastHit + 1);

  const third = W / 3;
  for (const spell of spells) {
    const from = Math.round(spell.start * hz);
    const to = Math.round(spell.end * hz);
    let seen = 0;
    let same = 0;
    let centre = 0;
    for (let i = from; i < to; i++) {
      const y = track.y[i];
      if (!Number.isFinite(y)) continue;
      seen += 1;
      if (y >= third && y <= 2 * third) centre += 1;
      else if ((spell.side === "far" && y < third) || (spell.side === "near" && y > 2 * third)) same += 1;
    }
    if (seen < 0.5 * (to - from)) spell.response = "unseen";
    else if (same / seen >= 0.5) spell.response = "followed";
    else if (centre / seen >= 0.7) spell.response = "stayed";
    else spell.response = "other";
  }
  return spells;
}

export type BallPatternKind = "contrast" | "stayed" | "followed-both";

export interface BallPattern {
  kind: BallPatternKind;
  /** the side to work on (where the player stayed), or the side they always chased toward */
  side: Side;
  /** spells on that side that show the habit */
  spells: BallSpell[];
  /** spells on the other side, when they tell the other half of the story */
  other: BallSpell[];
}

export function ballPattern(spells: BallSpell[]): BallPattern | null {
  const by = (side: Side, response: Response) => spells.filter((s) => s.side === side && s.response === response);
  const seen = (side: Side) => spells.filter((s) => s.side === side && s.response !== "unseen");
  const all = (side: Side, response: Response) => seen(side).length >= 2 && by(side, response).length === seen(side).length;

  for (const side of ["near", "far"] as const) {
    const other: Side = side === "near" ? "far" : "near";
    if (all(side, "stayed") && all(other, "followed")) return { kind: "contrast", side, spells: by(side, "stayed"), other: by(other, "followed") };
  }
  for (const side of ["near", "far"] as const) {
    if (all(side, "stayed")) return { kind: "stayed", side, spells: by(side, "stayed"), other: [] };
  }
  if (all("near", "followed") && all("far", "followed")) {
    return { kind: "followed-both", side: "near", spells: [...by("near", "followed"), ...by("far", "followed")].sort((a, b) => a.start - b.start), other: [] };
  }
  return null;
}

// ---------------------------------------------------------------- the people around you

export interface Partner {
  key: string;
  share: number; // of the samples the player was seen
}

/** The teammate who was most often the closest one to the player. */
export function nearestTeammate(data: MatchData, track: Track, team: TeamId): Partner | null {
  const mates = data.tracks.filter((t) => t.key !== track.key && t.team === team);
  const counts = new Map<string, number>();
  let seen = 0;
  for (let i = 0; i < data.n; i++) {
    const x = track.x[i];
    if (!Number.isFinite(x)) continue;
    seen += 1;
    let best: { key: string; d: number } | null = null;
    for (const m of mates) {
      const mx = m.x[i];
      if (!Number.isFinite(mx)) continue;
      const d = Math.hypot(mx - x, m.y[i] - track.y[i]);
      if (d <= 12 && (!best || d < best.d)) best = { key: m.key, d };
    }
    if (best) counts.set(best.key, (counts.get(best.key) ?? 0) + 1);
  }
  let top: Partner | null = null;
  for (const [key, c] of counts) if (!top || c > top.share) top = { key, share: c };
  return top && seen ? { key: top.key, share: top.share / seen } : null;
}

// ---------------------------------------------------------------- moments and measures

/** When the player's best full second happened (net displacement over 1 s). */
export function fastestMoment(track: Track, hz: number): number | null {
  const w = Math.round(hz);
  let best = 0;
  let at: number | null = null;
  for (let i = 0; i + w < track.x.length; i++) {
    const x0 = track.x[i];
    const x1 = track.x[i + w];
    if (!Number.isFinite(x0) || !Number.isFinite(x1)) continue;
    const d = Math.hypot(x1 - x0, track.y[i + w] - track.y[i]);
    if (d > best && d <= 9.5) {
      best = d;
      at = (i + w / 2) / hz;
    }
  }
  return at;
}

/** Distance in something a player can picture: lengths of the pitch they played on. */
export function lengthsPhrase(metres: number, field: Field): string {
  const r = metres / field.length_m;
  if (r < 0.75) return "under one length of this pitch";
  if (r < 1.25) return "about one length of this pitch";
  if (r < 1.75) return "about one and a half lengths of this pitch";
  if (r < 2.25) return "about two lengths of this pitch";
  if (r < 2.75) return "nearly three lengths of this pitch";
  if (r < 3.25) return "about three lengths of this pitch";
  return `about ${Math.round(r)} lengths of this pitch`;
}

/** Speed for drawing a rhythm line: 2 s moving average of the analysis speed, gaps kept. */
export function speedWave(speed: Float32Array, hz: number): Float32Array {
  const half = Math.round(hz);
  const out = new Float32Array(speed.length).fill(Number.NaN);
  for (let i = 0; i < speed.length; i++) {
    if (!Number.isFinite(speed[i])) continue;
    let sum = 0;
    let n = 0;
    for (let k = i - half; k <= i + half; k++) {
      const v = speed[k];
      if (Number.isFinite(v)) {
        sum += v;
        n += 1;
      }
    }
    out[i] = sum / n;
  }
  return out;
}
