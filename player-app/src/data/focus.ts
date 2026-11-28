import { type Band, type PlayerAnalysis, type Third, analysePlayer } from "./analysis";
import { isWholeMatch } from "./duration";
import { DEFAULT_ORDER, type EdgeId, type EdgeInput, edgeFor } from "./edge";
import { type BallPattern, type BallSpell, ballPattern, ballSpells } from "./game";
import { buildFindings, tempoFinding } from "./insights";
import { movementShown } from "./trust";
import type { MatchData, PlayerReport, Track } from "./types";

// Your focus: the one thing to take into your next match, chosen for you rather than read off
// a fixed list. Every focus this match shows is scored by how much it stands out against the
// other players in the same match (so a midfielder isn't told to go wide just for playing in
// the middle like everyone else), then nudged by what you told us (where you play, what you
// want from your football), then spread so a whole team isn't sent to do the same thing. A
// pattern that doesn't stand out isn't worth changing anything for. Nothing here is a grade.

export type PositionKind = "keeper" | "back" | "middle" | "front" | "everywhere";
export type Goal = "ball" | "engine" | "sharp" | "defend";

export interface Profile {
  position: PositionKind | null;
  goal: Goal | null;
}

export const NO_PROFILE: Profile = { position: null, goal: null };

/** What a player can want from their football, in their words. Each points the focus somewhere. */
export const GOALS: { id: Goal; label: string; detail: string }[] = [
  { id: "ball", label: "More of the ball", detail: "Be an option more often" },
  { id: "engine", label: "Last the whole game", detail: "Finish as strong as you start" },
  { id: "sharp", label: "Sharper bursts", detail: "More quick, busy moments" },
  { id: "defend", label: "Help my team defend", detail: "Be there when it turns" },
];

/** The card's position words (passport POSITIONS) as the focus reads them. */
export function positionKind(position: string): PositionKind | null {
  switch (position) {
    case "Goalkeeper":
      return "keeper";
    case "Defender":
      return "back";
    case "Midfielder":
      return "middle";
    case "Forward":
      return "front";
    case "All over":
      return "everywhere";
    default:
      return null;
  }
}

export const goalOf = (goal: string): Goal | null => (GOALS.some((g) => g.id === goal) ? (goal as Goal) : null);

/** Everything the focus reads about one player in one match. */
export interface FocusInput extends EdgeInput {
  key: string;
  report: PlayerReport;
  track: Track;
  analysis: PlayerAnalysis;
  pattern: BallPattern | null;
  spells: BallSpell[];
  /** a whole match, not a 90-second sample */
  whole: boolean;
  /** the pipeline played them as a keeper */
  keeper: boolean;
}

const inputs = new WeakMap<MatchData, Map<string, FocusInput | null>>();

/** One player's analysis, findings and ball pattern in a match, worked out once and shared. */
export function focusInput(data: MatchData, key: string): FocusInput | null {
  let byKey = inputs.get(data);
  if (!byKey) {
    byKey = new Map();
    inputs.set(data, byKey);
  }
  if (byKey.has(key)) return byKey.get(key) ?? null;
  const report = data.bundle.players.find((p) => p.key === key);
  const track = data.byKey.get(key);
  let input: FocusInput | null = null;
  if (report && track) {
    const { field, duration_s } = data.bundle.match;
    const analysis = analysePlayer(track, data.hz, field);
    const spells = ballSpells(data, track);
    const pattern = ballPattern(spells);
    const findings = buildFindings(report, analysis, field, data.hz, duration_s, pattern);
    input = {
      key,
      report,
      track,
      analysis,
      findings,
      pattern,
      spells,
      tempo: tempoFinding(report, analysis, duration_s),
      seenPct: report.coverage.pct ?? null,
      whole: isWholeMatch(duration_s),
      keeper: track.role === "keeper",
    };
  }
  byKey.set(key, input);
  return input;
}

// ---------------------------------------------------------------------------
// How much a pattern stands out: against this match's players.

interface Spread {
  median: number;
  spread: number;
}

/** How shares spread across this match's players: the yardstick a "habit" is measured against. */
export interface Norms {
  band: Record<Band, Spread>;
  third: Record<Third, Spread>;
  /** busiest fifteen seconds against your usual pace: over a whole match everyone's is high, so it's read against the others */
  busy: Spread;
  players: number;
}

function median(v: number[]): number {
  const s = [...v].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

/** Robust: 1.4826 x the median absolute deviation, never tighter than 5 points. */
function spreadOf(v: number[]): Spread {
  if (v.length < 3) return { median: v.length ? median(v) : 1 / 3, spread: 0.12 };
  const m = median(v);
  return { median: m, spread: Math.max(0.05, 1.4826 * median(v.map((x) => Math.abs(x - m)))) };
}

const busyRatio = (a: PlayerAnalysis) => (a.busiest && a.busiest.typical > 0 ? a.busiest.rate / a.busiest.typical : null);

export function normsFrom(analyses: PlayerAnalysis[]): Norms {
  const band = (b: Band) => spreadOf(analyses.map((a) => a.bands[b]));
  const third = (t: Third) => spreadOf(analyses.map((a) => a.thirds[t]));
  const busy = analyses.map(busyRatio).filter((r): r is number => r !== null);
  const busySpread = spreadOf(busy);
  return {
    band: { far: band("far"), centre: band("centre"), near: band("near") },
    third: { left: third("left"), middle: third("middle"), right: third("right") },
    // ratios spread wider than shares: never tighter than a fifth of the middle one
    busy: { median: busySpread.median, spread: Math.max(busySpread.spread, 0.2 * busySpread.median) },
    players: analyses.length,
  };
}

const norms = new WeakMap<MatchData, Norms>();

/** The match's yardstick, from every outfield player whose movement shows. */
export function matchNorms(data: MatchData): Norms {
  const cached = norms.get(data);
  if (cached) return cached;
  const analyses = data.bundle.players
    .map((p) => focusInput(data, p.key))
    .filter((i): i is FocusInput => !!i && !i.keeper && movementShown(i.report))
    .map((i) => i.analysis);
  const out = normsFrom(analyses);
  norms.set(data, out);
  return out;
}

const clamp01 = (v: number) => Math.max(0, Math.min(1, v));

/** A share that sits two spreads above the match's middle reads as 0.75; one at the middle as 0.25. */
const standsOut = (share: number, s: Spread | undefined) => (s ? clamp01(0.25 + (0.25 * (share - s.median)) / s.spread) : 0.6);

export interface Scored {
  id: EdgeId;
  strength: number;
}

function strengthOf(id: EdgeId, input: FocusInput, n: Norms | null): number {
  const { analysis, pattern, findings } = input;
  const space = findings.find((f) => f.family === "space");
  switch (id) {
    case "show-for-ball":
    case "hold-the-outlet":
      // two times is a pattern, three is a habit
      return clamp01(0.45 + 0.15 * (pattern?.spells.length ?? 0));
    case "through-middle": {
      const band: Band = space?.id === "space-far" ? "far" : "near";
      return standsOut(analysis.bands[band], n?.band[band]);
    }
    case "wide-angle":
      return standsOut(analysis.bands.centre, n?.band.centre);
    case "other-end": {
      const third = (space?.id.slice("space-".length) ?? "middle") as Third;
      return standsOut(analysis.thirds[third] ?? 0, n?.third[third]);
    }
    case "busy-fifteen": {
      const ratio = busyRatio(analysis);
      if (ratio === null) return 0.3;
      return n && n.players >= 3 ? standsOut(ratio, n.busy) : clamp01((ratio - 1.15) / 0.85);
    }
    case "finish-strong": {
      const h = analysis.halves;
      if (!h || !(h.firstRate > 0)) return 0;
      return clamp01(0.3 + ((h.firstRate - h.secondRate) / h.firstRate - 0.15) * 3);
    }
    default:
      return 0;
  }
}

/** Every focus this match shows for you, with how much it stands out (0-1). */
export function scoreFocuses(input: FocusInput, n: Norms | null): Scored[] {
  const ids: EdgeId[] = input.whole ? [...DEFAULT_ORDER, "finish-strong"] : DEFAULT_ORDER;
  return ids.filter((id) => edgeFor(id, input)).map((id) => ({ id, strength: strengthOf(id, input, n) }));
}

// ---------------------------------------------------------------------------
// Choosing: what you told us, then your team.

const GOAL_BOOST: Record<Goal, Partial<Record<EdgeId, number>>> = {
  ball: { "show-for-ball": 0.3, "hold-the-outlet": 0.2, "through-middle": 0.25, "wide-angle": 0.25 },
  engine: { "finish-strong": 0.4, "busy-fifteen": 0.2 },
  sharp: { "busy-fifteen": 0.35, "finish-strong": 0.1 },
  defend: { "hold-the-outlet": 0.3, "other-end": 0.25 },
};

/** Going end to end is worth more to a defender (join an attack) and a forward (track back). */
const POSITION_BOOST: Record<PositionKind, Partial<Record<EdgeId, number>>> = {
  keeper: {},
  back: { "other-end": 0.15, "hold-the-outlet": 0.1 },
  middle: {},
  front: { "other-end": 0.15, "show-for-ball": 0.05 },
  everywhere: {},
};

/** Below this, a pattern isn't worth changing anything for. */
export const MIN_STRENGTH = 0.35;
/** When this many teammates already have the same focus more strongly, you get your next-best one. */
const SAME_AS_TEAMMATES = 2;
const TEAM_PENALTY = 0.3;

export interface FocusChoice {
  id: EdgeId;
  strength: number;
  /** every focus the match showed, after what you told us and your team, best first */
  ranked: Scored[];
}

/** A teammate who has a focus as their own first choice, and how strongly. */
export interface Holder {
  key: string;
  strength: number;
}

/** teammates: for each focus, the teammates (same team, not you) who have it as their own first choice */
export function chooseFocus(input: FocusInput, n: Norms | null, profile: Profile = NO_PROFILE, teammates: Map<EdgeId, Holder[]> = new Map()): FocusChoice {
  if (profile.position === "keeper" || (input.keeper && profile.position === null)) return { id: "keeper", strength: 1, ranked: [] };
  if (!movementShown(input.report)) return { id: "help-cameras", strength: 1, ranked: [] };
  const own = scoreFocuses(input, n);
  const ranked = own
    .map(({ id, strength }) => {
      const goal = profile.goal ? (GOAL_BOOST[profile.goal][id] ?? 0) : 0;
      const place = profile.position ? (POSITION_BOOST[profile.position][id] ?? 0) : 0;
      // what you asked for is yours, however many teammates share it; ties go to the earlier key, so two keep it
      const ahead = (teammates.get(id) ?? []).filter((h) => h.strength > strength || (h.strength === strength && h.key < input.key)).length;
      const team = !goal && ahead >= SAME_AS_TEAMMATES ? TEAM_PENALTY : 0;
      return { id, strength: strength + goal + place - team };
    })
    .sort((a, b) => b.strength - a.strength);
  const best = ranked[0];
  if (!best || best.strength < MIN_STRENGTH) return { id: "baseline", strength: best?.strength ?? 0, ranked };
  return { id: best.id, strength: best.strength, ranked };
}

const tops = new WeakMap<MatchData, Map<string, { team: string; choice: FocusChoice }>>();

/** Every player's own first choice with nothing personal known: what your teammates are being sent to do. */
export function teamChoices(data: MatchData): Map<string, { team: string; choice: FocusChoice }> {
  const cached = tops.get(data);
  if (cached) return cached;
  const n = matchNorms(data);
  const out = new Map<string, { team: string; choice: FocusChoice }>();
  for (const p of data.bundle.players) {
    const input = focusInput(data, p.key);
    if (!input || !movementShown(input.report) || input.keeper) continue;
    const own = scoreFocuses(input, n).sort((a, b) => b.strength - a.strength)[0];
    if (own && own.strength >= MIN_STRENGTH) out.set(p.key, { team: p.team, choice: { id: own.id, strength: own.strength, ranked: [] } });
  }
  tops.set(data, out);
  return out;
}

/** How strongly your teammates hold each focus as their own first choice. */
export function teammatesOf(data: MatchData, key: string): Map<EdgeId, Holder[]> {
  const me = data.bundle.players.find((p) => p.key === key);
  const out = new Map<EdgeId, Holder[]>();
  if (!me) return out;
  for (const [other, { team, choice }] of teamChoices(data)) {
    if (other === key || team !== me.team) continue;
    out.set(choice.id, [...(out.get(choice.id) ?? []), { key: other, strength: choice.strength }]);
  }
  return out;
}
