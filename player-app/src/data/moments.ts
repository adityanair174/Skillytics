// The moments of a match worth going back to, and what was happening at any second.
// Every moment passes the same gates as the story: no ball moments without the ball
// finding, no speed without a speed estimate. Ball moments use ball *position* only.

import type { Side } from "./game";
import { positionAt } from "./load";
import type { PlayerView } from "./match";
import { formatClock, formatSpeed, movementShown } from "./trust";
import type { MatchData } from "./types";

/** run = one of your quickest runs; near-ball = the ball came close to you (position only, never a touch) */
export type MomentKind = "turn" | "busiest" | "fastest" | "ball" | "run" | "near-ball";

export interface KeyMoment {
  /** stable across visits, for saving */
  id: string;
  kind: MomentKind;
  start: number;
  end: number;
  /** the representative second, for markers */
  at: number;
  title: string;
  detail: string;
  /** a real camera crop of the player near this moment, when there is one */
  photo: string | null;
  side?: Side;
  /** a ball moment that is evidence for the next edge */
  edge?: boolean;
}

/** Pace zones, the same boundaries the pipeline uses for walk / jog / run / sprint. */
export type Pace = "walk" | "jog" | "run" | "sprint";

export function paceOf(speed: number): Pace {
  return speed < 2 ? "walk" : speed < 4 ? "jog" : speed < 6 ? "run" : "sprint";
}

export const PACE_WORD: Record<Pace, string> = { walk: "Walking", jog: "Jogging", run: "Running", sprint: "Sprinting" };

function photoNear(view: PlayerView, start: number, end: number, at: number): string | null {
  const inside = view.report.moments.filter((m) => m.t >= start - 1.5 && m.t <= end + 1.5);
  if (!inside.length) return null;
  return inside.reduce((a, b) => (Math.abs(b.t - at) < Math.abs(a.t - at) ? b : a)).src;
}

export function keyMoments(data: MatchData, view: PlayerView): KeyMoment[] {
  const { analysis, findings, context, report } = view;
  const team = data.bundle.teams[report.team];
  const out: KeyMoment[] = [];
  const push = (m: Omit<KeyMoment, "photo">) => out.push({ ...m, photo: photoNear(view, m.start, m.end, m.at) });

  const turn = context.arc.turn;
  if (turn !== null) {
    const ours = context.arc.kind === "lost-grip";
    push({
      id: `turn-${Math.round(turn)}`,
      kind: "turn",
      start: Math.max(0, turn - 4),
      end: Math.min(data.bundle.match.duration_s, turn + 4),
      at: turn,
      title: "The game turned",
      detail: ours ? `Your team (${team.name.toLowerCase()}) held most of the ground until here.` : "Your team took the ground back from here.",
    });
  }

  if (analysis.busiest && findings.some((f) => f.family === "intensity")) {
    const { start, end, rate, typical } = analysis.busiest;
    push({
      id: `busiest-${Math.round(start)}`,
      kind: "busiest",
      start,
      end,
      at: start + (end - start) / 2,
      title: "Your busiest fifteen seconds",
      detail: rate >= typical * 1.4 ? "Much busier than your usual pace." : "Busier than your usual pace.",
    });
  }

  const speed = formatSpeed(report.metrics.sustained_top_speed);
  if (speed && context.fastest !== null) {
    push({
      id: `fastest-${Math.round(context.fastest)}`,
      kind: "fastest",
      start: Math.max(0, context.fastest - 3),
      end: context.fastest + 3,
      at: context.fastest,
      title: "Your fastest second",
      detail: `About ${speed.kmh.replace("~", "")}, your best full second.`,
    });
  }

  const pattern = context.pattern;
  if (pattern && findings.some((f) => f.family === "ball")) {
    const edgeSide = pattern.kind === "followed-both" ? null : pattern.side;
    for (const spell of [...pattern.spells, ...pattern.other]) {
      const followed = spell.response === "followed";
      push({
        id: `ball-${spell.side}-${Math.round(spell.start * 10)}`,
        kind: "ball",
        start: spell.start,
        end: spell.end,
        at: spell.start,
        side: spell.side,
        edge: spell.side === edgeSide && !followed,
        title: followed ? `Ball ${spell.side}, you went with it` : `Ball ${spell.side}, you stayed central`,
        detail: followed ? `You moved towards the ${spell.side} touchline with the ball.` : "This is what your next edge is about.",
      });
    }
  }

  return out.sort((a, b) => a.start - b.start);
}

/** Ball moments that say the same thing, gathered into one card: "three times". */
export interface MomentGroup {
  /** the first moment's id: stable across visits, unique on the page */
  id: string;
  kind: MomentKind;
  title: string;
  detail: string;
  edge: boolean;
  /** in time order */
  moments: KeyMoment[];
}

/** Repeats of a ball pattern become one group; every other moment stands alone. Your edge first, then time order. */
export function groupMoments(moments: KeyMoment[]): MomentGroup[] {
  const groups: MomentGroup[] = [];
  const byKey = new Map<string, MomentGroup>();
  for (const m of moments) {
    const key = m.kind === "ball" ? `ball:${m.title}` : m.id;
    const group = byKey.get(key);
    if (group) {
      group.moments.push(m);
      group.edge ||= !!m.edge;
      continue;
    }
    const next: MomentGroup = { id: m.id, kind: m.kind, title: m.title, detail: m.detail, edge: !!m.edge, moments: [m] };
    byKey.set(key, next);
    groups.push(next);
  }
  return groups.sort((a, b) => Number(b.edge) - Number(a.edge));
}

// ---------------------------------------------------------------------------
// More of you, for whole matches: the moments above are a 90-second clip's worth. A whole match
// also has your quickest runs and the times the ball came to you, which is what a player
// remembers and wants to see again. Both come from positions only: they choose which footage
// to show and never count anything.

/** The pipeline's boundary between a jog and a run (m/s). */
const RUN_MPS = 4;
/**
 * The ball this close to you, for at least NEAR_BALL_S, counts as "the ball came to you" (m, s).
 * Generous on purpose: player and ball positions each carry about a metre of error, and on Game 4
 * the ball is measured within 1.6 m of a player for only a few samples a minute.
 */
const NEAR_BALL_M = 2.5;
const NEAR_BALL_S = 0.3;
/** Extra moments keep this far from each other, and from the moments above (s). */
const APART_S = 20;
const APART_FROM_KEY_S = 12;

const apart = (t: number, taken: number[], gap: number) => taken.every((u) => Math.abs(u - t) >= gap);

/** The moments a run or a ball moment shouldn't sit on top of: ball spells say something else (where the ball was). */
const notBall = (moments: KeyMoment[]) => moments.filter((m) => m.kind !== "ball").map((m) => m.at);

/** Speed held over a second, so one jumpy sample can't pass for a run; NaN unless the whole second was seen. */
function sustained(speed: Float32Array, hz: number): Float32Array {
  const w = Math.max(1, Math.round(hz));
  const out = new Float32Array(speed.length).fill(Number.NaN);
  for (let i = 0; i + w <= speed.length; i++) {
    let sum = 0;
    let whole = true;
    for (let k = i; k < i + w && whole; k++) {
      whole = Number.isFinite(speed[k]);
      sum += speed[k];
    }
    if (whole) out[i + Math.floor(w / 2)] = sum / w;
  }
  return out;
}

/** Your quickest runs: peaks of your own speed held over a second, from stretches the cameras saw whole. Never a number. */
export function runMoments(data: MatchData, view: PlayerView, taken: number[], max = 2): KeyMoment[] {
  if (!movementShown(view.report)) return [];
  const speed = sustained(view.analysis.speed, data.hz);
  const hz = data.hz;
  const duration = data.bundle.match.duration_s;
  const whole = Math.round(2 * hz);
  const peaks: { i: number; v: number }[] = [];
  for (let i = whole; i < speed.length - whole; i++) {
    const v = speed[i];
    if (!(v >= RUN_MPS) || !(v >= speed[i - 1] && v >= speed[i + 1])) continue;
    let seenWhole = true;
    for (let k = i - whole; k <= i + whole && seenWhole; k++) seenWhole = Number.isFinite(view.analysis.speed[k]);
    if (seenWhole) peaks.push({ i, v });
  }
  peaks.sort((a, b) => b.v - a.v);
  const out: KeyMoment[] = [];
  const mine: number[] = [];
  for (const p of peaks) {
    const t = p.i / hz;
    if (!apart(t, taken, APART_FROM_KEY_S) || !apart(t, mine, APART_S)) continue;
    mine.push(t);
    const start = Math.max(0, t - 3);
    const end = Math.min(duration, t + 3);
    out.push({
      id: `run-${Math.round(t)}`,
      kind: "run",
      start,
      end,
      at: t,
      title: "One of your quickest runs",
      detail: paceOf(p.v) === "sprint" ? "Flat out." : "At a run, quicker than most of your match.",
      photo: photoNear(view, start, end, t),
    });
    if (out.length >= max) break;
  }
  return out;
}

/** The times the ball came close to you, longest first. Ball position as context: never a touch. */
export function nearBallMoments(data: MatchData, view: PlayerView, taken: number[], max = 3): KeyMoment[] {
  if (!movementShown(view.report)) return [];
  const { ball, hz, n } = data;
  const { track } = view;
  const duration = data.bundle.match.duration_s;
  const half = Math.max(1, Math.round(0.5 * hz));
  // a ball that sits still (a spare ball by the touchline) isn't the game's ball
  const moving = (i: number) => {
    const a = Math.max(0, i - half);
    const b = Math.min(n - 1, i + half);
    return Number.isFinite(ball.x[a]) && Number.isFinite(ball.x[b]) && Math.hypot(ball.x[b] - ball.x[a], ball.y[b] - ball.y[a]) > 0.5;
  };
  const episodes: { start: number; end: number; moving: boolean }[] = [];
  let open: { start: number; end: number; moving: boolean } | null = null;
  for (let i = 0; i < n; i++) {
    const near =
      ball.measured[i] === 1 &&
      Number.isFinite(track.x[i]) &&
      Number.isFinite(ball.x[i]) &&
      Math.hypot(track.x[i] - ball.x[i], track.y[i] - ball.y[i]) <= NEAR_BALL_M;
    if (near) {
      open ??= { start: i, end: i, moving: false };
      open.end = i;
      open.moving ||= moving(i);
    } else if (open && i - open.end > half) {
      episodes.push(open);
      open = null;
    }
  }
  if (open) episodes.push(open);

  const out: KeyMoment[] = [];
  const mine: number[] = [];
  const ranked = episodes.filter((e) => e.moving && (e.end - e.start + 1) / hz >= NEAR_BALL_S).sort((a, b) => b.end - b.start - (a.end - a.start));
  for (const e of ranked) {
    const at = (e.start + e.end) / 2 / hz;
    if (!apart(at, taken, APART_FROM_KEY_S) || !apart(at, mine, APART_S)) continue;
    mine.push(at);
    const start = Math.max(0, e.start / hz - 2.5);
    const end = Math.min(duration, Math.max(e.end / hz + 2.5, start + 4));
    out.push({
      id: `near-${Math.round(at * 10)}`,
      kind: "near-ball",
      start,
      end,
      at,
      title: "You and the ball",
      detail: "The ball came within a couple of metres of you.",
      photo: photoNear(view, start, end, at),
    });
    if (out.length >= max) break;
  }
  return out;
}

/** Every moment of yours: the key moments, then your quickest runs and the ball coming to you, in time order. */
export function allMoments(data: MatchData, view: PlayerView): KeyMoment[] {
  const key = keyMoments(data, view);
  const runs = runMoments(data, view, notBall(key));
  const near = nearBallMoments(data, view, [...notBall(key), ...runs.map((m) => m.at)]);
  return [...key, ...runs, ...near].sort((a, b) => a.start - b.start);
}

/** What was happening at second `t`, in a few words, for the replay caption. */
const PRIORITY: Record<MomentKind, number> = { fastest: 0, ball: 1, "near-ball": 2, run: 3, turn: 4, busiest: 5 };

export function captionAt(data: MatchData, view: PlayerView, moments: KeyMoment[], t: number): string {
  const hit = moments.filter((m) => t >= m.start && t <= m.end).sort((a, b) => PRIORITY[a.kind] - PRIORITY[b.kind])[0];
  if (hit) return hit.title;
  if (!positionAt(view.track, t, data.hz)) {
    const first = view.track.x.findIndex((x) => Number.isFinite(x)) / data.hz;
    return t < first ? "Before the cameras found you" : "The cameras lost you here";
  }
  const s = view.analysis.speed[Math.round(t * data.hz)];
  return Number.isFinite(s) ? PACE_WORD[paceOf(s)] : `At ${formatClock(t)}`;
}
