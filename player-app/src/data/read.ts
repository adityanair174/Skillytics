import { noteWrite } from "./sync";
import { useCallback, useSyncExternalStore } from "react";
import { type Pt, showMeClips } from "../lib/showme";
import type { NextEdge } from "./edge";
import { positionAt } from "./load";
import type { PlayerView } from "./match";
import { addDays } from "./plan";
import type { TagMoment, TagSlot, Answer } from "./tags";
import type { Field, MatchData } from "./types";

// Read the game: three quick questions a day from your own match. Find yourself in a real
// frame (each tap helps the next run of the match follow you), spot the biggest gap near the
// ball in a frozen moment, and rehearse your focus ("ball's on the near side: where would you
// go?") before seeing what you really did. Positions are estimates, so a question asks about
// the picture, never about whether you played well, and an answer is "spot on", "close" or
// "it was here", never wrong. The set is the same all day and new each day; the week shows the
// days you came back, with no streak to lose.

export type Grade = "spot" | "close" | "miss";
/** what you did with a question: graded, tapped yourself in, said you weren't in the frame */
export type Result = Grade | "tagged" | "not-here";

export interface Person extends Pt {
  key: string;
  /** null for someone the tracker hasn't put on a team yet: they still take up space */
  team: "team_a" | "team_b" | null;
}

export interface Gap {
  centre: Pt;
  /** metres to the nearest player */
  radius: number;
}

export type ReadQuestion =
  | { kind: "find"; id: string; moment: TagMoment }
  | { kind: "space"; id: string; t: number; gap: Gap; ball: Pt | null; around: Pt }
  | { kind: "run"; id: string; t: number; from: Pt; to: Pt; ball: Pt | null; did: Pt[]; prompt: string }
  | { kind: "when"; id: string; start: number; end: number }
  | { kind: "fade"; id: string; kept: number };

export const PER_DAY = 3;
/** A gap is looked for this close to the ball (or you) (m). */
export const AROUND_M = 12;
/**
 * A gap counts between these sizes (m). Smaller isn't a gap; bigger on a small-sided pitch means the
 * cameras are missing players around the ball, and a gap made of missing players would be a lie.
 */
export const GAP_MIN_M = 3;
export const GAP_MAX_M = 9;

// ---------------------------------------------------------------------------
// The picture at one second

/**
 * Everyone on the pitch the cameras have at second t. Officials are left out; players the
 * tracker hasn't put on a team (fragments, keepers) stay in, because they take up space too.
 */
export function snapshot(data: MatchData, t: number): Person[] {
  const { length_m, width_m } = data.bundle.match.field;
  const out: Person[] = [];
  for (const track of data.tracks) {
    if (track.role === "official") continue;
    const p = positionAt(track, t, data.hz);
    if (!p || p[0] < -1 || p[1] < -1 || p[0] > length_m + 1 || p[1] > width_m + 1) continue;
    out.push({ key: track.key, team: track.team === "team_a" || track.team === "team_b" ? track.team : null, x: p[0], y: p[1] });
  }
  return out;
}

/** The ball at second t, only where it was measured (not filled in). */
export function ballAt(data: MatchData, t: number): Pt | null {
  const i = Math.round(t * data.hz);
  if (i < 0 || i >= data.n || data.ball.measured[i] !== 1) return null;
  const x = data.ball.x[i];
  const y = data.ball.y[i];
  return Number.isFinite(x) && Number.isFinite(y) ? { x, y } : null;
}

const dist = (a: Pt, b: Pt) => Math.hypot(a.x - b.x, a.y - b.y);

/** Metres from p to the nearest of the players. */
export function gapAt(players: Pt[], p: Pt): number {
  let best = Number.POSITIVE_INFINITY;
  for (const q of players) best = Math.min(best, dist(p, q));
  return best;
}

/**
 * The biggest gap within `radius` of `around`: the point furthest from every player, at least
 * `margin` metres inside the lines (a gap on the touchline isn't one you can play into).
 */
export function biggestGap(players: Pt[], field: Field, around: Pt, radius = AROUND_M, margin = 2, step = 1): Gap | null {
  if (!players.length) return null;
  let best: Gap | null = null;
  const x0 = Math.max(margin, around.x - radius);
  const x1 = Math.min(field.length_m - margin, around.x + radius);
  const y0 = Math.max(margin, around.y - radius);
  const y1 = Math.min(field.width_m - margin, around.y + radius);
  for (let x = x0; x <= x1; x += step) {
    for (let y = y0; y <= y1; y += step) {
      if ((x - around.x) ** 2 + (y - around.y) ** 2 > radius * radius) continue;
      const r = gapAt(players, { x, y });
      if (!best || r > best.radius) best = { centre: { x, y }, radius: r };
    }
  }
  return best;
}

/** A tap at least 80% as open as the biggest gap found it; over 55% is close. */
export function gradeSpace(players: Pt[], gap: Gap, tap: Pt): Grade {
  const share = gapAt(players, tap) / gap.radius;
  return share >= 0.8 ? "spot" : share >= 0.55 ? "close" : "miss";
}

/** Within 4 m of the run, or heading the same way (within 35 degrees, at least 2 m out), is the idea. */
export function gradeRun(from: Pt, to: Pt, tap: Pt): Grade {
  if (dist(tap, to) <= 4) return "spot";
  const a = Math.atan2(to.y - from.y, to.x - from.x);
  const b = Math.atan2(tap.y - from.y, tap.x - from.x);
  const turn = Math.abs(((b - a + 3 * Math.PI) % (2 * Math.PI)) - Math.PI);
  return dist(tap, from) >= 2 && turn <= (35 * Math.PI) / 180 ? "close" : dist(tap, to) <= 7 ? "close" : "miss";
}

/** Busiest spell: within 1.5 minutes of a whole match's (8 s of a clip's) is spot on, four times that is close. */
export function gradeWhen(start: number, end: number, tap: number, duration: number): Grade {
  const mid = (start + end) / 2;
  const tol = duration >= 150 ? 90 : 8;
  const off = Math.abs(tap - mid);
  return off <= tol ? "spot" : off <= 4 * tol ? "close" : "miss";
}

// ---------------------------------------------------------------------------
// What a match can ask

/** Frozen moments to read: you in view, at least six others on the pitch, a believable gap near the ball (or you). */
export function spaceQuestions(data: MatchData, view: PlayerView): Extract<ReadQuestion, { kind: "space" }>[] {
  const field = data.bundle.match.field;
  const duration = data.bundle.match.duration_s;
  const step = Math.max(4, duration / 220);
  const out: Extract<ReadQuestion, { kind: "space" }>[] = [];
  for (let t = 3; t < duration - 3; t += step) {
    const me = positionAt(view.track, t, data.hz);
    if (!me) continue;
    const others = snapshot(data, t).filter((p) => p.key !== view.report.key);
    if (others.length < 6) continue;
    const ball = ballAt(data, t);
    const around = ball ?? { x: me[0], y: me[1] };
    const gap = biggestGap(others, field, around);
    if (!gap || gap.radius < GAP_MIN_M || gap.radius > GAP_MAX_M) continue;
    out.push({ kind: "space", id: `space-${Math.round(t)}`, t, gap, ball, around });
  }
  return out;
}

const RUN_PROMPT: Partial<Record<NextEdge["id"], (edge: NextEdge) => string>> = {
  "show-for-ball": (e) => `Ball's on the ${e.side ?? "near"} side. Where would you go?`,
  "hold-the-outlet": () => "The ball's gone wide. Where would you be?",
  "through-middle": () => "You've just played it from the side. Where would you run?",
  "wide-angle": () => "You've just passed in the middle. Where would you drift?",
  "other-end": () => "Your team has just won it. Where would you go?",
};

/** Your focus, rehearsed on its own moments: where would you go from here? */
export function runQuestions(data: MatchData, view: PlayerView): Extract<ReadQuestion, { kind: "run" }>[] {
  const prompt = RUN_PROMPT[view.edge.id];
  if (!prompt) return [];
  return showMeClips(data, view)
    .filter((c) => c.to)
    .map((c) => ({ kind: "run" as const, id: `run-${Math.round(c.start)}`, t: c.start, from: c.from, to: c.to!, ball: ballAt(data, c.start), did: c.path, prompt: prompt(view.edge) }));
}

/** The questions only your focus asks: when your busy spell was, whether you were quicker early or late. */
export function focusQuestions(data: MatchData, view: PlayerView): ReadQuestion[] {
  const { edge, analysis } = view;
  if (edge.id === "busy-fifteen" && analysis.busiest) return [{ kind: "when", id: "when", start: analysis.busiest.start, end: analysis.busiest.end }];
  const h = analysis.halves;
  if (edge.id === "finish-strong" && h && h.firstRate > 0) return [{ kind: "fade", id: "fade", kept: h.secondRate / h.firstRate }];
  return runQuestions(data, view);
}

/** Moments to find yourself in, one per stretch of the match you haven't tapped yet. */
export function findQuestions(slots: TagSlot[], answers: Record<string, Answer>): Extract<ReadQuestion, { kind: "find" }>[] {
  const out: Extract<ReadQuestion, { kind: "find" }>[] = [];
  for (const slot of slots) {
    if (slot.moments.some((m) => typeof answers[m.id] === "number")) continue;
    const next = slot.moments.find((m) => answers[m.id] === undefined);
    if (next) out.push({ kind: "find", id: `find-${next.id}`, moment: next });
  }
  return out;
}

export interface Pools {
  find: Extract<ReadQuestion, { kind: "find" }>[];
  space: Extract<ReadQuestion, { kind: "space" }>[];
  focus: ReadQuestion[];
}

// ---------------------------------------------------------------------------
// Today's three

/** FNV-1a, for a seed that is the same all day and different tomorrow. */
function hash(text: string): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < text.length; i++) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return h >>> 0;
}

function random(seed: number): () => number {
  let a = seed;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Pick from a pool, preferring what you haven't been asked before; anything once everything's been asked. */
function pickFrom<T extends { id: string }>(pool: T[], used: Set<string>, taken: Set<string>, rnd: () => number): T | null {
  const fresh = pool.filter((q) => !used.has(q.id) && !taken.has(q.id));
  const from = fresh.length ? fresh : pool.filter((q) => !taken.has(q.id));
  return from.length ? from[Math.floor(rnd() * from.length)] : null;
}

/**
 * Today's questions: find yourself (while there are stretches to tap), a gap to spot, and your
 * focus. A player we couldn't follow gets mostly frames to find themselves in: that's their focus.
 */
export function dailySet(pools: Pools, edge: NextEdge, seed: string, used: Set<string>): ReadQuestion[] {
  const rnd = random(hash(seed));
  const out: ReadQuestion[] = [];
  const taken = new Set<string>();
  const add = (q: ReadQuestion | null) => {
    if (q && out.length < PER_DAY && !taken.has(q.id)) {
      out.push(q);
      taken.add(q.id);
    }
  };
  if (edge.id === "help-cameras") for (const q of pools.find.slice(0, PER_DAY)) add(q);
  else add(pools.find[0] ?? null);
  add(pickFrom(pools.space, used, taken, rnd));
  add(pickFrom(pools.focus, used, taken, rnd));
  while (out.length < PER_DAY) {
    const more = pickFrom(pools.space, used, taken, rnd) ?? pickFrom(pools.focus, used, taken, rnd);
    if (!more) break;
    add(more);
  }
  return out;
}

/** The questions behind saved ids, for coming back to today's set later the same day. */
export function byIds(pools: Pools, ids: string[]): ReadQuestion[] {
  const all: ReadQuestion[] = [...pools.find, ...pools.space, ...pools.focus];
  return ids.map((id) => all.find((q) => q.id === id)).filter((q): q is ReadQuestion => !!q);
}

// ---------------------------------------------------------------------------
// The days you came back (this device)

export interface ReadDay {
  ids: string[];
  results: Record<string, Result>;
  done: boolean;
}

export type ReadRecord = Record<string, ReadDay>;

const KEY = "skillytics.read.v1";
const EMPTY: ReadRecord = {};
const listeners = new Set<() => void>();
let cache: Record<string, ReadRecord> | null = null;

function read(): Record<string, ReadRecord> {
  if (cache) return cache;
  try {
    cache = JSON.parse(window.localStorage.getItem(KEY) ?? "{}") as Record<string, ReadRecord>;
  } catch {
    cache = {};
  }
  return cache;
}

function write(next: Record<string, ReadRecord>) {
  cache = next;
  try {
    window.localStorage.setItem(KEY, JSON.stringify(next));
    noteWrite(KEY);
  } catch {
    // storage unavailable: today's answers last for this visit
  }
  listeners.forEach((listener) => listener());
}

function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

/** Every question id asked on a day before `day`. */
export function usedBefore(record: ReadRecord, day: string): Set<string> {
  return new Set(
    Object.entries(record)
      .filter(([d]) => d < day)
      .flatMap(([, v]) => v.ids),
  );
}

/** Monday to Sunday of the week `day` is in, each with whether you read the game that day. */
export function weekOf(record: ReadRecord, day: string): { day: string; done: boolean; today: boolean }[] {
  const dow = (new Date(`${day}T12:00:00`).getDay() + 6) % 7;
  const monday = addDays(day, -dow);
  return Array.from({ length: 7 }, (_, i) => {
    const d = addDays(monday, i);
    return { day: d, done: !!record[d]?.done, today: d === day };
  });
}

export function useReadGame(matchId: string, player: string | null | undefined) {
  const key = `${matchId}:${player ?? "none"}`;
  const record = useSyncExternalStore(
    subscribe,
    () => read()[key] ?? EMPTY,
    () => EMPTY,
  );
  const start = useCallback(
    (day: string, ids: string[]) => {
      const all = read();
      const mine = all[key] ?? {};
      if (mine[day]) return;
      write({ ...all, [key]: { ...mine, [day]: { ids, results: {}, done: false } } });
    },
    [key],
  );
  const answer = useCallback(
    (day: string, id: string, result: Result) => {
      const all = read();
      const mine = all[key] ?? {};
      const today = mine[day];
      if (!today) return;
      const results = { ...today.results, [id]: result };
      const done = today.ids.every((q) => results[q] !== undefined);
      write({ ...all, [key]: { ...mine, [day]: { ...today, results, done } } });
    },
    [key],
  );
  return { record, start, answer };
}

/** Days you finished Read the game on, for one match: a count for your season, read without subscribing. */
export function readDaysFor(matchId: string, player: string | null | undefined): number {
  return Object.values(read()[`${matchId}:${player ?? "none"}`] ?? {}).filter((d) => d.done).length;
}

export function clearRead() {
  write({});
}
