import { noteWrite } from "./sync";
import { useCallback, useEffect, useSyncExternalStore } from "react";

// The week between games, as the player plans it: when the next match is, which day each
// session happens, and their own cue for match day. Local to this device.

export interface Plan {
  /** YYYY-MM-DD in local time, or null when the player isn't sure yet */
  matchDay: string | null;
  /** session id -> planned day (YYYY-MM-DD) */
  days: Record<string, string>;
  /** the mission in the player's own words, a few words long */
  cue: string;
  /** when this block's plan was first written (YYYY-MM-DD) */
  since?: string;
}

// ---------------------------------------------------------------- local dates

const pad = (n: number) => String(n).padStart(2, "0");

export function isoDay(d: Date): string {
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`;
}

export function todayISO(): string {
  return isoDay(new Date());
}

function parse(day: string): Date {
  const [y, m, d] = day.split("-").map(Number);
  return new Date(y, m - 1, d, 12);
}

export function addDays(day: string, n: number): string {
  const d = parse(day);
  d.setDate(d.getDate() + n);
  return isoDay(d);
}

/** "Oct 2026" */
export function monthLabel(day: string): string {
  return new Intl.DateTimeFormat(undefined, { month: "short", year: "numeric" }).format(parse(day));
}

export function daysBetween(from: string, to: string): number {
  return Math.round((parse(to).getTime() - parse(from).getTime()) / 86_400_000);
}

export function weekday(day: string): string {
  return new Intl.DateTimeFormat(undefined, { weekday: "short" }).format(parse(day));
}

export function dayNumber(day: string): number {
  return parse(day).getDate();
}

/** "Today", "Tomorrow", or the short weekday. */
export function dayLabel(day: string, today = todayISO()): string {
  const diff = daysBetween(today, day);
  if (diff === 0) return "Today";
  if (diff === 1) return "Tomorrow";
  if (diff === -1) return "Yesterday";
  return diff > 1 && diff < 7 ? weekday(day) : `${weekday(day)} ${dayNumber(day)}`;
}

/**
 * Spreads sessions over the days before the match: inside the last week before it, evenly,
 * which leaves a rest day before the game whenever there's room. Without a match day,
 * tomorrow and then every other day.
 */
export function planDays(today: string, matchDay: string | null, count: number): string[] {
  if (!matchDay || daysBetween(today, matchDay) <= 0) return Array.from({ length: count }, (_, i) => addDays(today, 1 + 2 * i));
  const until = daysBetween(today, matchDay);
  const start = Math.max(0, until - 7);
  const slots = until - start;
  return Array.from({ length: count }, (_, i) => {
    const at = Math.round(((i + 1) * (slots + 1)) / (count + 1)) - 1;
    return addDays(today, start + Math.max(0, Math.min(slots - 1, at)));
  });
}

// ---------------------------------------------------------------- store

const KEY = "skillytics.plan.v1";
const listeners = new Set<() => void>();
let cache: Record<string, Plan> | null = null;

function read(): Record<string, Plan> {
  if (cache) return cache;
  try {
    cache = JSON.parse(window.localStorage.getItem(KEY) ?? "{}") as Record<string, Plan>;
  } catch {
    cache = {};
  }
  return cache;
}

function write(all: Record<string, Plan>) {
  cache = all;
  try {
    window.localStorage.setItem(KEY, JSON.stringify(all));
    noteWrite(KEY);
  } catch {
    // storage unavailable: the plan lasts for this visit only
  }
  listeners.forEach((listener) => listener());
}

function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

const defaults = new Map<string, Plan>();

function fallback(blockId: string, sessionIds: string[]): Plan {
  const key = `${blockId}|${sessionIds.join(",")}|${todayISO()}`;
  let plan = defaults.get(key);
  if (!plan) {
    const days = planDays(todayISO(), null, sessionIds.length);
    plan = { matchDay: null, days: Object.fromEntries(sessionIds.map((id, i) => [id, days[i]])), cue: "", since: todayISO() };
    defaults.set(key, plan);
  }
  return plan;
}

/**
 * The plan for one development block. The first visit writes the suggested days down, so
 * "Tuesday" stays Tuesday instead of sliding forward every day.
 */
export function usePlan(blockId: string, sessionIds: string[], isDone: (sessionId: string) => boolean) {
  const stored = useSyncExternalStore(
    subscribe,
    () => read()[blockId] ?? null,
    () => null,
  );
  const plan = stored ?? fallback(blockId, sessionIds);
  const idKey = sessionIds.join(",");

  useEffect(() => {
    if (!read()[blockId]) write({ ...read(), [blockId]: fallback(blockId, idKey ? idKey.split(",") : []) });
  }, [blockId, idKey]);

  const update = useCallback(
    (change: (current: Plan) => Plan) => {
      const current = read()[blockId] ?? fallback(blockId, idKey ? idKey.split(",") : []);
      write({ ...read(), [blockId]: change(current) });
    },
    [blockId, idKey],
  );

  /** Setting the match re-spreads every session not done yet. */
  const setMatchDay = useCallback(
    (matchDay: string | null) =>
      update((current) => {
        const open = (idKey ? idKey.split(",") : []).filter((id) => !isDone(id));
        const days = planDays(todayISO(), matchDay, open.length);
        return { ...current, matchDay, days: { ...current.days, ...Object.fromEntries(open.map((id, i) => [id, days[i]])) } };
      }),
    [update, idKey, isDone],
  );

  const setDay = useCallback((sessionId: string, day: string) => update((current) => ({ ...current, days: { ...current.days, [sessionId]: day } })), [update]);
  const setCue = useCallback((cue: string) => update((current) => ({ ...current, cue: cue.trim().slice(0, 48) })), [update]);

  return { plan, setMatchDay, setDay, setCue };
}

/** The match day still to come, or null once it has passed. */
export function upcomingMatch(plan: Plan, today = todayISO()): string | null {
  return plan.matchDay && daysBetween(today, plan.matchDay) >= 0 ? plan.matchDay : null;
}

export function clearPlans() {
  try {
    window.localStorage.removeItem(KEY);
  } catch {
    // nothing to clear
  }
  cache = {};
  listeners.forEach((listener) => listener());
}
