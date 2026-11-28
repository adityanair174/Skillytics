import { noteWrite } from "./sync";
import { useCallback, useSyncExternalStore } from "react";

// The practice log: the work between games, in the player's own record. Finished sessions
// land here on their own; team training or a kickabout can be added in a few taps.
// How it felt is the player's word, never a score. Local to this device.

export type Feel = "natural" | "getting-there" | "hard";

export const FEELS: { id: Feel; label: string }[] = [
  { id: "natural", label: "Felt natural" },
  { id: "getting-there", label: "Getting there" },
  { id: "hard", label: "Hard work" },
];

export const OTHER_KINDS = ["Team training", "Kickabout", "Solo practice", "Something else"] as const;

export interface LogEntry {
  id: string;
  /** whose work this is: the claimed player's key */
  player: string;
  /** YYYY-MM-DD, local */
  day: string;
  at: string;
  kind: "session" | "other";
  blockId?: string;
  sessionId?: string;
  title: string;
  minutes: number;
  feel?: Feel;
  note?: string;
}

const KEY = "skillytics.log.v1";
const EMPTY: LogEntry[] = [];
const listeners = new Set<() => void>();
let cache: LogEntry[] | null = null;

function read(): LogEntry[] {
  if (cache) return cache;
  try {
    const parsed = JSON.parse(window.localStorage.getItem(KEY) ?? "[]");
    cache = Array.isArray(parsed) ? (parsed as LogEntry[]) : [];
  } catch {
    cache = [];
  }
  return cache;
}

function write(entries: LogEntry[]) {
  cache = entries;
  try {
    window.localStorage.setItem(KEY, JSON.stringify(entries));
    noteWrite(KEY);
  } catch {
    // storage unavailable: the log lasts for this visit only
  }
  listeners.forEach((listener) => listener());
}

function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

function newId(): string {
  return `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 7)}`;
}

/** Newest first. */
export function sortLog(entries: LogEntry[]): LogEntry[] {
  return [...entries].sort((a, b) => (a.day === b.day ? b.at.localeCompare(a.at) : b.day.localeCompare(a.day)));
}

export function useLog() {
  const entries = useSyncExternalStore(subscribe, read, () => EMPTY);
  const add = useCallback((entry: Omit<LogEntry, "id" | "at">): string => {
    const id = newId();
    write([...read(), { ...entry, id, at: new Date().toISOString() }]);
    return id;
  }, []);
  const update = useCallback((id: string, change: Partial<Pick<LogEntry, "feel" | "note">>) => {
    write(read().map((e) => (e.id === id ? { ...e, ...change } : e)));
  }, []);
  const remove = useCallback((id: string) => write(read().filter((e) => e.id !== id)), []);
  const removeSession = useCallback((blockId: string, sessionId: string) => {
    write(read().filter((e) => !(e.blockId === blockId && e.sessionId === sessionId)));
  }, []);
  return { entries, add, update, remove, removeSession };
}

/** One player's entries: a second player claimed on the same device never sees the first's log. */
export function entriesFor(entries: LogEntry[], player: string | null | undefined): LogEntry[] {
  return player ? entries.filter((e) => e.player === player) : [];
}

/** The work since a match, for Journey and the log header. */
export function workSummary(entries: LogEntry[], blockId: string, player: string | null | undefined): { sessions: number; other: number; minutes: number } {
  const mine = entriesFor(entries, player);
  const sessions = mine.filter((e) => e.kind === "session" && e.blockId === blockId && e.sessionId !== "primer");
  const other = mine.filter((e) => e.kind === "other");
  return {
    sessions: new Set(sessions.map((e) => e.sessionId)).size,
    other: other.length,
    minutes: [...sessions, ...other].reduce((sum, e) => sum + e.minutes, 0),
  };
}

export function clearLog() {
  try {
    window.localStorage.removeItem(KEY);
  } catch {
    // nothing to clear
  }
  cache = [];
  listeners.forEach((listener) => listener());
}
