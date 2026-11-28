import { noteWrite } from "./sync";
import { useCallback, useSyncExternalStore } from "react";

// Where you are in the loop, so Today can show one thing: the single unresolved football
// question for you right now. A match arrives, you watch its story, then your highlights,
// you understand your focus, you train, you play, you find yourself in the new match, we
// look for your mission, your journey updates. Each stage is decided from what you've actually done; the screens
// never pick for themselves.

export type Stage = "story" | "highlights" | "edge" | "train" | "match-day" | "find" | "proof" | "journey";

export interface LifecycleInput {
  storyWatched: boolean;
  /** there are highlights of you to watch (the cameras followed you well enough) */
  highlights?: boolean;
  /** you've watched your highlights through */
  highlightsWatched?: boolean;
  /** you've seen "Show me what you mean" through, or said you've got it */
  edgeUnderstood: boolean;
  sessionsLeft: number;
  /** your planned match is today */
  matchToday: boolean;
  /** a newer match that's in but you haven't found yourself in (or said you weren't in) */
  nextMatch: string | null;
  /** the latest match after your block began that you've found yourself in */
  latestTest: string | null;
  /** you've seen what we found in it */
  proofSeen: boolean;
}

export function stageFor(s: LifecycleInput): Stage {
  // a new match after training trumps everything: find yourself in it, then we look for your mission
  if (s.nextMatch) return "find";
  if (s.latestTest) return s.proofSeen ? "journey" : "proof";
  if (!s.storyWatched) return "story";
  if (s.highlights && !s.highlightsWatched) return "highlights";
  if (!s.edgeUnderstood) return "edge";
  if (s.matchToday || s.sessionsLeft === 0) return "match-day";
  return "train";
}

interface Marks {
  edgeUnderstood?: string;
  proofSeen?: Record<string, string>;
}

const KEY = "skillytics.lifecycle.v1";
const EMPTY: Marks = {};
const listeners = new Set<() => void>();
let cache: Record<string, Marks> | null = null;

function read(): Record<string, Marks> {
  if (cache) return cache;
  try {
    cache = JSON.parse(window.localStorage.getItem(KEY) ?? "{}") as Record<string, Marks>;
  } catch {
    cache = {};
  }
  return cache;
}

function update(owner: string, change: (m: Marks) => Marks) {
  const all = read();
  cache = { ...all, [owner]: change(all[owner] ?? {}) };
  try {
    window.localStorage.setItem(KEY, JSON.stringify(cache));
    noteWrite(KEY);
  } catch {
    // storage unavailable: remembered for this visit only
  }
  listeners.forEach((listener) => listener());
}

function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

/** `owner` is you in your main match (`game4:p8`), like every other per-player store. */
export function useLifecycleMarks(owner: string | null) {
  const marks = useSyncExternalStore(
    subscribe,
    () => (owner ? (read()[owner] ?? EMPTY) : EMPTY),
    () => EMPTY,
  );
  const markEdgeUnderstood = useCallback(() => {
    if (owner && !read()[owner]?.edgeUnderstood) update(owner, (m) => ({ ...m, edgeUnderstood: new Date().toISOString() }));
  }, [owner]);
  const markProofSeen = useCallback(
    (matchId: string) => {
      if (owner && !read()[owner]?.proofSeen?.[matchId]) update(owner, (m) => ({ ...m, proofSeen: { ...(m.proofSeen ?? {}), [matchId]: new Date().toISOString() } }));
    },
    [owner],
  );
  return { marks, markEdgeUnderstood, markProofSeen };
}

export function clearLifecycle() {
  try {
    window.localStorage.removeItem(KEY);
  } catch {
    // nothing to clear
  }
  cache = {};
  listeners.forEach((listener) => listener());
}
