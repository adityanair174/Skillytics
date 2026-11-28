import { noteWrite } from "./sync";
import { useCallback, useSyncExternalStore } from "react";

// Who you are in your other matches. Recognising the same player across two matches is
// the weakest part of the technology, so the app never guesses: you find yourself in each
// match, the same way you did in the first. Per player, local to this device.

export interface Link {
  /** who you are in that match; empty when you said you weren't in it */
  playerKey: string;
  linkedAt: string;
  /** "I wasn't in this one": the match is answered, so the app stops asking */
  absent?: boolean;
}

const KEY = "skillytics.links.v1";
const EMPTY: Record<string, Link> = {};
const listeners = new Set<() => void>();
let cache: Record<string, Record<string, Link>> | null = null;

function read(): Record<string, Record<string, Link>> {
  if (cache) return cache;
  try {
    cache = JSON.parse(window.localStorage.getItem(KEY) ?? "{}") as Record<string, Record<string, Link>>;
  } catch {
    cache = {};
  }
  return cache;
}

function write(next: Record<string, Record<string, Link>>) {
  cache = next;
  try {
    window.localStorage.setItem(KEY, JSON.stringify(next));
    noteWrite(KEY);
  } catch {
    // storage unavailable: linked for this visit only
  }
  listeners.forEach((listener) => listener());
}

function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

/** `owner` is you in your main match (`game4:p8`); the links are you in the others. */
export function useLinks(owner: string | null) {
  const links = useSyncExternalStore(
    subscribe,
    () => (owner ? (read()[owner] ?? EMPTY) : EMPTY),
    () => EMPTY,
  );
  const link = useCallback(
    (matchId: string, playerKey: string) => {
      if (!owner) return;
      const all = read();
      write({ ...all, [owner]: { ...(all[owner] ?? {}), [matchId]: { playerKey, linkedAt: new Date().toISOString() } } });
    },
    [owner],
  );
  const markAbsent = useCallback(
    (matchId: string) => {
      if (!owner) return;
      const all = read();
      write({ ...all, [owner]: { ...(all[owner] ?? {}), [matchId]: { playerKey: "", linkedAt: new Date().toISOString(), absent: true } } });
    },
    [owner],
  );
  const unlink = useCallback(
    (matchId: string) => {
      if (!owner) return;
      const all = read();
      const mine = { ...(all[owner] ?? {}) };
      delete mine[matchId];
      write({ ...all, [owner]: mine });
    },
    [owner],
  );
  return { links, link, unlink, markAbsent };
}

export function clearLinks() {
  try {
    window.localStorage.removeItem(KEY);
  } catch {
    // nothing to clear
  }
  cache = {};
  listeners.forEach((listener) => listener());
}
