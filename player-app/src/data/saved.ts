import { useCallback, useSyncExternalStore } from "react";

// Moments the player kept: "worth another look". Local to this device.

const KEY = "skillytics.saved.v1";
const EMPTY: string[] = [];
const listeners = new Set<() => void>();
let cache: Record<string, string[]> | null = null;

function read(): Record<string, string[]> {
  if (cache) return cache;
  try {
    cache = JSON.parse(window.localStorage.getItem(KEY) ?? "{}") as Record<string, string[]>;
  } catch {
    cache = {};
  }
  return cache;
}

function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

export function useSavedMoments(matchId: string) {
  const ids = useSyncExternalStore(
    subscribe,
    () => read()[matchId] ?? EMPTY,
    () => EMPTY,
  );
  const toggle = useCallback(
    (id: string) => {
      const all = read();
      const current = all[matchId] ?? [];
      cache = { ...all, [matchId]: current.includes(id) ? current.filter((x) => x !== id) : [...current, id] };
      try {
        window.localStorage.setItem(KEY, JSON.stringify(cache));
      } catch {
        // storage unavailable: saved for this visit only
      }
      listeners.forEach((listener) => listener());
    },
    [matchId],
  );
  return { ids, toggle };
}

export function clearSaved() {
  try {
    window.localStorage.removeItem(KEY);
  } catch {
    // nothing to clear
  }
  cache = {};
  listeners.forEach((listener) => listener());
}
