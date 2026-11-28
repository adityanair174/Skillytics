import { noteWrite } from "./sync";
import { useCallback, useSyncExternalStore } from "react";

// Moments the player kept: "worth another look". Per player, local to this device.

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

export function useSavedMoments(matchId: string, player: string | null | undefined) {
  const key = `${matchId}:${player ?? "none"}`;
  const ids = useSyncExternalStore(
    subscribe,
    () => read()[key] ?? EMPTY,
    () => EMPTY,
  );
  const toggle = useCallback(
    (id: string) => {
      const all = read();
      const current = all[key] ?? [];
      cache = { ...all, [key]: current.includes(id) ? current.filter((x) => x !== id) : [...current, id] };
      try {
        window.localStorage.setItem(KEY, JSON.stringify(cache));
        noteWrite(KEY);
      } catch {
        // storage unavailable: saved for this visit only
      }
      listeners.forEach((listener) => listener());
    },
    [key],
  );
  return { ids, toggle };
}

/** How many moments you kept from one match: a count for your season, read without subscribing. */
export function savedCountFor(matchId: string, player: string | null | undefined): number {
  return (read()[`${matchId}:${player ?? "none"}`] ?? []).length;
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
