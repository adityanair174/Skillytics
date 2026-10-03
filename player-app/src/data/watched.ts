import { useSyncExternalStore } from "react";

// Which match stories this device has watched to the end, per player (each player's story
// is their own). Drives the "new story" dot on My Game and the first step of the week.

const KEY = "skillytics.story.v1";

const listeners = new Set<() => void>();
let cache: Record<string, string> | null = null;

function read(): Record<string, string> {
  if (cache) return cache;
  try {
    cache = JSON.parse(window.localStorage.getItem(KEY) ?? "{}") as Record<string, string>;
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

const keyOf = (matchId: string, player: string | null | undefined) => `${matchId}:${player ?? "none"}`;

export function storyWatched(matchId: string, player: string | null | undefined): boolean {
  return !!read()[keyOf(matchId, player)];
}

export function markWatched(matchId: string, player: string | null | undefined) {
  if (!player || storyWatched(matchId, player)) return;
  cache = { ...read(), [keyOf(matchId, player)]: new Date().toISOString() };
  try {
    window.localStorage.setItem(KEY, JSON.stringify(cache));
  } catch {
    // storage unavailable: nothing to remember
  }
  listeners.forEach((listener) => listener());
}

export function useStoryWatched(matchId: string, player: string | null | undefined): boolean {
  return useSyncExternalStore(
    subscribe,
    () => storyWatched(matchId, player),
    () => false,
  );
}

export function clearWatched() {
  try {
    window.localStorage.removeItem(KEY);
  } catch {
    // nothing to clear
  }
  cache = {};
  listeners.forEach((listener) => listener());
}
