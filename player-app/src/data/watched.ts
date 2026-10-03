import { useSyncExternalStore } from "react";

// Which match stories this device has watched to the end. Drives the "new story" dot on
// My Game and the first step of the week. Local only.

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

export function storyWatched(matchId: string): boolean {
  return !!read()[matchId];
}

export function markWatched(matchId: string) {
  if (storyWatched(matchId)) return;
  cache = { ...read(), [matchId]: new Date().toISOString() };
  try {
    window.localStorage.setItem(KEY, JSON.stringify(cache));
  } catch {
    // storage unavailable: nothing to remember
  }
  listeners.forEach((listener) => listener());
}

export function useStoryWatched(matchId: string): boolean {
  return useSyncExternalStore(
    subscribe,
    () => storyWatched(matchId),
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
