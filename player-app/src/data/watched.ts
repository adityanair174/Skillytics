import { noteWrite } from "./sync";
import { useSyncExternalStore } from "react";

// What this device has watched to the end, per player (each player's story and highlights are
// their own): the match story (drives the "new story" dot and the first step of the week) and
// your highlights (Today moves on once you've seen them).

function flagStore(KEY: string) {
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

  function has(matchId: string, player: string | null | undefined): boolean {
    return !!read()[keyOf(matchId, player)];
  }

  function mark(matchId: string, player: string | null | undefined) {
    if (!player || has(matchId, player)) return;
    cache = { ...read(), [keyOf(matchId, player)]: new Date().toISOString() };
    try {
      window.localStorage.setItem(KEY, JSON.stringify(cache));
      noteWrite(KEY);
    } catch {
      // storage unavailable: nothing to remember
    }
    listeners.forEach((listener) => listener());
  }

  function use(matchId: string, player: string | null | undefined): boolean {
    return useSyncExternalStore(
      subscribe,
      () => has(matchId, player),
      () => false,
    );
  }

  function clear() {
    try {
      window.localStorage.removeItem(KEY);
    } catch {
      // nothing to clear
    }
    cache = {};
    listeners.forEach((listener) => listener());
  }

  return { has, mark, use, clear };
}

const stories = flagStore("skillytics.story.v1");
const reels = flagStore("skillytics.reel.v1");

export const storyWatched = stories.has;
export const markWatched = stories.mark;
export const useStoryWatched = stories.use;

export const reelWatched = reels.has;
export const markReelWatched = reels.mark;
export const useReelWatched = reels.use;

export function clearWatched() {
  stories.clear();
  reels.clear();
}
