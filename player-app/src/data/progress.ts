import { noteWrite } from "./sync";
import { useCallback, useSyncExternalStore } from "react";

// Which Development Block sessions the player has finished. Local to this device.
// Completion is recorded quietly: transfer, not the tick, is what the app celebrates.
// One shared store, so the week plan, the Train tab and the nav ring all move together.

const KEY = "skillytics.block.v1";

type Done = Record<string, string>;
type All = Record<string, Done>;

const EMPTY: Done = {};
const listeners = new Set<() => void>();
let cache: All | null = null;

function read(): All {
  if (cache) return cache;
  try {
    cache = JSON.parse(window.localStorage.getItem(KEY) ?? "{}") as All;
  } catch {
    cache = {};
  }
  return cache;
}

function write(all: All) {
  cache = all;
  try {
    window.localStorage.setItem(KEY, JSON.stringify(all));
    noteWrite(KEY);
  } catch {
    // storage unavailable: progress lasts for this visit only
  }
  listeners.forEach((listener) => listener());
}

function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

export function useBlockProgress(blockId: string) {
  const done = useSyncExternalStore(
    subscribe,
    () => read()[blockId] ?? EMPTY,
    () => EMPTY,
  );
  const markDone = useCallback(
    (sessionId: string) => {
      const all = read();
      write({ ...all, [blockId]: { ...(all[blockId] ?? {}), [sessionId]: new Date().toISOString() } });
    },
    [blockId],
  );
  const undo = useCallback(
    (sessionId: string) => {
      const all = read();
      const next = { ...(all[blockId] ?? {}) };
      delete next[sessionId];
      write({ ...all, [blockId]: next });
    },
    [blockId],
  );
  return { done, markDone, undo };
}

export function clearLocalProgress() {
  try {
    window.localStorage.removeItem(KEY);
  } catch {
    // nothing to clear
  }
  cache = {};
  listeners.forEach((listener) => listener());
}
