import { useSyncExternalStore } from "react";
import { type ProgressDoc, SYNCED_STORES, emptyProgress, mergeProgress } from "../../edge/progress";
import { apiFetch } from "./session";

// Your progress, kept with your sign-in (edge/progress.ts), so another phone, or this one after
// Safari clears its storage, picks up where you left off. Before the app first draws it brings in
// what your sign-in has and merges it with this device's (pullProgress, from main.tsx); after that,
// every change a store makes is noted (noteWrite) and sent a moment later, or as you leave the page.
// Without the store (the dev server, offline, not set up yet) everything stays on this device as
// before. Device preferences (sound, zoom, the link you came in on) never travel.

const STAMPS_KEY = "skillytics.sync.v1";
const ENDPOINT = `${import.meta.env.BASE_URL}api/progress`;
const PUSH_DELAY_MS = 1500;
const PULL_TIMEOUT_MS = 2500;
/** keepalive requests are capped at 64 KB; bigger progress goes the ordinary way */
const KEEPALIVE_LIMIT = 60 * 1024;

export type SyncStatus = "off" | "on" | "error";
interface SyncState {
  status: SyncStatus;
  savedAt: string | null;
}

let state: SyncState = { status: "off", savedAt: null };
let enabled = false;
let dirty = false;
let timer: number | undefined;
const listeners = new Set<() => void>();

function setState(next: Partial<SyncState>) {
  state = { ...state, ...next };
  listeners.forEach((l) => l());
}

function readStamps(): Record<string, string> {
  try {
    return JSON.parse(window.localStorage.getItem(STAMPS_KEY) ?? "{}") as Record<string, string>;
  } catch {
    return {};
  }
}

function writeStamps(stamps: Record<string, string>) {
  try {
    window.localStorage.setItem(STAMPS_KEY, JSON.stringify(stamps));
  } catch {
    // storage unavailable: nothing to stamp
  }
}

/** This device's progress as a progress file: each store, and when it last changed here. */
export function localDoc(): ProgressDoc {
  const doc = emptyProgress();
  const stamps = readStamps();
  for (const key of Object.keys(SYNCED_STORES)) {
    let raw: string | null = null;
    try {
      raw = window.localStorage.getItem(key);
    } catch {
      raw = null;
    }
    if (raw === null) {
      // cleared here after it had been set: send the clearing, so it stays cleared everywhere
      if (stamps[key]) {
        doc.stores[key] = null;
        doc.stamps[key] = stamps[key];
      }
      continue;
    }
    try {
      doc.stores[key] = JSON.parse(raw);
    } catch {
      continue;
    }
    if (stamps[key]) doc.stamps[key] = stamps[key];
  }
  return doc;
}

/** Writes a progress file into this device's storage. Only before the stores have read it (on start). */
export function applyDoc(doc: ProgressDoc) {
  for (const [key, value] of Object.entries(doc.stores)) {
    if (!(key in SYNCED_STORES)) continue;
    try {
      if (value === null) window.localStorage.removeItem(key);
      else window.localStorage.setItem(key, JSON.stringify(value));
    } catch {
      // storage unavailable: this visit runs on what the stores have
    }
  }
  writeStamps({ ...readStamps(), ...doc.stamps });
}

/** A store just changed on this device: note when, and send it a moment later. */
export function noteWrite(key: string) {
  if (!(key in SYNCED_STORES)) return;
  writeStamps({ ...readStamps(), [key]: new Date().toISOString() });
  dirty = true;
  schedulePush();
}

function schedulePush() {
  if (!enabled) return;
  window.clearTimeout(timer);
  timer = window.setTimeout(() => void push(), PUSH_DELAY_MS);
}

async function push(leaving = false): Promise<void> {
  if (!enabled) return;
  window.clearTimeout(timer);
  const body = JSON.stringify(localDoc());
  dirty = false;
  try {
    const res = await apiFetch(ENDPOINT, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      credentials: "same-origin",
      body,
      keepalive: leaving && body.length <= KEEPALIVE_LIMIT,
    });
    setState(res.ok ? { status: "on", savedAt: new Date().toISOString() } : { status: "error" });
    if (!res.ok) dirty = true;
  } catch {
    dirty = true;
    setState({ status: "error" });
  }
}

const sameStores = (a: ProgressDoc, b: ProgressDoc) => JSON.stringify(a.stores) === JSON.stringify(b.stores);

/**
 * Before the app first draws: your sign-in's progress, merged with this device's (this device wins
 * a tie). Gives up quietly after a moment, or when there's no progress store, and the app runs on
 * what this device has.
 */
export async function pullProgress(fetcher: typeof fetch = apiFetch, timeoutMs = PULL_TIMEOUT_MS): Promise<void> {
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetcher(ENDPOINT, { credentials: "same-origin", headers: { Accept: "application/json" }, signal: controller.signal });
    if (!res.ok || !(res.headers.get("Content-Type") ?? "").includes("application/json")) return;
    const body = (await res.json()) as { doc: ProgressDoc | null };
    enabled = true;
    setState({ status: "on" });
    const local = localDoc();
    if (body.doc) {
      const merged = mergeProgress(local, body.doc);
      applyDoc(merged);
      // this device had something your sign-in didn't: send it
      if (!sameStores(merged, body.doc)) schedulePush();
    } else if (Object.keys(local.stores).length) {
      // the first device: what's here becomes your sign-in's
      schedulePush();
    }
  } catch {
    // offline, slow, or no store: this device only
  } finally {
    window.clearTimeout(timeout);
  }
}

// leaving the page (or the app going to the background on a phone): send what hasn't gone yet
if (typeof document !== "undefined") {
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "hidden" && dirty) void push(true);
  });
}

/** Deletes your progress from your sign-in (this device's copy is the caller's to clear). */
export async function deleteProgress(): Promise<boolean> {
  window.clearTimeout(timer);
  dirty = false;
  try {
    const res = await apiFetch(ENDPOINT, { method: "DELETE" });
    if (res.ok) {
      writeStamps({});
      setState({ savedAt: null });
    }
    return res.ok;
  } catch {
    return false;
  }
}

/** Clears this device's sync stamps, for "Forget this device". */
export function clearSyncStamps() {
  try {
    window.localStorage.removeItem(STAMPS_KEY);
  } catch {
    // nothing to clear
  }
  dirty = false;
  window.clearTimeout(timer);
}

export function useSyncState(): SyncState {
  return useSyncExternalStore(
    (listener) => {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
    () => state,
    () => state,
  );
}
