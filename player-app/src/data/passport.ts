import { noteWrite } from "./sync";
import { useCallback, useSyncExternalStore } from "react";

// What the player says about themselves on their card, how it looks, and what goes on
// the copy they save or send. Self-chosen, never assessed, kept per player in this browser.

export type CardStyle = "blue" | "night" | "paper";

export interface CardShow {
  /** team and occasion in the footer */
  team: boolean;
  /** the place the player typed */
  place: boolean;
  /** the signature line from the evidence */
  signature: boolean;
  /** rounded, estimated numbers: off by default */
  numbers: boolean;
}

export interface PassportDetails {
  number: string;
  position: string;
  /** what the player wants from their football right now (focus.ts GOALS), "" until they say */
  goal: string;
  place: string;
  style: CardStyle;
  show: CardShow;
}

export const POSITIONS = ["Goalkeeper", "Defender", "Midfielder", "Forward", "All over"] as const;
export const CARD_STYLES: { id: CardStyle; label: string }[] = [
  { id: "blue", label: "Blue" },
  { id: "night", label: "Night" },
  { id: "paper", label: "Paper" },
];

const KEY = "skillytics.passport.v2";
const DEFAULT_SHOW: CardShow = { team: true, place: true, signature: true, numbers: false };
const EMPTY: PassportDetails = { number: "", position: "", goal: "", place: "", style: "blue", show: DEFAULT_SHOW };
const listeners = new Set<() => void>();
let cache: Record<string, PassportDetails> | null = null;

function read(): Record<string, PassportDetails> {
  if (cache) return cache;
  try {
    const stored = JSON.parse(window.localStorage.getItem(KEY) ?? "{}") as Record<string, Partial<PassportDetails>>;
    cache = Object.fromEntries(Object.entries(stored).map(([player, d]) => [player, { ...EMPTY, ...d, show: { ...DEFAULT_SHOW, ...(d.show ?? {}) } }]));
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

export function usePassport(player: string | null | undefined) {
  const key = player ?? "none";
  const details = useSyncExternalStore(
    subscribe,
    () => read()[key] ?? EMPTY,
    () => EMPTY,
  );
  const save = useCallback(
    (next: Partial<PassportDetails>) => {
      const all = read();
      const current = all[key] ?? EMPTY;
      cache = { ...all, [key]: { ...current, ...next, show: { ...current.show, ...(next.show ?? {}) } } };
      try {
        window.localStorage.setItem(KEY, JSON.stringify(cache));
        noteWrite(KEY);
      } catch {
        // storage unavailable: the details last for this visit only
      }
      listeners.forEach((listener) => listener());
    },
    [key],
  );
  return { details, save };
}

export function clearPassport() {
  try {
    window.localStorage.removeItem(KEY);
    window.localStorage.removeItem("skillytics.passport.v1");
  } catch {
    // nothing to clear
  }
  cache = {};
  listeners.forEach((listener) => listener());
}

export const defaultPassport = (): PassportDetails => ({ ...EMPTY, show: { ...DEFAULT_SHOW } });
