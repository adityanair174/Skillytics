import { useCallback, useSyncExternalStore } from "react";

// What the player says about themselves on their card, how it looks, and what goes on
// the copy they save or send. Self-chosen, never assessed, kept only in this browser.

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

const KEY = "skillytics.passport.v1";
const DEFAULT_SHOW: CardShow = { team: true, place: true, signature: true, numbers: false };
const EMPTY: PassportDetails = { number: "", position: "", place: "", style: "blue", show: DEFAULT_SHOW };
const listeners = new Set<() => void>();
let cache: PassportDetails | null = null;

function read(): PassportDetails {
  if (cache) return cache;
  try {
    const stored = JSON.parse(window.localStorage.getItem(KEY) ?? "{}") as Partial<PassportDetails>;
    cache = { ...EMPTY, ...stored, show: { ...DEFAULT_SHOW, ...(stored.show ?? {}) } };
  } catch {
    cache = EMPTY;
  }
  return cache;
}

function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

export function usePassport() {
  const details = useSyncExternalStore(subscribe, read, () => EMPTY);
  const save = useCallback((next: Partial<PassportDetails>) => {
    const current = read();
    cache = { ...current, ...next, show: { ...current.show, ...(next.show ?? {}) } };
    try {
      window.localStorage.setItem(KEY, JSON.stringify(cache));
    } catch {
      // storage unavailable: the details last for this visit only
    }
    listeners.forEach((listener) => listener());
  }, []);
  return { details, save };
}

export function clearPassport() {
  try {
    window.localStorage.removeItem(KEY);
  } catch {
    // nothing to clear
  }
  cache = EMPTY;
  listeners.forEach((listener) => listener());
}

export const defaultPassport = (): PassportDetails => ({ ...EMPTY, show: { ...DEFAULT_SHOW } });
