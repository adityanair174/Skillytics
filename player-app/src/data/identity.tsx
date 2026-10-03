import { createContext, useCallback, useContext, useMemo, useState, type ReactNode } from "react";

// Who the viewer said they are. Lives only in this browser: confirming yourself is the
// "player_confirmed" roster step, and nothing is sent anywhere.

export interface Claim {
  matchId: string;
  playerKey: string;
  name: string;
  claimedAt: string;
}

const STORAGE_KEY = "skillytics.claim.v1";

/** Dev only: `?as=p8&name=Arjun` opens the app as that player, for demos and visual QA. */
function devClaim(): Claim | null {
  if (!import.meta.env.DEV || typeof window === "undefined") return null;
  const params = new URLSearchParams(window.location.search);
  const key = params.get("as");
  if (!key) return null;
  return { matchId: "game4", playerKey: key, name: params.get("name") ?? "Arjun", claimedAt: new Date().toISOString() };
}

function readClaim(): Claim | null {
  const dev = devClaim();
  if (dev) {
    writeClaim(dev);
    return dev;
  }
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Claim;
    return parsed && typeof parsed.playerKey === "string" ? parsed : null;
  } catch {
    return null;
  }
}

function writeClaim(claim: Claim | null): void {
  try {
    if (claim) window.localStorage.setItem(STORAGE_KEY, JSON.stringify(claim));
    else window.localStorage.removeItem(STORAGE_KEY);
  } catch {
    // Private mode or blocked storage: the claim simply lasts for this visit.
  }
}

interface IdentityValue {
  claim: Claim | null;
  setClaim: (claim: Claim) => void;
  clearClaim: () => void;
}

const IdentityContext = createContext<IdentityValue | null>(null);

export function IdentityProvider({ children }: { children: ReactNode }) {
  const [claim, setState] = useState<Claim | null>(() => readClaim());
  const setClaim = useCallback((next: Claim) => {
    writeClaim(next);
    setState(next);
  }, []);
  const clearClaim = useCallback(() => {
    writeClaim(null);
    setState(null);
  }, []);
  const value = useMemo(() => ({ claim, setClaim, clearClaim }), [claim, setClaim, clearClaim]);
  return <IdentityContext.Provider value={value}>{children}</IdentityContext.Provider>;
}

export function useIdentity(): IdentityValue {
  const value = useContext(IdentityContext);
  if (!value) throw new Error("useIdentity outside IdentityProvider");
  return value;
}

export function displayName(claim: Claim | null): string {
  return claim?.name?.trim() || "you";
}
