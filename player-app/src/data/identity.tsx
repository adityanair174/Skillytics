import { noteWrite } from "./sync";
import { createContext, useCallback, useContext, useMemo, useState, type ReactNode } from "react";
import { useLinks } from "./links";
import { MAIN_MATCH } from "./matches";

// Who the viewer said they are: confirming yourself is the "player_confirmed" roster step. Kept
// in this browser and, like the rest of your progress, with your sign-in (data/sync.ts), so another
// phone knows you without finding yourself again. (The moments you tap yourself in afterwards go to
// the tag store, data/tags.ts, which keeps no name.)

export interface Claim {
  matchId: string;
  playerKey: string;
  name: string;
  claimedAt: string;
  /** the run of the match the key belongs to (bundle.identity.run); keys change between runs */
  run?: string;
  /** your id in the tag store, once it has your tags: a run with tags names you by it */
  player?: string;
}

const STORAGE_KEY = "skillytics.claim.v1";

/** Dev only: `?as=p8&name=Arjun` opens the app as that player (`&match=<id>` in another match), for demos and visual QA. */
function devClaim(): Claim | null {
  if (!import.meta.env.DEV || typeof window === "undefined") return null;
  const params = new URLSearchParams(window.location.search);
  const key = params.get("as");
  if (!key) return null;
  return { matchId: params.get("match") ?? MAIN_MATCH, playerKey: key, name: params.get("name") ?? "Arjun", claimedAt: new Date().toISOString() };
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
    noteWrite(STORAGE_KEY);
  } catch {
    // Private mode or blocked storage: the claim simply lasts for this visit.
  }
}

interface IdentityValue {
  claim: Claim | null;
  setClaim: (claim: Claim) => void;
  clearClaim: () => void;
  /** only inside another of your matches: "I wasn't in this one" */
  markAbsent?: () => void;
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

/**
 * Inside one of your other matches: "you" are the player you linked there, so the same
 * screens (Find yourself, the replay) work unchanged. Confirming yourself there adds a
 * link; it never replaces who you are in your main match.
 */
export function LinkedIdentity({ matchId, children }: { matchId: string; children: ReactNode }) {
  const parent = useIdentity();
  const main = parent.claim;
  const { links, link, unlink, markAbsent } = useLinks(main ? `${main.matchId}:${main.playerKey}` : null);
  const here = links[matchId];
  const value = useMemo<IdentityValue>(
    () => ({
      claim: main && here && !here.absent ? { matchId, playerKey: here.playerKey, name: main.name, claimedAt: here.linkedAt } : null,
      setClaim: (next: Claim) => link(matchId, next.playerKey),
      clearClaim: () => unlink(matchId),
      markAbsent: () => markAbsent(matchId),
    }),
    [main, here, link, unlink, markAbsent, matchId],
  );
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
