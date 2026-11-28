import { useMemo } from "react";
import { type Claim, useIdentity } from "./identity";
import { type Link, useLinks } from "./links";
import { MATCHES, type MatchMeta, matchMeta } from "./matches";

// Your football history: every match you've found yourself in, in the order they were
// played, and what each one is to your current development block. The match that set the
// block is where your edge came from; matches before it are context (You vs you), never a
// test, because no training happened between them; matches after it are the tests of your
// mission (Proof). Screens read this instead of counting or picking matches themselves.

export type MatchRole = "before" | "set" | "test";

export interface PlayedMatch extends MatchMeta {
  /** who you are in this match */
  playerKey: string;
  role: MatchRole;
}

export interface History {
  /** you in every match you've found yourself in, oldest first */
  matches: PlayedMatch[];
  /** the match that set your current block (where your edge came from) */
  set: PlayedMatch | null;
  /** earlier matches: context only */
  before: PlayedMatch[];
  /** later matches: each one tests your mission */
  tests: PlayedMatch[];
  /** matches here you haven't found yourself in yet (or said you weren't in) */
  unfound: MatchMeta[];
  /** a match after the one that set your block that's waiting for you to find yourself in it */
  next: MatchMeta | null;
  /** matches you said you weren't in */
  absent: MatchMeta[];
  /** matches on camera */
  count: number;
}

const EMPTY: History = { matches: [], set: null, before: [], tests: [], unfound: [], next: null, absent: [], count: 0 };

/** A match the cloud published (a real one), as against one shipped with the app (the demo). */
const published = (m: MatchMeta) => m.base !== undefined;

/**
 * The matches that could be yours: the same kind as the one you were found in. The shipped demo
 * games and real published matches never mix, so a player found in a real match is never asked
 * about the January demo games (other players, another team), and the demo stays a demo.
 */
export function yourPool(main: MatchMeta): MatchMeta[] {
  return MATCHES.filter((m) => published(m) === published(main));
}

export function buildHistory(claim: Claim | null, links: Record<string, Link>): History {
  const main = claim ? matchMeta(claim.matchId) : undefined;
  if (!claim || !main) return EMPTY;
  const pool = yourPool(main);
  const answered = (id: string) => !!links[id];
  const played = (id: string) => id === main.id || (answered(id) && !links[id].absent);
  const matches: PlayedMatch[] = pool.filter((m) => played(m.id))
    .map((m) => ({
      ...m,
      playerKey: m.id === main.id ? claim.playerKey : links[m.id].playerKey,
      role: (m.id === main.id ? "set" : m.order < main.order ? "before" : "test") as MatchRole,
    }))
    .sort((a, b) => a.order - b.order);
  return {
    matches,
    set: matches.find((m) => m.role === "set") ?? null,
    before: matches.filter((m) => m.role === "before"),
    tests: matches.filter((m) => m.role === "test"),
    unfound: pool.filter((m) => !answered(m.id) && m.id !== main.id),
    next: pool.find((m) => m.order > main.order && !answered(m.id)) ?? null,
    absent: pool.filter((m) => links[m.id]?.absent),
    count: matches.length,
  };
}

export function useHistory() {
  const { claim } = useIdentity();
  const { links, link, unlink, markAbsent } = useLinks(claim ? `${claim.matchId}:${claim.playerKey}` : null);
  const history = useMemo(() => buildHistory(claim, links), [claim, links]);
  return { ...history, link, unlink, markAbsent };
}
