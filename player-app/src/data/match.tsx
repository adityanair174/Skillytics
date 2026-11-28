import { createContext, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import type { PlayerAnalysis } from "./analysis";
import { useIdentity } from "./identity";
import { type NextEdge, edgeFor } from "./edge";
import { type FocusChoice, NO_PROFILE, type Profile, chooseFocus, focusInput, goalOf, matchNorms, positionKind, teammatesOf } from "./focus";
import { type BallPattern, type BallSpell, type GameArc, type Partner, fastestMoment, gameArc, nearestTeammate } from "./game";
import type { Finding } from "./insights";
import { loadMatch } from "./load";
import { usePassport } from "./passport";
import { formatSpeed } from "./trust";
import type { MatchData, PlayerReport, Track } from "./types";

interface MatchState {
  data: MatchData | null;
  error: string | null;
}

const MatchContext = createContext<MatchState>({ data: null, error: null });

export function MatchProvider({ matchId, children }: { matchId: string; children: ReactNode }) {
  const [state, setState] = useState<MatchState>({ data: null, error: null });
  useEffect(() => {
    let alive = true;
    loadMatch(matchId)
      .then((data) => alive && setState({ data, error: null }))
      .catch((error: unknown) => alive && setState({ data: null, error: String(error) }));
    return () => {
      alive = false;
    };
  }, [matchId]);
  return <MatchContext.Provider value={state}>{children}</MatchContext.Provider>;
}

/** Another match's data, for screens that put two matches side by side. Loaded once. */
const loaded = new Map<string, Promise<MatchData>>();
export function useMatchData(matchId: string | null): MatchState {
  const [state, setState] = useState<MatchState>({ data: null, error: null });
  useEffect(() => {
    if (!matchId) return;
    let alive = true;
    const pending = loaded.get(matchId) ?? loadMatch(matchId);
    loaded.set(matchId, pending);
    pending
      .then((data) => alive && setState({ data, error: null }))
      .catch((error: unknown) => {
        loaded.delete(matchId);
        if (alive) setState({ data: null, error: String(error) });
      });
    return () => {
      alive = false;
    };
  }, [matchId]);
  return state;
}

/** Several matches at once (your test matches, say), keyed by id; missing ones aren't there yet. */
export function useMatchesData(ids: string[]): Record<string, MatchData> {
  const key = ids.join(",");
  const [state, setState] = useState<Record<string, MatchData>>({});
  useEffect(() => {
    let alive = true;
    const wanted = key ? key.split(",") : [];
    Promise.all(
      wanted.map((id) => {
        const pending = loaded.get(id) ?? loadMatch(id);
        loaded.set(id, pending);
        return pending.then((d) => [id, d] as const).catch(() => {
          loaded.delete(id);
          return null;
        });
      }),
    ).then((pairs) => {
      if (alive) setState(Object.fromEntries(pairs.filter((p): p is readonly [string, MatchData] => p !== null)));
    });
    return () => {
      alive = false;
    };
  }, [key]);
  return state;
}

export function useMatchState(): MatchState {
  return useContext(MatchContext);
}

export function useMatch(): MatchData {
  const { data } = useContext(MatchContext);
  if (!data) throw new Error("useMatch before the match loaded");
  return data;
}

export interface GameContext {
  arc: GameArc;
  spells: BallSpell[];
  pattern: BallPattern | null;
  partner: Partner | null;
  /** your fastest second, or null whenever the report holds your top speed back: the fastest second of a row
   * nobody has confirmed is only you can be someone else's sprint */
  fastest: number | null;
}

export interface PlayerView {
  report: PlayerReport;
  track: Track;
  analysis: PlayerAnalysis;
  findings: Finding[];
  /** your focus for the next match (data/focus.ts chose it) */
  edge: NextEdge;
  /** how it was chosen: its strength, and the others it beat */
  focus: FocusChoice;
  context: GameContext;
}

/** One player in one match. `profile` is what that player told us (where they play, what they want); it only changes their focus. */
export function playerView(data: MatchData, key: string, profile: Profile = NO_PROFILE): PlayerView | null {
  const input = focusInput(data, key);
  if (!input) return null;
  const { report, track, analysis, findings, pattern, spells } = input;
  const context: GameContext = {
    arc: gameArc(data, report.team),
    spells,
    pattern,
    partner: nearestTeammate(data, track, report.team),
    fastest: formatSpeed(report.metrics.sustained_top_speed) ? fastestMoment(track, data.hz) : null,
  };
  const focus = chooseFocus(input, matchNorms(data), profile, teammatesOf(data, key));
  const edge = edgeFor(focus.id, input) ?? edgeFor("baseline", input)!;
  return { report, track, analysis, findings, edge, focus, context };
}

/** The claimed player's view, or null when nobody has claimed a player yet. */
export function usePlayer(): PlayerView | null {
  const data = useMatch();
  const { claim } = useIdentity();
  const key = claim?.playerKey;
  const profile = useProfile();
  return useMemo(() => (key ? playerView(data, key, profile) : null), [data, key, profile]);
}

/** What the claimed player told us about themselves: where they play (from their card) and what they want. */
export function useProfile(): Profile {
  const { claim } = useIdentity();
  const { details } = usePassport(claim?.playerKey);
  return useMemo(() => ({ position: positionKind(details.position), goal: goalOf(details.goal) }), [details.position, details.goal]);
}
