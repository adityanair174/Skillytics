import { createContext, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import { type PlayerAnalysis, analysePlayer } from "./analysis";
import { useIdentity } from "./identity";
import { type NextEdge, buildEdge } from "./edge";
import {
  type BallPattern,
  type BallSpell,
  type GameArc,
  type Partner,
  ballPattern,
  ballSpells,
  fastestMoment,
  gameArc,
  nearestTeammate,
} from "./game";
import { type Finding, buildFindings } from "./insights";
import { loadMatch } from "./load";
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
  edge: NextEdge;
  context: GameContext;
}

export function playerView(data: MatchData, key: string): PlayerView | null {
  const report = data.bundle.players.find((p) => p.key === key);
  const track = data.byKey.get(key);
  if (!report || !track) return null;
  const field = data.bundle.match.field;
  const analysis = analysePlayer(track, data.hz, field);
  const spells = ballSpells(data, track);
  const pattern = ballPattern(spells);
  const findings = buildFindings(report, analysis, field, data.hz, data.bundle.match.duration_s, pattern);
  const context: GameContext = {
    arc: gameArc(data, report.team),
    spells,
    pattern,
    partner: nearestTeammate(data, track, report.team),
    fastest: formatSpeed(report.metrics.sustained_top_speed) ? fastestMoment(track, data.hz) : null,
  };
  return { report, track, analysis, findings, edge: buildEdge(findings, analysis, pattern), context };
}

/** The claimed player's view, or null when nobody has claimed a player yet. */
export function usePlayer(): PlayerView | null {
  const data = useMatch();
  const { claim } = useIdentity();
  const key = claim?.playerKey;
  return useMemo(() => (key ? playerView(data, key) : null), [data, key]);
}
