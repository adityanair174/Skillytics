import { useCallback } from "react";
import type { Session } from "./edge";
import type { PlayerView } from "./match";
import { daysBetween, dayLabel, todayISO, upcomingMatch, usePlan } from "./plan";
import { useBlockProgress } from "./progress";

// One development block as the player lives it: the sessions, what's done, which day each
// one is on, and when the match is. Today and Train read the same thing.

/** One player's block for one match and edge. Progress, plan and log are kept under it. */
export function blockIdFor(matchId: string, view: PlayerView | null): string {
  return view ? `${matchId}:${view.report.key}:${view.edge.id}` : "none";
}

export function useTraining(matchId: string, view: PlayerView | null) {
  const blockId = blockIdFor(matchId, view);
  const player = view?.report.key ?? null;
  const progress = useBlockProgress(blockId);
  const training: Session[] = view ? view.edge.sessions.filter((s) => s.id !== "primer") : [];
  const primer = view?.edge.sessions.find((s) => s.id === "primer") ?? null;
  const done = progress.done;
  const isDone = useCallback((id: string) => !!done[id], [done]);
  const { plan, setMatchDay, setDay, setCue } = usePlan(
    blockId,
    training.map((s) => s.id),
    isDone,
  );
  const today = todayISO();
  const match = upcomingMatch(plan, today);

  /** "Tue", "Today", or "Catch up" when the planned day has gone by. */
  const when = (sessionId: string): string => {
    const day = plan.days[sessionId];
    if (!day) return "Any day";
    return daysBetween(today, day) < 0 ? "Catch up" : dayLabel(day, today);
  };

  return { blockId, player, progress, training, primer, isDone, plan, match, today, when, setMatchDay, setDay, setCue };
}
