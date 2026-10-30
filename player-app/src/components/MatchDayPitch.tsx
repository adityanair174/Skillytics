import { useMemo } from "react";
import { edgeTarget } from "../data/edge";
import type { PlayerView } from "../data/match";
import type { MatchData } from "../data/types";
import { drawMatchDay, runTarget, targetStrips } from "../lib/matchday";
import { IsoCanvas, type Paint } from "./IsoCanvas";

// The match-day plan as your next match: the pitch with its two cameras switching on, the
// strip your edge is about lit on the ground, you where you usually play, and the run to try.

const ramp = (t: number, a: number, b: number) => Math.min(1, Math.max(0, (t - a) / (b - a)));

export function MatchDayPitch({ data, view, className = "" }: { data: MatchData; view: PlayerView; className?: string }) {
  const field = data.bundle.match.field;
  const strips = useMemo(() => targetStrips(edgeTarget(view.edge, field)), [view.edge, field]);
  const you = view.analysis.avg;
  const target = useMemo(() => runTarget(you, strips, field), [you, strips, field]);
  const paint: Paint = (ctx, w, h, t) =>
    drawMatchDay(ctx, w, h, field, { strips, you, target, lit: ramp(t, 0, 0.35), glow: ramp(t, 0.15, 0.5), run: ramp(t, 0.35, 1) });
  const label = `Your next match: the two cameras filming${strips.length ? `, the strip for "${view.edge.short}" lit on the pitch` : ""}${target ? ", and a run into it from where you usually play" : ""}.`;
  return (
    <div className={`matchday-pitch ${className}`}>
      <IsoCanvas paint={paint} label={label} duration={1800} />
    </div>
  );
}
