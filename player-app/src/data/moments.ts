// The moments of a match worth going back to, and what was happening at any second.
// Every moment passes the same gates as the story: no ball moments without the ball
// finding, no speed without a speed estimate. Ball moments use ball *position* only.

import type { Side } from "./game";
import { positionAt } from "./load";
import type { PlayerView } from "./match";
import { formatClock, formatSpeed } from "./trust";
import type { MatchData } from "./types";

export type MomentKind = "turn" | "busiest" | "fastest" | "ball";

export interface KeyMoment {
  /** stable across visits, for saving */
  id: string;
  kind: MomentKind;
  start: number;
  end: number;
  /** the representative second, for markers */
  at: number;
  title: string;
  detail: string;
  /** a real camera crop of the player near this moment, when there is one */
  photo: string | null;
  side?: Side;
  /** a ball moment that is evidence for the next edge */
  edge?: boolean;
}

/** Pace zones, the same boundaries the pipeline uses for walk / jog / run / sprint. */
export type Pace = "walk" | "jog" | "run" | "sprint";

export function paceOf(speed: number): Pace {
  return speed < 2 ? "walk" : speed < 4 ? "jog" : speed < 6 ? "run" : "sprint";
}

export const PACE_WORD: Record<Pace, string> = { walk: "Walking", jog: "Jogging", run: "Running", sprint: "Sprinting" };

function photoNear(view: PlayerView, start: number, end: number, at: number): string | null {
  const inside = view.report.moments.filter((m) => m.t >= start - 1.5 && m.t <= end + 1.5);
  if (!inside.length) return null;
  return inside.reduce((a, b) => (Math.abs(b.t - at) < Math.abs(a.t - at) ? b : a)).src;
}

export function keyMoments(data: MatchData, view: PlayerView): KeyMoment[] {
  const { analysis, findings, context, report } = view;
  const team = data.bundle.teams[report.team];
  const out: KeyMoment[] = [];
  const push = (m: Omit<KeyMoment, "photo">) => out.push({ ...m, photo: photoNear(view, m.start, m.end, m.at) });

  const turn = context.arc.turn;
  if (turn !== null) {
    const ours = context.arc.kind === "lost-grip";
    push({
      id: `turn-${Math.round(turn)}`,
      kind: "turn",
      start: Math.max(0, turn - 4),
      end: Math.min(data.bundle.match.duration_s, turn + 4),
      at: turn,
      title: "The game turned",
      detail: ours ? `Your team (${team.name.toLowerCase()}) held most of the ground until here.` : "Your team took the ground back from here.",
    });
  }

  if (analysis.busiest && findings.some((f) => f.family === "intensity")) {
    const { start, end, rate, typical } = analysis.busiest;
    push({
      id: `busiest-${Math.round(start)}`,
      kind: "busiest",
      start,
      end,
      at: start + (end - start) / 2,
      title: "Your busiest fifteen seconds",
      detail: rate >= typical * 1.4 ? "Much busier than your usual pace." : "Busier than your usual pace.",
    });
  }

  const speed = formatSpeed(report.metrics.sustained_top_speed);
  if (speed && context.fastest !== null) {
    push({
      id: `fastest-${Math.round(context.fastest)}`,
      kind: "fastest",
      start: Math.max(0, context.fastest - 3),
      end: context.fastest + 3,
      at: context.fastest,
      title: "Your fastest second",
      detail: `About ${speed.kmh.replace("~", "")}, your best full second.`,
    });
  }

  const pattern = context.pattern;
  if (pattern && findings.some((f) => f.family === "ball")) {
    const edgeSide = pattern.kind === "followed-both" ? null : pattern.side;
    for (const spell of [...pattern.spells, ...pattern.other]) {
      const followed = spell.response === "followed";
      push({
        id: `ball-${spell.side}-${Math.round(spell.start * 10)}`,
        kind: "ball",
        start: spell.start,
        end: spell.end,
        at: spell.start,
        side: spell.side,
        edge: spell.side === edgeSide && !followed,
        title: followed ? `Ball ${spell.side}, you went with it` : `Ball ${spell.side}, you stayed central`,
        detail: followed ? `You moved towards the ${spell.side} touchline with the ball.` : "This is what your next edge is about.",
      });
    }
  }

  return out.sort((a, b) => a.start - b.start);
}

/** Ball moments that say the same thing, gathered into one card: "three times". */
export interface MomentGroup {
  /** the first moment's id: stable across visits, unique on the page */
  id: string;
  kind: MomentKind;
  title: string;
  detail: string;
  edge: boolean;
  /** in time order */
  moments: KeyMoment[];
}

/** Repeats of a ball pattern become one group; every other moment stands alone. Your edge first, then time order. */
export function groupMoments(moments: KeyMoment[]): MomentGroup[] {
  const groups: MomentGroup[] = [];
  const byKey = new Map<string, MomentGroup>();
  for (const m of moments) {
    const key = m.kind === "ball" ? `ball:${m.title}` : m.id;
    const group = byKey.get(key);
    if (group) {
      group.moments.push(m);
      group.edge ||= !!m.edge;
      continue;
    }
    const next: MomentGroup = { id: m.id, kind: m.kind, title: m.title, detail: m.detail, edge: !!m.edge, moments: [m] };
    byKey.set(key, next);
    groups.push(next);
  }
  return groups.sort((a, b) => Number(b.edge) - Number(a.edge));
}

/** What was happening at second `t`, in a few words, for the replay caption. */
const PRIORITY: Record<MomentKind, number> = { fastest: 0, ball: 1, turn: 2, busiest: 3 };

export function captionAt(data: MatchData, view: PlayerView, moments: KeyMoment[], t: number): string {
  const hit = moments.filter((m) => t >= m.start && t <= m.end).sort((a, b) => PRIORITY[a.kind] - PRIORITY[b.kind])[0];
  if (hit) return hit.title;
  if (!positionAt(view.track, t, data.hz)) {
    const first = view.track.x.findIndex((x) => Number.isFinite(x)) / data.hz;
    return t < first ? "Before the cameras found you" : "The cameras lost you here";
  }
  const s = view.analysis.speed[Math.round(t * data.hz)];
  return Number.isFinite(s) ? PACE_WORD[paceOf(s)] : `At ${formatClock(t)}`;
}
