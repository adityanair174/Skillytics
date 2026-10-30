import { bandSpan } from "../data/analysis";
import type { NextEdge } from "../data/edge";
import { positionAt } from "../data/load";
import type { PlayerView } from "../data/match";
import type { Field, MatchData } from "../data/types";
import { arrowTarget } from "./diagram";

// "Show me what you mean": the next edge, shown on the player's own moments. Each evidence
// clip plays as footage, then the pitch shows what they did (their path, and the ball's when
// the edge is about the ball), then a ghost of them tries the edge once from where they were.
// It is an experiment to try, not the run they should have made, so nothing here says
// "should", and the ghost is a direction, not a measured best position.

export interface Pt {
  x: number;
  y: number;
}

export interface ShowMeClip {
  start: number;
  end: number;
  title: string;
  /** the player's real path through the clip, in metres */
  path: Pt[];
  /** where the ball went, only when the edge is about the ball */
  ball: Pt[];
  /** where the player was as the clip began: the ghost starts here */
  from: Pt;
  /** where the ghost goes; null when the edge isn't about where to go */
  to: Pt | null;
  /** where a pass to the ghost would come from (the ball's average spot), for ball edges */
  passFrom: Pt | null;
}

export interface ShowMeLines {
  /** during the clip: what to watch for */
  watch: string;
  /** after it: what the cameras saw you do */
  did: string;
  /** the experiment, from the edge's own cue */
  tryIt: string;
}

const isBallEdge = (edge: NextEdge) => edge.id === "show-for-ball" || edge.id === "hold-the-outlet";

const inside = (field: Field, p: Pt): Pt => ({
  x: Math.min(field.length_m - 0.5, Math.max(0.5, p.x)),
  y: Math.min(field.width_m - 0.5, Math.max(0.5, p.y)),
});

/**
 * Where the edge suggests going from one real moment. For showing for the ball, move towards
 * it and stop about five metres short (a passing angle, not a collision); for holding the
 * middle, stay central; otherwise the same target as the edge diagram.
 */
export function suggestedTarget(edge: NextEdge, field: Field, me: Pt, ball: Pt | null): Pt | null {
  if (edge.id === "show-for-ball") {
    if (!ball) {
      if (!edge.side) return null;
      const [from, to] = bandSpan(edge.side, field);
      return inside(field, { x: me.x, y: (from + to) / 2 });
    }
    const dx = ball.x - me.x;
    const dy = ball.y - me.y;
    const d = Math.hypot(dx, dy);
    if (d < 0.5) return null;
    const go = Math.max(2, d - 5);
    return inside(field, { x: me.x + (dx / d) * go, y: me.y + (dy / d) * go });
  }
  if (edge.id === "hold-the-outlet") return inside(field, { x: me.x, y: field.width_m / 2 });
  const target = arrowTarget(edge, field, me);
  return target ? inside(field, target) : null;
}

function pointsIn(xs: Float32Array, ys: Float32Array, from: number, to: number): Pt[] {
  const out: Pt[] = [];
  for (let i = Math.max(0, from); i <= Math.min(xs.length - 1, to); i++) {
    if (Number.isFinite(xs[i]) && Number.isFinite(ys[i])) out.push({ x: xs[i], y: ys[i] });
  }
  return out;
}

function mean(points: Pt[]): Pt | null {
  if (!points.length) return null;
  return { x: points.reduce((s, p) => s + p.x, 0) / points.length, y: points.reduce((s, p) => s + p.y, 0) / points.length };
}

/** The edge's evidence clips, each with what happened in it. Clips where the cameras didn't
 *  have the player are left out: there is nothing honest to draw for them. */
export function showMeClips(data: MatchData, view: PlayerView): ShowMeClip[] {
  const { edge, track } = view;
  const field = data.bundle.match.field;
  const out: ShowMeClip[] = [];
  for (const e of edge.evidence) {
    const i0 = Math.round(e.start * data.hz);
    const i1 = Math.round(e.end * data.hz);
    const path = pointsIn(track.x, track.y, i0, i1);
    if (path.length < 2) continue;
    const at = positionAt(track, e.start, data.hz);
    const from = at ? { x: at[0], y: at[1] } : path[0];
    const ball = isBallEdge(edge) ? pointsIn(data.ball.x, data.ball.y, i0, i1) : [];
    const ballMean = mean(ball);
    out.push({
      start: e.start,
      end: e.end,
      title: e.label,
      path,
      ball,
      from,
      to: suggestedTarget(edge, field, from, ballMean),
      passFrom: isBallEdge(edge) ? ballMean : null,
    });
  }
  return out;
}

export function showMeLines(edge: NextEdge): ShowMeLines {
  const tryIt = edge.cue[1];
  switch (edge.id) {
    case "show-for-ball":
      return { watch: `The ball goes to the ${edge.side ?? "near"} side. Watch where you go.`, did: "You stayed in the middle.", tryIt };
    case "hold-the-outlet":
      return { watch: "The ball goes wide. Watch where you go.", did: "You went with it.", tryIt };
    case "through-middle": {
      const side = edge.observation?.id === "space-near" ? "near" : "far";
      return { watch: "Watch where you play.", did: `You stayed on the ${side} side.`, tryIt };
    }
    case "wide-angle":
      return { watch: "Watch where you play.", did: "You stayed through the middle.", tryIt };
    case "other-end":
      return { watch: "Watch where you play.", did: "You stayed at one end.", tryIt };
    case "busy-fifteen":
      return { watch: "Your busiest spell.", did: "That was your busy pace.", tryIt };
    default:
      return { watch: "Watch where you go.", did: "This is where you went.", tryIt };
  }
}
