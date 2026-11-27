import type { Span } from "../data/analysis";
import type { BallSpell, Side } from "../data/game";
import type { PlayerView } from "../data/match";
import { type Light, formatWorkRate, lightOf, movementShown, roundTo } from "../data/trust";
import { seenOfWords } from "../data/duration";

// You vs you: the same player in two matches, compared with the same rules. Each match
// passes its own trust gates; a row is only there when both matches have the evidence for
// it, and a difference only counts when it's big enough (the insight contract's 15%).
// The two matches are context, not a before and after: nothing here says you improved.

export interface GhostRow {
  id: "ball" | "ball-other" | "where" | "work" | "seen";
  title: string;
  then: string;
  now: string;
  verdict: string;
  light: Light;
  clips?: { then: Span[]; now: Span[] };
}

export interface Game {
  view: PlayerView;
  title: string;
  duration: number;
}

const weaker = (a: Light, b: Light): Light => (a === "dark" || b === "dark" ? "dark" : a === "soft" || b === "soft" ? "soft" : "lit");
const pct = (share: number) => `about ${roundTo(share * 100, 5)}%`;
const MAX_CLIP_S = 12;

function clip(span: Span): Span {
  if (span.end - span.start <= MAX_CLIP_S) return { start: span.start, end: span.end };
  const mid = (span.start + span.end) / 2;
  return { start: Math.round(mid - MAX_CLIP_S / 2), end: Math.round(mid + MAX_CLIP_S / 2) };
}

/** The touchline to compare: the one your next edge is about, else where the ball went most. */
export function ghostSide(then: PlayerView, now: PlayerView): Side {
  if (now.edge.side) return now.edge.side;
  if (now.context.pattern) return now.context.pattern.side;
  const count = (side: Side) => [...then.context.spells, ...now.context.spells].filter((s) => s.side === side && s.response !== "unseen").length;
  return count("far") > count("near") ? "far" : "near";
}

const seenOn = (v: PlayerView, side: Side): BallSpell[] => v.context.spells.filter((s) => s.side === side && s.response !== "unseen");

/** One touchline: when the ball went there, did you go towards it? */
function ballRow(then: Game, now: Game, side: Side, id: "ball" | "ball-other"): GhostRow | null {
  if (!movementShown(then.view.report) || !movementShown(now.view.report)) return null;
  const a = seenOn(then.view, side);
  const b = seenOn(now.view, side);
  if (!a.length && !b.length) return null;
  const went = (xs: BallSpell[]) => xs.filter((s) => s.response === "followed").length;
  const line = (xs: BallSpell[]) => (xs.length ? `Went towards it ${went(xs)} of ${xs.length}` : "The ball didn't go there");
  let verdict: string;
  if (a.length < 2 || b.length < 2) {
    verdict = `Not enough of the ball on that side in ${a.length < 2 ? then.title : now.title} to compare.`;
  } else {
    const diff = went(b) / b.length - went(a) / a.length;
    if (Math.abs(diff) < 0.34) verdict = went(a) + went(b) === 0 ? "You stayed central in both: the same habit, twice." : "The same pattern in both games.";
    else verdict = `You went towards it more in ${diff > 0 ? now.title : then.title}.`;
  }
  return {
    id,
    title: `When the ball went to the ${side} side`,
    then: line(a),
    now: line(b),
    verdict,
    light: weaker(lightOf(then.view.report.metrics.movement_heatmap.status), lightOf(now.view.report.metrics.movement_heatmap.status)),
    clips: { then: a.slice(0, 3).map(clip), now: b.slice(0, 3).map(clip) },
  };
}

function whereRow(then: Game, now: Game): GhostRow | null {
  if (!movementShown(then.view.report) || !movementShown(now.view.report)) return null;
  const where = (v: PlayerView) => {
    const { far, centre, near } = v.analysis.bands;
    if (centre >= far && centre >= near) return `Mostly through the middle, ${pct(centre)}`;
    return far >= near ? `Mostly along the far side, ${pct(far)}` : `Mostly along the near side, ${pct(near)}`;
  };
  const diff = now.view.analysis.bands.centre - then.view.analysis.bands.centre;
  return {
    id: "where",
    title: "Where you played",
    then: where(then.view),
    now: where(now.view),
    verdict: Math.abs(diff) < 0.15 ? "Much the same in both games." : diff > 0 ? `More of ${now.title} through the middle.` : `Wider in ${now.title}.`,
    light: weaker(lightOf(then.view.report.metrics.movement_heatmap.status), lightOf(now.view.report.metrics.movement_heatmap.status)),
  };
}

function workRow(then: Game, now: Game): GhostRow | null {
  const a = formatWorkRate(then.view.report.metrics.work_rate);
  const b = formatWorkRate(now.view.report.metrics.work_rate);
  if (!a || !b) return null;
  const va = then.view.report.metrics.work_rate.value ?? 0;
  const vb = now.view.report.metrics.work_rate.value ?? 0;
  const rel = Math.max(va, vb) > 0 ? Math.abs(vb - va) / Math.max(va, vb) : 0;
  const text = (d: typeof a) => `${d.qualifier ? `${d.qualifier} ` : ""}${d.value} m a minute`;
  return {
    id: "work",
    title: "Your work rate",
    then: text(a),
    now: text(b),
    verdict: rel < 0.15 ? "About the same in both games." : `Busier in ${vb > va ? now.title : then.title}.`,
    light: weaker(a.light, b.light),
  };
}

function seenRow(then: Game, now: Game): GhostRow {
  const seen = (g: Game) => seenOfWords(g.view.report.coverage.observed_s ?? g.view.analysis.observedS, g.duration).replace(" the ", " ");
  return { id: "seen", title: "How much the cameras saw of you", then: seen(then), now: seen(now), verdict: "More time in view means more to go on.", light: "soft" };
}

export function ghostRows(then: Game, now: Game): GhostRow[] {
  const side = ghostSide(then.view, now.view);
  const other: Side = side === "near" ? "far" : "near";
  // the other touchline only when both games have enough of it to say something
  const enough = seenOn(then.view, other).length >= 2 && seenOn(now.view, other).length >= 2;
  return [ballRow(then, now, side, "ball"), enough ? ballRow(then, now, other, "ball-other") : null, whereRow(then, now), workRow(then, now), seenRow(then, now)].filter(
    (r): r is GhostRow => r !== null,
  );
}
