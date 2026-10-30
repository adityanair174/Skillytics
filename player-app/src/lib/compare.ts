import { type Light, type ZoneShare, formatSpeed, formatWorkRate, formatZones, lightOf, movementShown, roundTo } from "../data/trust";
import type { SpeedZones } from "../data/types";
import type { Game } from "./ghost";

// You vs you, number by number: each figure on My Game next to the same figure from
// another of your matches. Only ever yourself: another player's numbers mostly measure
// their age, size, position and camera time, and estimates are never ranked. The rules
// are Ghost's: each match passes its own gates, a difference only counts when it is at
// least 15% and bigger than the display rounding, and the words describe two games,
// never progress (no training happened between them).

export const MIN_DIFFERENCE = 0.15;

export interface Pair {
  /** as displayed: km/h, m/min or % */
  now: number;
  then: number;
  same: boolean;
  verdict: string;
  light: Light;
}

export interface PaceCompare {
  then: ZoneShare[];
  same: boolean;
  verdict: string;
  light: Light;
}

export interface SelfCompare {
  title: string;
  speed: Pair | null;
  work: Pair | null;
  pace: PaceCompare | null;
  where: Pair | null;
}

const weaker = (a: Light, b: Light): Light => (a === "dark" || b === "dark" ? "dark" : a === "soft" || b === "soft" ? "soft" : "lit");
const relative = (a: number, b: number) => (Math.max(a, b) > 0 ? Math.abs(a - b) / Math.max(a, b) : 0);

/** km/h exactly as formatSpeed shows it: the rounded m/s, converted. */
export const kmhShown = (mps: string) => Math.round(Number(mps) * 3.6);

function speedPair(then: Game, now: Game): Pair | null {
  const a = formatSpeed(then.view.report.metrics.sustained_top_speed);
  const b = formatSpeed(now.view.report.metrics.sustained_top_speed);
  const va = then.view.report.metrics.sustained_top_speed.value;
  const vb = now.view.report.metrics.sustained_top_speed.value;
  if (!a || !b || typeof va !== "number" || typeof vb !== "number") return null;
  const same = a.value === b.value || relative(va, vb) < MIN_DIFFERENCE;
  return {
    now: kmhShown(b.value),
    then: kmhShown(a.value),
    same,
    verdict: same ? `About as quick as in ${then.title}` : `Quicker in ${vb > va ? now.title : then.title}`,
    light: weaker(a.light, b.light),
  };
}

function workPair(then: Game, now: Game): Pair | null {
  const a = formatWorkRate(then.view.report.metrics.work_rate);
  const b = formatWorkRate(now.view.report.metrics.work_rate);
  const va = then.view.report.metrics.work_rate.value;
  const vb = now.view.report.metrics.work_rate.value;
  if (!a || !b || typeof va !== "number" || typeof vb !== "number") return null;
  const same = a.value === b.value || relative(va, vb) < MIN_DIFFERENCE;
  return {
    now: Number(b.value),
    then: Number(a.value),
    same,
    verdict: same ? `About the same as ${then.title}` : `Busier in ${vb > va ? now.title : then.title}`,
    light: weaker(a.light, b.light),
  };
}

/** Share of the ground covered at a run or faster, from the unrounded metres. */
function fastShare(zones: SpeedZones): number {
  const total = (zones.walk_m ?? 0) + (zones.jog_m ?? 0) + (zones.run_m ?? 0) + (zones.sprint_m ?? 0);
  return total > 0 ? ((zones.run_m ?? 0) + (zones.sprint_m ?? 0)) / total : 0;
}

function pacePair(then: Game, now: Game): PaceCompare | null {
  const za = then.view.report.metrics.speed_zones;
  const zb = now.view.report.metrics.speed_zones;
  const a = formatZones(za);
  const b = formatZones(zb);
  if (!a || !b) return null;
  const fa = fastShare(za);
  const fb = fastShare(zb);
  // the shares are shown to the nearest 5% when estimated, so smaller gaps aren't real
  const step = a.light === "lit" && b.light === "lit" ? 1 : 5;
  const same = Math.abs(fb - fa) * 100 < step || relative(fa, fb) < MIN_DIFFERENCE;
  return {
    then: a.shares,
    same,
    verdict: same ? `A similar mix to ${then.title}` : `More running in ${fb > fa ? now.title : then.title}`,
    light: weaker(a.light, b.light),
  };
}

function wherePair(then: Game, now: Game): Pair | null {
  if (!movementShown(then.view.report) || !movementShown(now.view.report)) return null;
  const a = then.view.analysis.bands.centre;
  const b = now.view.analysis.bands.centre;
  const diff = b - a;
  const same = Math.abs(diff) < MIN_DIFFERENCE;
  return {
    now: roundTo(b * 100, 5),
    then: roundTo(a * 100, 5),
    same,
    verdict: same ? `Much the same as ${then.title}` : diff > 0 ? `More through the middle than in ${then.title}` : `Wider than in ${then.title}`,
    light: weaker(lightOf(then.view.report.metrics.movement_heatmap.status), lightOf(now.view.report.metrics.movement_heatmap.status)),
  };
}

export function compareWithYourself(then: Game, now: Game): SelfCompare {
  return {
    title: then.title,
    speed: speedPair(then, now),
    work: workPair(then, now),
    pace: pacePair(then, now),
    where: wherePair(then, now),
  };
}

/** The match to compare with: your latest match before this one. Later matches are Proof's, not this page's. */
export function compareTarget<T extends { order: number }>(before: T[]): T | null {
  return before.length ? before.reduce((a, b) => (b.order > a.order ? b : a)) : null;
}

