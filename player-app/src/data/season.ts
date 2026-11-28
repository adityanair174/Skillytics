import { roundTo } from "./trust";
import type { MetricPayload, PlayerReport, SpeedZones } from "./types";

// Your season: every match you've found yourself in, read the same way, and your personal bests
// across them. Only real numbers: one held back in a match leaves that match's point empty and
// can't be a best. Bests are yours alone, never anyone else's. A first match sets "first marks",
// not bests, and a new best has to beat the old one by more than rounding: estimates that read the
// same ("~23 km/h" twice) aren't a new best.

export interface SeasonMatch {
  id: string;
  title: string;
  /** the order they were played */
  order: number;
  report: PlayerReport;
}

export type SeasonMetric = "work_rate" | "sustained_top_speed" | "distance";

export interface MetricSpec {
  key: SeasonMetric;
  label: string;
  unit: (v: number) => string;
  /** the rounded figure as the app shows it: "~95" */
  shown: (v: number) => string;
}

const km = (m: number) => m >= 1000;

export const SEASON_METRICS: MetricSpec[] = [
  { key: "work_rate", label: "Work rate", unit: () => "m/min", shown: (v) => `~${roundTo(v, 5)}` },
  // the same rounding as everywhere else a top speed shows (trust.formatSpeed): to half a metre a second, then km/h
  { key: "sustained_top_speed", label: "Top speed", unit: () => "km/h", shown: (v) => `~${Math.round(roundTo(v, 0.5) * 3.6)}` },
  { key: "distance", label: "Ground covered", unit: (v) => (km(v) ? "km" : "m"), shown: (v) => (km(v) ? `~${(roundTo(v, 100) / 1000).toFixed(1)}` : `~${roundTo(v, 10)}`) },
];

export const specOf = (key: SeasonMetric): MetricSpec => SEASON_METRICS.find((s) => s.key === key)!;

/** A number from a report, or null where it's held back. */
export function shownValue(metric: MetricPayload | undefined): number | null {
  return metric && metric.status !== "withheld" && typeof metric.value === "number" && Number.isFinite(metric.value) ? metric.value : null;
}

/** Metres at sprint pace, or null where the pace mix is held back. */
export function sprintMetres(zones: SpeedZones | undefined): number | null {
  return zones && zones.status !== "withheld" && typeof zones.sprint_m === "number" && Number.isFinite(zones.sprint_m) ? zones.sprint_m : null;
}

export interface SeasonPoint {
  id: string;
  title: string;
  value: number | null;
}

/** One point per match, in the order they were played; null where that match's number is held back. */
export function seasonLine(matches: SeasonMatch[], key: SeasonMetric): SeasonPoint[] {
  return [...matches]
    .sort((a, b) => a.order - b.order)
    .map((m) => ({ id: m.id, title: m.title, value: shownValue(m.report.metrics[key]) }));
}

export type BestKey = "fastest" | "work" | "ground" | "sprint";

export interface Best {
  key: BestKey;
  label: string;
  value: string;
  unit: string;
  matchId: string;
  matchTitle: string;
  /** first: only one match has it so far; new: the latest match set it; standing: an earlier match holds it */
  status: "first" | "new" | "standing";
}

const BESTS: { key: BestKey; label: string; read: (r: PlayerReport) => number | null; shown: (v: number) => string; unit: (v: number) => string }[] = [
  { key: "fastest", label: "Fastest", read: (r) => shownValue(r.metrics.sustained_top_speed), shown: specOf("sustained_top_speed").shown, unit: specOf("sustained_top_speed").unit },
  { key: "work", label: "Hardest-working", read: (r) => shownValue(r.metrics.work_rate), shown: specOf("work_rate").shown, unit: specOf("work_rate").unit },
  { key: "ground", label: "Most ground", read: (r) => shownValue(r.metrics.distance), shown: specOf("distance").shown, unit: specOf("distance").unit },
  { key: "sprint", label: "Most sprinting", read: (r) => sprintMetres(r.metrics.speed_zones), shown: (v) => `~${roundTo(v, 10)}`, unit: () => "m" },
];

/** Below this a "best" isn't one: no sprinting at all, say (metres for sprinting, else just above zero). */
const FLOOR: Record<BestKey, number> = { fastest: 0, work: 0, ground: 0, sprint: 10 };

/** Your best of each, across your season. A best needs at least one match where it isn't held back, and something to show. */
export function personalBests(matches: SeasonMatch[]): Best[] {
  const played = [...matches].sort((a, b) => a.order - b.order);
  const out: Best[] = [];
  for (const spec of BESTS) {
    const values = played
      .map((m) => ({ m, v: spec.read(m.report) }))
      .filter((x): x is { m: SeasonMatch; v: number } => x.v !== null && x.v > FLOOR[spec.key]);
    if (!values.length) continue;
    // the earliest holder keeps a best that a later match only matched, as the app rounds it
    let best = values[0];
    for (const x of values.slice(1)) if (x.v > best.v && spec.shown(x.v) !== spec.shown(best.v)) best = x;
    const latest = values[values.length - 1];
    const status: Best["status"] = values.length === 1 ? "first" : best.m.id === latest.m.id ? "new" : "standing";
    out.push({ key: spec.key, label: spec.label, value: spec.shown(best.v), unit: spec.unit(best.v), matchId: best.m.id, matchTitle: best.m.title, status });
  }
  return out;
}

export interface SeasonTotals {
  matches: number;
  /** minutes the cameras had you, across the season */
  minutes: number;
  /** ground covered across the matches where it shows, and in how many of them */
  ground: { metres: number; matches: number } | null;
}

export function seasonTotals(matches: SeasonMatch[]): SeasonTotals {
  const seconds = matches.reduce((sum, m) => sum + (m.report.coverage.observed_s ?? 0), 0);
  const shown = matches.map((m) => shownValue(m.report.metrics.distance)).filter((v): v is number => v !== null);
  return {
    matches: matches.length,
    minutes: Math.round(seconds / 60),
    ground: shown.length ? { metres: shown.reduce((a, b) => a + b, 0), matches: shown.length } : null,
  };
}
