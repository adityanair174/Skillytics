// Confidence becomes light.
//   available   -> "lit"  : full light, measured precision
//   directional -> "soft" : soft light, rounded "about" values, never ranked
//   withheld    -> "dark" : no number at all, only a plain-language reason
// Precision follows docs/product/post-game-analytics-v2.md ("Exact Per-Metric Gates").

import { matchNoun } from "./duration";
import type { MatchBundle, MetricKey, MetricPayload, PlayerReport, SpeedZones, Status, TeamId } from "./types";

export type Light = "lit" | "soft" | "dark";

export function lightOf(status: Status | undefined): Light {
  if (status === "available") return "lit";
  if (status === "directional") return "soft";
  return "dark";
}

export const LIGHT_LABEL: Record<Light, string> = {
  lit: "Verified",
  soft: "Estimated",
  dark: "Held back",
};

/**
 * Pictures that sum up a player's movement (heat, the fingerprint, the card's texture)
 * stand or fall with the movement map's gate: when it is held back, so are they.
 */
export function movementShown(report: PlayerReport): boolean {
  return lightOf(report.metrics.movement_heatmap.status) !== "dark";
}

export function roundTo(value: number, step: number): number {
  return Math.round(value / step) * step;
}

function usable(metric: MetricPayload | undefined): metric is MetricPayload & { value: number } {
  return (
    !!metric &&
    metric.status !== "withheld" &&
    typeof metric.value === "number" &&
    Number.isFinite(metric.value)
  );
}

function trimZero(value: number): string {
  return Number.isInteger(value) ? String(value) : value.toFixed(1);
}

export interface Display {
  value: string;
  unit: string;
  /** Short qualifier shown before the value, e.g. "about". Empty when measured. */
  qualifier: string;
  light: Light;
}

/** A formatted number in words, with its own unit: "about 2270 m", "2.27 km". Never assume metres. */
export function displayText(d: Display): string {
  return [d.qualifier, d.value, d.unit].filter(Boolean).join(" ");
}

export function formatDistance(metric: MetricPayload | undefined): Display | null {
  if (!usable(metric)) return null;
  const light = lightOf(metric.status);
  if (light === "soft") return { value: String(roundTo(metric.value, 10)), unit: "m", qualifier: "about", light };
  if (metric.value >= 1000) return { value: (roundTo(metric.value, 10) / 1000).toFixed(2), unit: "km", qualifier: "", light };
  return { value: String(Math.round(metric.value)), unit: "m", qualifier: "", light };
}

export function formatWorkRate(metric: MetricPayload | undefined): Display | null {
  if (!usable(metric)) return null;
  const light = lightOf(metric.status);
  const step = light === "soft" ? 5 : 1;
  return { value: String(roundTo(metric.value, step)), unit: "m/min", qualifier: light === "soft" ? "about" : "", light };
}

export function formatSpeed(metric: MetricPayload | undefined): (Display & { kmh: string }) | null {
  if (!usable(metric)) return null;
  const light = lightOf(metric.status);
  const mps = light === "soft" ? roundTo(metric.value, 0.5) : roundTo(metric.value, 0.1);
  const kmh = Math.round(mps * 3.6);
  return {
    value: light === "soft" ? trimZero(mps) : mps.toFixed(1),
    unit: "m/s",
    qualifier: light === "soft" ? "about" : "",
    light,
    kmh: `${light === "soft" ? "~" : ""}${kmh} km/h`,
  };
}

export function formatCount(metric: MetricPayload | undefined): Display | null {
  if (!usable(metric)) return null;
  return { value: String(Math.round(metric.value)), unit: "", qualifier: "", light: lightOf(metric.status) };
}

export interface ZoneShare {
  zone: "walk" | "jog" | "run" | "sprint";
  label: string;
  share: number; // 0..100, rounded for display
}

const ZONE_LABEL = { walk: "Walking", jog: "Jogging", run: "Running", sprint: "Sprinting" } as const;

export function formatZones(zones: SpeedZones | undefined): { shares: ZoneShare[]; light: Light } | null {
  if (!zones || zones.status === "withheld") return null;
  const raw = (["walk", "jog", "run", "sprint"] as const).map((zone) => ({ zone, m: zones[`${zone}_m`] ?? 0 }));
  const total = raw.reduce((sum, z) => sum + z.m, 0);
  if (!(total > 0)) return null;
  const light = lightOf(zones.status);
  const step = light === "soft" ? 5 : 1;
  return {
    light,
    shares: raw.map((z) => ({ zone: z.zone, label: ZONE_LABEL[z.zone], share: roundTo((100 * z.m) / total, step) })),
  };
}

// ---------------------------------------------------------------------------
// Plain-language reasons. Reason codes stay machine vocabulary; players read these.

const METRIC_NOUN: Partial<Record<MetricKey | "physical_efforts" | "sustained_speed", string>> = {
  movement_heatmap: "Your movement map",
  distance: "Distance",
  work_rate: "Work rate",
  sustained_top_speed: "Top speed",
  sustained_speed: "Top speed",
  speed_zones: "Your pace mix",
  accel_efforts: "Strong efforts",
  decel_efforts: "Strong efforts",
  physical_efforts: "Strong efforts",
};

const GATE_KEY: Partial<Record<MetricKey, string>> = {
  movement_heatmap: "movement_heatmap",
  distance: "distance",
  work_rate: "work_rate",
  sustained_top_speed: "sustained_speed",
  speed_zones: "speed_zones",
  accel_efforts: "physical_efforts",
  decel_efforts: "physical_efforts",
};

export interface CoverageWait {
  key: MetricKey;
  label: string;
  /** the share of the match (0-100) the cameras must see the player for before it shows */
  gate: number;
}

const MOVEMENT_FIGURES: { key: MetricKey; label: string }[] = [
  { key: "sustained_top_speed", label: "Top speed" },
  { key: "work_rate", label: "Work rate" },
  { key: "distance", label: "Ground covered" },
  { key: "accel_efforts", label: "Strong efforts" },
];

/**
 * The movement figures held back only because the cameras didn't see enough of the player, each with the
 * coverage it needs. One held back for any other reason (a speed cap, unchecked pitch measurements) is left
 * out: it keeps its own reason. `shown` says which figures the screen could draw.
 */
export function coverageWaits(report: PlayerReport, bundle: MatchBundle, shown: Partial<Record<MetricKey, boolean>>): CoverageWait[] {
  if (report.coverage.pct == null) return [];
  const gates = bundle.trust.coverage_gates_pct ?? {};
  return MOVEMENT_FIGURES.flatMap(({ key, label }) => {
    const gate = gates[GATE_KEY[key] ?? ""];
    const codes = report.metrics[key]?.reason_codes ?? [];
    return !shown[key] && gate != null && codes.includes("coverage_below_minimum") ? [{ key, label, gate }] : [];
  });
}

const TEAM_REASONS: Partial<Record<MetricKey, string>> = {
  touches:
    "We could follow the ball most of the time, but not tell clearly enough who touched it. Touches stay dark until we can.",
  possession_time: "Your own time on the ball needs us to know who touched it, so it stays dark for now.",
  passing:
    "We can see the ball move between teammates, but not yet reliably in every match. Passes stay dark until they match what people count by hand.",
  tackles:
    "A tackle is the ball changing team where it barely moved. We can't yet tell reliably enough who won it, so tackles stay dark.",
};

export function withheldReason(key: MetricKey, report: PlayerReport, bundle: MatchBundle): string {
  const metric = report.metrics[key];
  const codes = metric?.reason_codes ?? [];
  const noun = METRIC_NOUN[key] ?? "This";
  const coverage = report.coverage.pct;
  const gateKey = GATE_KEY[key];
  const gate = gateKey ? bundle.trust.coverage_gates_pct[gateKey] : undefined;

  if (codes.includes("coverage_below_minimum") && coverage != null && gate != null) {
    const verb = noun.endsWith("s") ? "need" : "needs";
    return `We saw you for ${Math.round(coverage)}% of the ${matchNoun(bundle.match.duration_s)}. ${noun} ${verb} ${Math.round(gate)}% before we show it, so we never under-count you.`;
  }
  if (codes.includes("player_speed_cap_hit")) {
    return "Your top speed hit our reliability cap, so we're not showing a number we can't stand behind.";
  }
  if (codes.includes("sustained_windows_insufficient")) {
    return "We didn't see enough unbroken running to trust a top speed.";
  }
  if (codes.includes("identity_not_tag_anchored")) {
    return "Top speed is one moment, and we can't yet be sure that moment was you, so it stays dark until your tags confirm it.";
  }
  if (TEAM_REASONS[key]) return TEAM_REASONS[key] as string;
  if (codes.includes("calibration_accuracy_unvalidated")) {
    return "The pitch measurements for this match haven't been independently checked yet, so distances and speeds stay dark.";
  }
  if (metric?.user_message) return metric.user_message.replace(/this player was/gi, "you were");
  return "We're not confident enough in this one yet, so we're keeping it dark.";
}

/**
 * Who had more of the ball, for one team's player. The report decides what may be said: the call alone, or the
 * call with each team's share once the shares pass their own check (never ranked, always "about").
 */
export function possessionLine(bundle: MatchBundle, team: TeamId): { light: Light; title: string; body: string } | null {
  const possession = bundle.possession;
  if (!possession || possession.status === "withheld" || !possession.call) return null;
  const light = lightOf(possession.status);
  const other: TeamId = team === "team_a" ? "team_b" : "team_a";
  const share = possession.share?.[team];
  if (share != null && possession.call !== "even") {
    const step = light === "soft" ? 5 : 1;
    return {
      light,
      title: `Your team had ${light === "soft" ? "about " : ""}${roundTo(share, step)}% of the ball`,
      body: "From the touches we saw, while the ball was in play.",
    };
  }
  const title =
    possession.call === "even"
      ? "The ball was shared about evenly"
      : possession.call === team
        ? "Your team had more of the ball"
        : `${bundle.teams[other].name} had more of the ball`;
  return {
    light,
    title,
    body: "From the touches we saw. Who had more, not by how much, until our numbers match what people count by hand.",
  };
}

export interface TeamTouches {
  light: Light;
  /** your team first */
  rows: { team: TeamId; label: string; value: string }[];
  note: string;
}

/**
 * Each team's touches, for one team's player, as the report allows them: an estimate is rounded (to 10 from 100
 * touches up, to 5 below) and always "about"; withheld, absent, or too few to round to anything says nothing.
 */
export function teamTouchesLine(bundle: MatchBundle, team: TeamId): TeamTouches | null {
  const stat = bundle.team_ball?.touches;
  const light = lightOf(stat?.status);
  if (!stat || light === "dark") return null;
  const other: TeamId = team === "team_a" ? "team_b" : "team_a";
  const yours = stat.teams?.[team];
  const theirs = stat.teams?.[other];
  if (typeof yours !== "number" || typeof theirs !== "number") return null;
  const soft = light === "soft";
  const step = Math.max(yours, theirs) >= 100 ? 10 : 5;
  const shown = (n: number) => (soft ? roundTo(n, step) : Math.round(n));
  if (shown(yours) === 0 && shown(theirs) === 0) return null;
  const value = (n: number) => `${soft ? "about " : ""}${shown(n)} touches`;
  return {
    light,
    rows: [
      { team, label: "Your team", value: value(yours) },
      { team: other, label: bundle.teams[other].name, value: value(theirs) },
    ],
    note:
      bundle.trust.eligibility.team_touches?.explanation ??
      (soft ? "Each team's total comes from the touches we detected: an estimate, not an exact count." : "Each team's total comes from the touches we detected."),
  };
}

export type BallKey = "touches" | "passing" | "tackles";

export interface BallRow {
  key: BallKey;
  label: string;
  light: Light;
  /** null while the report holds it back */
  value: string | null;
}

/**
 * Your own ball numbers: a slot each, dark until the report lights it (each has its own check). Estimated counts are
 * rounded and said with "about", like every other estimate.
 */
export function onTheBall(report: PlayerReport): BallRow[] {
  const m = report.metrics;
  const about = (light: Light, n: number) => (light === "soft" ? `about ${roundTo(n, 5)}` : String(Math.round(n)));
  const touches = usable(m.touches) ? about(lightOf(m.touches.status), m.touches.value) : null;
  const pass = m.passing;
  const passLight = lightOf(pass?.status);
  const passes =
    passLight !== "dark" && pass.attempts != null && pass.completed != null
      ? `${about(passLight, pass.completed)} of ${about(passLight, pass.attempts)} completed`
      : null;
  const tackle = m.tackles;
  const tackleLight = lightOf(tackle?.status);
  const tackles = tackleLight !== "dark" && tackle?.won != null ? `${about(tackleLight, tackle.won)} won` : null;
  return [
    { key: "touches", label: "Touches", light: touches ? lightOf(m.touches.status) : "dark", value: touches },
    { key: "passing", label: "Passes", light: passes ? passLight : "dark", value: passes },
    { key: "tackles", label: "Tackles", light: tackles ? tackleLight : "dark", value: tackles },
  ];
}

export type StripKind = "yours" | "theirs" | "even" | "none";

export interface StripSegment {
  start_s: number;
  end_s: number;
  kind: StripKind;
  /** the kit colour of the team that had more, when known */
  kit: "red" | "blue" | null;
}

/**
 * Who had more of the ball, 5 minutes at a time, from one team's side; null when the report has no such call, or
 * when the match is a single stretch (a short sample): then the ball card's one call says it all.
 */
export function possessionStrip(bundle: MatchBundle, team: TeamId): StripSegment[] | null {
  const possession = bundle.possession;
  const segments = possession?.segments ?? [];
  if (!possession || possession.status === "withheld" || segments.length < 2 || !segments.some((s) => s.call)) return null;
  return segments.map((s) => ({
    start_s: s.start_s,
    end_s: s.end_s,
    kind: s.call == null ? "none" : s.call === "even" ? "even" : s.call === team ? "yours" : "theirs",
    kit: s.call && s.call !== "even" ? bundle.teams[s.call].kit : null,
  }));
}

/** One-line trust state for the whole report, derived from metric statuses (spec §1). */
export function overallLine(statuses: Status[]): { light: Light; title: string; body: string } {
  if (statuses.length && statuses.every((s) => s === "available")) {
    return { light: "lit", title: "Verified match report", body: "Every number here passed our checks." };
  }
  if (statuses.some((s) => s !== "withheld")) {
    return {
      light: "soft",
      title: "Estimated patterns",
      body: "Your movement is lit softly. A few things stay dark until we're sure.",
    };
  }
  return { light: "dark", title: "This report needs review", body: "We couldn't stand behind anything yet." };
}

export function personalStatuses(report: PlayerReport): Status[] {
  return Object.values(report.metrics).map((m) => m.status);
}

export function formatClock(seconds: number, tenths = false): string {
  const s = Math.max(0, seconds);
  const m = Math.floor(s / 60);
  const rest = s - m * 60;
  const whole = Math.floor(rest);
  const base = `${m}:${String(whole).padStart(2, "0")}`;
  return tenths ? `${base}.${Math.floor((rest - whole) * 10)}` : base;
}

export function numberWord(n: number): string {
  const words = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"];
  return words[n] ?? String(n);
}

export function timesWord(n: number): string {
  if (n === 1) return "once";
  if (n === 2) return "twice";
  return `${numberWord(n)} times`;
}
