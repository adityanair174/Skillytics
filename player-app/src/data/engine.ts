import { halfWords, isWholeMatch } from "./duration";
import type { EdgeId } from "./edge";
import type { PlayerView } from "./match";
import type { Frame } from "./story";
import { type Light, formatClock, formatDistance, formatSpeed, formatWorkRate, lightOf, movementShown, roundTo } from "./trust";

// Your engine: the one thing your running adds up to, in a line, before any number. In order of
// what's worth knowing: did you fade or finish strong (first half of a whole match against the
// last), when was your busiest spell (on a short clip, or when it's your focus; over a whole
// match everyone's busiest fifteen seconds is far above their usual, so it says little), and
// otherwise the shape of your pace. Directional like everything else: "about", never a grade.

/** The insight contract's 15%: smaller differences aren't called. */
const MIN_DIFFERENCE = 0.15;
/** A half needs the cameras on you for this share of it before it's compared. */
const MIN_HALF_SEEN = 0.3;

export type EngineKind = "faded" | "finished" | "busiest" | "rhythm" | "held";

export interface EngineRead {
  kind: EngineKind;
  lead: string;
  lit: string;
  sub: string;
  /** the focus this line is about, when it is one */
  focus: EdgeId | null;
  /** first- and last-half pace (m/s while seen), for the chart's two levels */
  levels: { first: number; last: number } | null;
  /** your busiest fifteen seconds, for the chart's mark */
  busiest: { start: number; end: number } | null;
  light: Light;
}

export function engineRead(view: PlayerView, duration: number, frames: Frame[]): EngineRead {
  const { report, analysis, edge } = view;
  const light = lightOf(report.metrics.work_rate.status);
  const b = analysis.busiest;
  const busiest = b ? { start: b.start, end: b.end } : null;

  if (!movementShown(report) || light === "dark") {
    const pct = roundTo(report.coverage.pct ?? 0, 5);
    return {
      kind: "held",
      lead: "Your engine",
      lit: "is held back for now.",
      sub: `We saw you for about ${pct}% of the match, not enough to read your running. A few taps, and the next version of this match follows you.`,
      focus: "help-cameras",
      levels: null,
      busiest: null,
      light: "dark",
    };
  }

  const h = analysis.halves;
  // halves only mean something over a whole match: forty-five seconds either side of a clip is noise
  const comparable = !!h && isWholeMatch(duration) && h.firstSeen >= MIN_HALF_SEEN && h.secondSeen >= MIN_HALF_SEEN && h.firstRate > 0 && h.secondRate > 0;
  if (h && comparable) {
    const diff = (h.secondRate - h.firstRate) / Math.min(h.firstRate, h.secondRate);
    if (Math.abs(diff) >= MIN_DIFFERENCE) {
      const kept = roundTo((100 * h.secondRate) / h.firstRate, 5);
      const sub = `In the ${halfWords(duration, "last")} you covered about ${kept}% of the ground a minute you did in the ${halfWords(duration, "first")}.`;
      const levels = { first: h.firstRate, last: h.secondRate };
      return diff < 0
        ? { kind: "faded", lead: "You started quicker", lit: "than you finished.", sub, focus: "finish-strong", levels, busiest, light }
        : { kind: "finished", lead: "You finished stronger", lit: "than you started.", sub, focus: null, levels, busiest, light };
    }
  }

  if (b && b.typical > 0 && b.rate >= b.typical * 1.4 && (!isWholeMatch(duration) || edge.id === "busy-fifteen")) {
    return {
      kind: "busiest",
      lead: `Your busiest spell came at ${formatClock(b.start)},`,
      lit: b.rate >= b.typical * 1.8 ? "at close to twice your usual pace." : "well above your usual pace.",
      sub: "Fifteen seconds you can find again, on purpose.",
      focus: "busy-fifteen",
      levels: null,
      busiest,
      light,
    };
  }

  const rhythm = frames.find((f) => f.kind === "rhythm");
  return {
    kind: "rhythm",
    lead: rhythm?.lead ?? "Your pace,",
    lit: rhythm?.lit ?? "as the cameras saw it.",
    sub: comparable ? "No big change from the start of the match to the end." : "Your pace across the match, as the cameras saw it.",
    focus: null,
    levels: null,
    busiest,
    light,
  };
}

export interface EngineFigure {
  label: string;
  /** "~2.3", or null while it's held back */
  value: string | null;
  unit: string;
}

/** The three numbers under the line: ground covered, work rate, top speed; each null while held back. */
export function engineFigures(view: PlayerView): EngineFigure[] {
  const m = view.report.metrics;
  const distance = formatDistance(m.distance);
  const metres = typeof m.distance.value === "number" ? m.distance.value : null;
  const rate = formatWorkRate(m.work_rate);
  const speed = formatSpeed(m.sustained_top_speed);
  const ground: EngineFigure =
    distance && metres !== null
      ? metres >= 1000
        ? { label: "Ground covered", value: `~${(roundTo(metres, 100) / 1000).toFixed(1)}`, unit: "km" }
        : { label: "Ground covered", value: `~${roundTo(metres, 10)}`, unit: "m" }
      : { label: "Ground covered", value: null, unit: "" };
  return [
    ground,
    { label: "Work rate", value: rate ? `~${rate.value}` : null, unit: rate ? "m/min" : "" },
    { label: "Top speed", value: speed ? `~${speed.kmh.replace(/[^\d.]/g, "")}` : null, unit: speed ? "km/h" : "" },
  ];
}
