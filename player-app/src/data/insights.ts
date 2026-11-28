// Deterministic findings + one action, following the insight contract in
// docs/product/post-game-analytics-v2.md:
//   * a finding is never built from a withheld metric family (status propagation)
//   * a comparison needs a >= 15% difference
//   * a spatial behaviour needs >= 2 separate review windows
//   * at most one finding per metric family, at most three findings
//   * directional findings use "pattern to review" / "appears" language and never assert causality
//   * behaviour, never character (the action itself lives in edge.ts)

import { type Band, type PlayerAnalysis, type Span, type Third, bandSpan, thirdSpan } from "./analysis";
import type { BallPattern } from "./game";
import { type Light, formatClock, formatZones, lightOf, numberWord, roundTo, timesWord } from "./trust";
import type { Field, PlayerReport } from "./types";
import { halfWords, matchNoun } from "./duration";

export type Overlay =
  | { kind: "band"; axis: "y" | "x"; from: number; to: number }
  | { kind: "bands"; axis: "y" | "x"; ranges: [number, number][] }
  | { kind: "window"; span: Span }
  | { kind: "pace" }
  | { kind: "none" };

export interface Evidence extends Span {
  label: string;
}

export interface Finding {
  id: string;
  family: "ball" | "space" | "intensity" | "tempo" | "pace";
  tag: string;
  title: string;
  body: string;
  light: Light;
  evidence: Evidence[];
  overlay: Overlay;
}


const MIN_DIFFERENCE = 0.15;
const DOMINANT_SHARE = 0.5;

const BAND_TITLE: Record<Band, string> = {
  far: "The far side was your side.",
  centre: "You lived through the middle.",
  near: "You played on the near side.",
};
const BAND_PLACE: Record<Band, string> = {
  far: "on the far third of the pitch",
  centre: "through the middle of the pitch",
  near: "on the near third, closest to the cameras",
};
const THIRD_TITLE: Record<Third, string> = {
  left: "Your game stayed at the left end.",
  middle: "You held the middle third.",
  right: "Your game stayed at the right end.",
};
const THIRD_PLACE: Record<Third, string> = {
  left: "in the left third (as the cameras see it)",
  middle: "in the middle third",
  right: "in the right third (as the cameras see it)",
};

function tagFor(light: Light): string {
  return light === "lit" ? "What we measured" : "Pattern to review";
}

function windowLabel(span: Span): string {
  return `${formatClock(span.start)}–${formatClock(span.end)}`;
}

function pct(share: number): number {
  return roundTo(share * 100, 5);
}

function dominant<K extends string>(shares: Record<K, number>): [K, number] {
  return (Object.entries(shares) as [K, number][]).reduce((a, b) => (b[1] > a[1] ? b : a));
}

const MAX_CLIP_S = 12;

/** Review clips stay short: the middle of a long stretch is the part worth watching. */
function clip(span: Span): Span {
  if (span.end - span.start <= MAX_CLIP_S) return span;
  const mid = (span.start + span.end) / 2;
  return { start: Math.round(mid - MAX_CLIP_S / 2), end: Math.round(mid + MAX_CLIP_S / 2) };
}

const THIRD_TAIL: Record<Third, string> = {
  left: ", mostly toward the left end",
  middle: ", mostly around halfway",
  right: ", mostly toward the right end",
};

function spaceFinding(report: PlayerReport, a: PlayerAnalysis, field: Field): Finding | null {
  const light = lightOf(report.metrics.movement_heatmap.status);
  if (light === "dark") return null;
  const [band, bandShare] = dominant(a.bands);
  const bandRuns = a.bandRuns[band] ?? [];
  if (bandShare >= DOMINANT_SHARE && bandRuns.length >= 2) {
    const [from, to] = bandSpan(band, field);
    const [third, thirdShare] = dominant(a.thirds);
    const tail = thirdShare >= DOMINANT_SHARE ? THIRD_TAIL[third] : "";
    return {
      id: `space-${band}`,
      family: "space",
      tag: tagFor(light),
      title: BAND_TITLE[band],
      body: `About ${pct(bandShare)}% of the moments we saw you appear ${BAND_PLACE[band]}${tail}. Worth a look before you change anything.`,
      light,
      evidence: bandRuns.slice(0, 2).map((span, i) => {
        const c = clip(span);
        return { ...c, label: `Moment ${i + 1} · ${windowLabel(c)}` };
      }),
      overlay: { kind: "band", axis: "y", from, to },
    };
  }
  const [third, thirdShare] = dominant(a.thirds);
  const thirdRuns = a.thirdRuns[third] ?? [];
  if (thirdShare >= DOMINANT_SHARE && thirdRuns.length >= 2) {
    const [from, to] = thirdSpan(third, field);
    return {
      id: `space-${third}`,
      family: "space",
      tag: tagFor(light),
      title: THIRD_TITLE[third],
      body: `About ${pct(thirdShare)}% of the moments we saw you appear ${THIRD_PLACE[third]}. A pattern to review, not a position you're stuck with.`,
      light,
      evidence: thirdRuns.slice(0, 2).map((span, i) => {
        const c = clip(span);
        return { ...c, label: `Moment ${i + 1} · ${windowLabel(c)}` };
      }),
      overlay: { kind: "band", axis: "x", from, to },
    };
  }
  return null;
}

const TOUCHLINE = { far: "far touchline", near: "near touchline" } as const;
const cap = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);

/** Ball position as context only (user-approved): where the player went while the ball sat
 *  near a touchline. Never counts or attributes touches. */
function ballFinding(report: PlayerReport, pattern: BallPattern | null, field: Field): Finding | null {
  const light = lightOf(report.metrics.movement_heatmap.status);
  if (light === "dark" || !pattern || pattern.spells.length < 2) return null;
  const evidence = pattern.spells.slice(0, 3).map((spell) => {
    const c = clip(spell);
    return { ...c, label: `Ball ${spell.side} · ${windowLabel(c)}` };
  });
  const source = "Estimated from ball and player positions.";
  if (pattern.kind === "followed-both") {
    return {
      id: "ball-followed-both",
      family: "ball",
      tag: tagFor(light),
      title: "Wherever the ball went, you went with it.",
      body: `Each of the ${numberWord(pattern.spells.length)} times we saw the ball go to a touchline, you appear to have followed it there. ${source}`,
      light,
      evidence,
      overlay: { kind: "bands", axis: "y", ranges: [bandSpan("far", field), bandSpan("near", field)] },
    };
  }
  const [from, to] = bandSpan(pattern.side as Band, field);
  const times = cap(timesWord(pattern.spells.length));
  if (pattern.kind === "contrast") {
    const otherSide = pattern.side === "near" ? "far" : "near";
    return {
      id: `ball-contrast-${pattern.side}`,
      family: "ball",
      tag: tagFor(light),
      title: `Ball ${otherSide}, you followed. Ball ${pattern.side}, you stayed central.`,
      body: `${cap(timesWord(pattern.other.length))} the ball went to the ${TOUCHLINE[otherSide]} and you appear to have gone with it. ${times} it came to the ${TOUCHLINE[pattern.side]} and you stayed in the middle. ${source}`,
      light,
      evidence,
      overlay: { kind: "band", axis: "y", from, to },
    };
  }
  return {
    id: `ball-stayed-${pattern.side}`,
    family: "ball",
    tag: tagFor(light),
    title: `When the ball went to the ${TOUCHLINE[pattern.side]}, you stayed in the middle.`,
    body: `${times} the ball sat near the ${TOUCHLINE[pattern.side]} and you appear to have held the middle each time. ${source}`,
    light,
    evidence,
    overlay: { kind: "band", axis: "y", from, to },
  };
}

function intensityFinding(report: PlayerReport, a: PlayerAnalysis, duration: number): Finding | null {
  const light = lightOf(report.metrics.work_rate.status);
  if (light === "dark" || !a.busiest) return null;
  const { busiest } = a;
  if (!(busiest.typical > 0) || busiest.rate < busiest.typical * (1 + MIN_DIFFERENCE)) return null;
  const span = { start: busiest.start, end: busiest.end };
  const lift = busiest.rate / busiest.typical >= 1.8 ? "at close to twice" : "noticeably faster than";
  return {
    id: "intensity-busiest",
    family: "intensity",
    tag: tagFor(light),
    title: `Your busiest spell: ${windowLabel(span)}.`,
    body: `For those fifteen seconds you appear to have covered ground ${lift} your usual pace in this ${matchNoun(duration)}.`,
    light,
    evidence: [{ ...span, label: `Busiest spell · ${windowLabel(span)}` }],
    overlay: { kind: "window", span },
  };
}

/** First vs last part of the match, when they differ by at least 15%. Exported for the focus, which reads it even when another pace finding was chosen. */
export function tempoFinding(report: PlayerReport, a: PlayerAnalysis, duration: number): Finding | null {
  const light = lightOf(report.metrics.work_rate.status);
  if (light === "dark" || !a.halves) return null;
  const { firstRate, secondRate, firstSeen, secondSeen } = a.halves;
  if (firstSeen < 0.3 || secondSeen < 0.3 || !(firstRate > 0) || !(secondRate > 0)) return null;
  const diff = (secondRate - firstRate) / Math.min(firstRate, secondRate);
  if (Math.abs(diff) < MIN_DIFFERENCE) return null;
  const half = duration / 2;
  const later = diff > 0;
  const span = later ? { start: half, end: duration } : { start: 0, end: half };
  return {
    id: later ? "tempo-later" : "tempo-earlier",
    family: "tempo",
    tag: tagFor(light),
    title: later ? "You finished stronger." : "You started quicker.",
    body: `For every second we saw you, you appear to have covered more ground in the ${halfWords(duration, later ? "last" : "first")} than in the ${later ? "first" : "last"}.`,
    light,
    evidence: [{ ...span, label: cap(halfWords(duration, later ? "last" : "first")) }],
    overlay: { kind: "window", span },
  };
}

function paceFinding(report: PlayerReport, a: PlayerAnalysis, hz: number): Finding | null {
  const zones = formatZones(report.metrics.speed_zones);
  if (!zones || zones.light === "dark") return null;
  const top = zones.shares.reduce((x, y) => (y.share > x.share ? y : x));
  if (top.share < DOMINANT_SHARE * 100) return null;
  const range: Record<string, [number, number]> = { walk: [0, 2], jog: [2, 4], run: [4, 6], sprint: [6, 99] };
  const [lo, hi] = range[top.zone];
  const spans: Span[] = [];
  let start = -1;
  for (let i = 0; i <= a.speed.length; i++) {
    const v = a.speed[i];
    const inside = i < a.speed.length && v >= lo && v < hi;
    if (inside && start < 0) start = i;
    if (!inside && start >= 0) {
      if ((i - start) / hz >= 2) spans.push({ start: start / hz, end: i / hz });
      start = -1;
    }
  }
  spans.sort((x, y) => y.end - y.start - (x.end - x.start));
  const faster = zones.shares.filter((s) => s.zone === "run" || s.zone === "sprint").reduce((sum, s) => sum + s.share, 0);
  return {
    id: `pace-${top.zone}`,
    family: "pace",
    tag: tagFor(zones.light),
    title: `Most of your ground came at a ${top.zone}.`,
    body: `About ${top.share}% of the distance we tracked was ${top.label.toLowerCase()} pace${faster > 0 ? `, and about ${faster}% was running or faster` : ""}. Estimated from positions, so read it as a shape, not a score.`,
    light: zones.light,
    evidence: spans.slice(0, 2).map((span, i) => {
      const c = clip(span);
      return { ...c, label: `Stretch ${i + 1} · ${windowLabel(c)}` };
    }),
    overlay: { kind: "pace" },
  };
}

export function buildFindings(
  report: PlayerReport,
  analysis: PlayerAnalysis,
  field: Field,
  hz: number,
  duration: number,
  pattern: BallPattern | null = null,
): Finding[] {
  const candidates = [
    ballFinding(report, pattern, field),
    spaceFinding(report, analysis, field),
    intensityFinding(report, analysis, duration),
    paceFinding(report, analysis, hz),
    tempoFinding(report, analysis, duration),
  ].filter((f): f is Finding => f !== null && f.evidence.length > 0);
  const seen = new Set<string>();
  const out: Finding[] = [];
  for (const finding of candidates) {
    // One finding per primary metric: tempo and intensity both lean on work rate; the
    // ball pattern and the zone finding both lean on the movement map.
    const family = finding.family === "tempo" ? "intensity" : finding.family === "ball" ? "space" : finding.family;
    if (seen.has(family)) continue;
    seen.add(family);
    out.push(finding);
    if (out.length === 3) break;
  }
  return out;
}
