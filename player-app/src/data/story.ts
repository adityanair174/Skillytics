// The match as a story: a handful of frames, one sentence each, built from the player's
// real evidence. A frame only exists when its data passes the same gates as the rest of
// the app; when evidence is thin the story gets shorter, never padded.

import type { Span } from "./analysis";
import { edgeTarget, sessionMinutes } from "./edge";
import { lengthsPhrase } from "./game";
import type { Overlay } from "./insights";
import type { PlayerView } from "./match";
import { type Light, displayText, formatClock, formatDistance, formatSpeed, formatWorkRate, formatZones, lightOf, numberWord, timesWord } from "./trust";
import type { MatchData, TeamId } from "./types";

export type FrameKind = "open" | "game" | "where" | "moment" | "rhythm" | "pattern" | "edge" | "week" | "promise" | "end";

export interface Frame {
  kind: FrameKind;
  label: string;
  lead: string;
  lit: string;
  /** five words or fewer: the frame at a glance, for tiles */
  short: string;
  sub: string;
  light: Light | null;
  lightLabel: string;
  /** seconds on screen before advancing on its own */
  duration: number;
  clips: Span[];
  clipSpeed: number;
  overlay: Overlay;
  /** a moment frame: your busiest fifteen seconds, or your fastest second */
  variant?: "busiest" | "fastest";
}

const cap = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);

function durationWords(seconds: number): string {
  const s = Math.round(seconds);
  if (s === 90) return "Ninety seconds";
  if (s === 60) return "One minute";
  const word = numberWord(s);
  return `${word === String(s) ? s : cap(word)} seconds`;
}

/** A whole match reads in minutes; the short samples keep their seconds. */
export const LONG_MATCH_S = 150;

function minutesWords(seconds: number): string {
  const m = Math.round(seconds / 60);
  const word = numberWord(m);
  return `${word === String(m) ? m : cap(word)} minutes`;
}

function openingPhrase(seconds: number): string {
  if (seconds >= 52 && seconds <= 68) return "for the first minute";
  return `for the first ${Math.round(seconds / 5) * 5} seconds`;
}

function kitPhrase(data: MatchData, team: TeamId): string {
  return data.bundle.teams[team].name.toLowerCase();
}

/** A deep-linked frame number (1-based, possibly junk) as a safe index into `count` frames. */
export function frameIndex(requested: string | null, count: number): number {
  const n = Math.floor(Number(requested));
  if (!Number.isFinite(n) || n < 1) return 0;
  return Math.max(0, Math.min(count - 1, n - 1));
}

export function buildStory(data: MatchData, view: PlayerView): Frame[] {
  const { report, analysis, findings, edge, context } = view;
  const m = report.metrics;
  const match = data.bundle.match;
  const field = match.field;
  const frames: Omit<Frame, "label">[] = [];
  const seen = Math.round(report.coverage.observed_s ?? analysis.observedS);
  const other: TeamId = report.team === "team_a" ? "team_b" : "team_a";
  const speedShown = formatSpeed(m.sustained_top_speed);
  const base = { clips: [] as Span[], clipSpeed: 1, overlay: { kind: "none" } as Overlay };

  // 01 · Cold open
  frames.push({
    ...base,
    kind: "open",
    ...(match.duration_s >= LONG_MATCH_S
      ? {
          lead: `${minutesWords(match.duration_s)} of ${match.title}.`,
          lit: `You were in ${Math.round(seen / 60)} of them.`,
          short: `Seen for ${Math.round(seen / 60)} of ${Math.round(match.duration_s / 60)} min`,
        }
      : {
          lead: `${durationWords(match.duration_s)} of ${match.title}.`,
          lit: `You were in ${seen} of them.`,
          short: `Seen for ${seen} of ${Math.round(match.duration_s)} s`,
        }),
    sub: "Two cameras on the touchline saw it all.",
    light: null,
    lightLabel: "From the match cameras",
    duration: 5.5,
  });

  // 02 · The game around you
  const arc = context.arc;
  const yours = `your team (${kitPhrase(data, report.team)})`;
  const theirs = `The ${kitPhrase(data, other)}`;
  const arcLines: Record<typeof arc.kind, [string, string]> = {
    "lost-grip": [`${cap(yours)} held most of the ground ${openingPhrase(arc.opening)}.`, "Then the game turned."],
    "took-over": [`${theirs} held most of the ground ${openingPhrase(arc.opening)}.`, "Then your team took it back."],
    held: [`${cap(yours)} held most of the ground.`, "All the way through."],
    chased: [`${theirs} held most of the ground.`, "Your team spent it working back."],
    level: ["Nobody owned this one.", "It stayed level all the way."],
  };
  const arcShort: Record<typeof arc.kind, string> = {
    "lost-grip": "Then the game turned",
    "took-over": "Your team took it back",
    held: "Your team held the ground",
    chased: "Your team worked back",
    level: "Level all the way",
  };
  frames.push({
    ...base,
    kind: "game",
    lead: arcLines[arc.kind][0],
    lit: arcLines[arc.kind][1],
    short: arcShort[arc.kind],
    sub: "Who held which part of the pitch.",
    light: "soft",
    lightLabel: "Estimated",
    duration: 8,
  });

  // 03 · Where you were
  if (lightOf(m.movement_heatmap.status) !== "dark") {
    const band = (Object.entries(analysis.bands) as [string, number][]).reduce((a, b) => (b[1] > a[1] ? b : a))[0];
    const third = (Object.entries(analysis.thirds) as [string, number][]).reduce((a, b) => (b[1] > a[1] ? b : a));
    const lead = band === "centre" ? "Through the middle," : band === "far" ? "Along the far touchline," : "Along the near touchline,";
    const partner = context.partner && context.partner.share >= 0.4 ? context.partner : null;
    const lit = partner
      ? "beside the same teammate most of the time."
      : third[1] >= 0.5
        ? third[0] === "middle"
          ? "mostly around halfway."
          : `mostly toward the ${third[0]} end.`
        : "all over the pitch.";
    frames.push({
      ...base,
      kind: "where",
      lead,
      lit,
      short: band === "centre" ? "Through the middle" : band === "far" ? "Along the far side" : "Along the near side",
      sub: partner ? `Next to the same teammate about ${Math.round((partner.share * 100) / 5) * 5}% of the time.` : "Where you spent most of your game.",
      light: lightOf(m.movement_heatmap.status),
      lightLabel: "Estimated",
      duration: 7,
    });
  }

  // 04 · Your moment
  const busiest = findings.find((f) => f.family === "intensity");
  if (busiest && analysis.busiest) {
    const span = { start: analysis.busiest.start, end: analysis.busiest.end };
    const nearTurn = arc.turn !== null && span.end >= arc.turn - 10 && span.start <= arc.turn + 10;
    const fastInside = context.fastest !== null && context.fastest >= span.start && context.fastest <= span.end;
    frames.push({
      ...base,
      kind: "moment",
      lead: nearTurn ? "As the game turned," : `At ${formatClock(span.start)},`,
      lit: "your busiest fifteen seconds.",
      variant: "busiest",
      short: `Busiest 15 s · ${formatClock(span.start)}`,
      sub:
        speedShown && context.fastest !== null
          ? `${fastInside ? "Top speed inside it" : "Top speed"} at ${formatClock(context.fastest)}: about ${speedShown.kmh.replace("~", "")}.`
          : "Replayed at double speed.",
      light: busiest.light,
      lightLabel: "Estimated",
      duration: 8,
      clips: [span],
      clipSpeed: 2,
    });
  } else if (speedShown && context.fastest !== null) {
    const span = { start: Math.max(0, context.fastest - 5), end: Math.min(match.duration_s, context.fastest + 5) };
    frames.push({
      ...base,
      kind: "moment",
      lead: `At ${formatClock(context.fastest)},`,
      lit: "your fastest moment.",
      variant: "fastest",
      short: `Fastest · ${formatClock(context.fastest)}`,
      sub: `About ${speedShown.kmh.replace("~", "")}, your best full second.`,
      light: speedShown.light,
      lightLabel: "Estimated",
      duration: 8,
      clips: [span],
      clipSpeed: 1,
    });
  }

  // 05 · Your rhythm
  const zones = formatZones(m.speed_zones);
  if (zones || speedShown) {
    let lead = "Your pace, second by second.";
    let lit = context.fastest !== null ? `Fastest at ${formatClock(context.fastest)}.` : "Quicker where it climbs.";
    let short = "Your pace";
    if (zones) {
      const z = Object.fromEntries(zones.shares.map((s) => [s.zone, s.share])) as Record<string, number>;
      // "burst" only when there was some sprinting to show for it: Game 4 read "Then you burst" over "Sprint 0%"
      if (z.walk + z.jog >= 70 && z.run + z.sprint >= 10)
        [lead, lit, short] = z.sprint > 0 ? ["Mostly a walk and a jog.", "Then you burst.", "Walk, jog, then burst"] : ["Mostly a walk and a jog.", "Then you picked it up.", "Walk, jog, then a run"];
      else if (z.jog >= 50) [lead, lit, short] = ["You kept a steady jog going.", "Hardly ever stopping.", "A steady jog"];
      else if (z.run + z.sprint >= 35) [lead, lit, short] = ["You ran a lot of this game.", "Not much walking.", "You ran a lot"];
      else if (z.walk >= 60) [lead, lit, short] = ["A lot of this game was a walk.", "With a few quicker moments.", "Mostly walking"];
    }
    const distance = formatDistance(m.distance);
    const workRate = formatWorkRate(m.work_rate);
    frames.push({
      ...base,
      kind: "rhythm",
      lead,
      lit,
      short,
      sub: distance
        ? `${cap(displayText(distance))}: ${lengthsPhrase(typeof m.distance.value === "number" ? m.distance.value : Number(distance.value), field)}.`
        : workRate
          ? `About ${workRate.value} metres a minute while you were in view.`
          : "Gaps are moments the cameras lost you.",
      light: zones?.light ?? speedShown?.light ?? "soft",
      lightLabel: "Estimated",
      duration: 7,
    });
  }

  // 06 · The pattern (ball position as context)
  const ball = findings.find((f) => f.family === "ball");
  const pattern = context.pattern;
  if (ball && pattern) {
    const n = pattern.spells.length;
    const otherSide = pattern.side === "near" ? "far" : "near";
    const lines: [string, string] =
      pattern.kind === "contrast"
        ? [`Ball ${otherSide}, you followed.`, `Ball ${pattern.side}, you stayed central. ${cap(timesWord(n))}.`]
        : pattern.kind === "stayed"
          ? [`When the ball went to the ${pattern.side} touchline,`, `you stayed in the middle. ${cap(timesWord(n))}.`]
          : ["Wherever the ball went,", "you went with it."];
    const clips = ball.evidence.slice(0, 3).map(({ start, end }) => ({ start, end }));
    frames.push({
      ...base,
      kind: "pattern",
      lead: lines[0],
      lit: lines[1],
      short: pattern.kind === "followed-both" ? "You went with the ball" : `Ball ${pattern.side}: you stayed`,
      sub: "From ball and player positions. No touch counts yet.",
      light: ball.light,
      lightLabel: "Pattern to review",
      duration: 9,
      clips,
      clipSpeed: 1.5,
      overlay: ball.overlay,
    });
  }

  // 07 · Your next edge
  frames.push({
    ...base,
    kind: "edge",
    lead: edge.story[0],
    lit: edge.story[1],
    short: edge.short,
    sub: edge.whyShort,
    light: null,
    lightLabel: "Your next edge",
    duration: 8,
    overlay: edgeTarget(edge, field),
  });

  // 08 · Your week
  const training = edge.sessions.filter((s) => s.id !== "primer");
  const minutes = training.reduce((sum, s) => sum + sessionMinutes(s), 0);
  frames.push({
    ...base,
    kind: "week",
    lead: `${cap(numberWord(training.length))} short sessions, ${minutes} minutes.`,
    lit: "Then the match is the test.",
    short: `${training.length} sessions · ${minutes} min`,
    sub: "Suggested days. Move them to fit your week.",
    light: null,
    lightLabel: "Your plan",
    duration: 8,
  });

  // 09 · The promise
  const promiseLit: Record<string, string> = {
    "show-for-ball": "the light looks for that run.",
    "hold-the-outlet": "the light looks for you in the middle.",
    "through-middle": "the light looks for that run.",
    "wide-angle": "the light looks for you out wide.",
  };
  frames.push({
    ...base,
    kind: "promise",
    lead: "Next match,",
    lit: promiseLit[edge.id] ?? "the light looks for it.",
    short: `Next match: ${edge.proof.next}`,
    sub: edge.proof.baseline ? `Last match ${edge.proof.baseline}. Next match: ${edge.proof.next}.` : edge.proof.look,
    light: null,
    lightLabel: "Proof of transfer",
    duration: 7,
    overlay: edgeTarget(edge, field),
  });

  frames.push({
    ...base,
    kind: "end",
    lead: `That's your ${match.title}.`,
    lit: "Every match adds a chapter.",
    short: "",
    sub: "",
    light: null,
    lightLabel: "",
    duration: Number.POSITIVE_INFINITY,
  });

  const LABELS: Record<FrameKind, string> = {
    open: "Cold open",
    game: "The game",
    where: "Where you were",
    moment: "Your moment",
    rhythm: "Your rhythm",
    pattern: "The pattern",
    edge: "Your next edge",
    week: "Your week",
    promise: "The promise",
    end: "",
  };
  return frames.map((f, i) => ({ ...f, label: f.kind === "end" ? "" : `${String(i + 1).padStart(2, "0")} · ${LABELS[f.kind]}` }));
}
