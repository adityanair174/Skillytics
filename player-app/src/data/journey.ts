// Who you're becoming: a few lines about how you play, each built only from evidence
// that passed its gates, each saying how much evidence it rests on. One match is a first
// line, not a portrait: every trait firms up as matches add up.

import type { PlayerView } from "./match";
import { buildStory } from "./story";
import { formatZones, lightOf, roundTo, timesWord, type Light } from "./trust";
import type { MatchData } from "./types";

export interface Trait {
  id: string;
  label: string;
  statement: string;
  evidence: string;
  light: Light;
  /** the trait your next edge is working on */
  edge?: boolean;
}

/** Matches before a trait counts as part of the profile, and before a role is suggested. */
export const PROFILE_MATCHES = 3;

const cap = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);

export function traits(data: MatchData, view: PlayerView): Trait[] {
  const { report, analysis, findings, context } = view;
  const m = report.metrics;
  const out: Trait[] = [];

  const heat = lightOf(m.movement_heatmap.status);
  if (heat !== "dark" && analysis.present > 0) {
    const [band, share] = (Object.entries(analysis.bands) as [string, number][]).reduce((a, b) => (b[1] > a[1] ? b : a));
    if (share >= 0.5) {
      out.push({
        id: "where",
        label: "Where you play",
        statement: band === "centre" ? "Through the middle" : band === "far" ? "Along the far side" : "Along the near side",
        evidence: `About ${roundTo(share * 100, 5)}% of your time in view`,
        light: heat,
      });
    }
  }

  const ball = findings.find((f) => f.family === "ball");
  const pattern = context.pattern;
  if (ball && pattern) {
    if (pattern.kind === "followed-both") {
      out.push({ id: "ball", label: "When the ball goes wide", statement: "You go with it", evidence: `${cap(timesWord(pattern.spells.length))}, both sides`, light: ball.light });
    } else {
      const other = pattern.side === "near" ? "far" : "near";
      if (pattern.other.length) {
        out.push({ id: `ball-${other}`, label: `Ball ${other}`, statement: "You go with it", evidence: `${pattern.other.length} of ${pattern.other.length} times`, light: ball.light });
      }
      out.push({
        id: `ball-${pattern.side}`,
        label: `Ball ${pattern.side}`,
        statement: "You stay central",
        evidence: `${pattern.spells.length} of ${pattern.spells.length} times`,
        light: ball.light,
        edge: true,
      });
    }
  }

  const zones = formatZones(m.speed_zones);
  const rhythm = buildStory(data, view).find((f) => f.kind === "rhythm");
  if (zones && rhythm) {
    const z = Object.fromEntries(zones.shares.map((s) => [s.zone, s.share])) as Record<string, number>;
    out.push({
      id: "rhythm",
      label: "Your rhythm",
      statement: rhythm.short,
      evidence: `About ${z.walk}% walking, ${z.jog}% jogging, ${z.run + z.sprint}% running`,
      light: zones.light,
    });
  }

  const busy = findings.find((f) => f.family === "intensity");
  const turn = context.arc.turn;
  if (busy && analysis.busiest && turn !== null && analysis.busiest.end >= turn - 10 && analysis.busiest.start <= turn + 10) {
    out.push({
      id: "big-moments",
      label: "When the game turns",
      statement: "You get busier",
      evidence: "Your busiest fifteen seconds came as the game turned",
      light: busy.light,
    });
  }

  return out;
}
