import type { Span } from "../data/analysis";
import type { NextEdge } from "../data/edge";
import type { BallSpell } from "../data/game";
import type { PlayerView } from "../data/match";
import { type Light, lightOf, movementShown, roundTo } from "../data/trust";

// Proof of transfer: did the mission you trained for show up in your next match? The
// question is the one your edge set ("a run towards the ball on the near side, once"),
// asked of the new match with the same rules that found the edge. It can only say "we
// think we saw it" (positions are estimates), and when it didn't see it, it says "not
// yet", never "failed": a mission keeps until it shows.

export type ProofKind = "saw" | "not-yet" | "no-chance" | "unmeasured";

export interface ProofResult {
  kind: ProofKind;
  /** what the mission asked, as the edge put it */
  label: string;
  /** the first match's count or share, e.g. "0 of 3" */
  before: string | null;
  /** the new match's, in the same terms */
  now: string | null;
  /** chances the new match gave (spells on that side), for event missions */
  chances: number;
  /** the moment to show when it was seen */
  moment: Span | null;
  /** every chance, to watch back */
  windows: Span[];
  light: Light;
}

const pct = (share: number) => `about ${roundTo(share * 100, 5)}%`;
/** a share has to move by this much before it counts as more (the insight contract's 15%) */
const MORE = 0.15;
const MAX_CLIP_S = 12;

function clip(span: Span): Span {
  if (span.end - span.start <= MAX_CLIP_S) return { start: span.start, end: span.end };
  const mid = (span.start + span.end) / 2;
  return { start: Math.round(mid - MAX_CLIP_S / 2), end: Math.round(mid + MAX_CLIP_S / 2) };
}

function events(edge: NextEdge, before: number, spells: BallSpell[], wanted: (s: BallSpell) => boolean, light: Light): ProofResult {
  const chances = spells.filter((s) => s.response !== "unseen");
  const hits = chances.filter(wanted);
  return {
    kind: chances.length === 0 ? "no-chance" : hits.length > 0 ? "saw" : "not-yet",
    label: edge.proof.label,
    before: edge.proof.baseline ?? `0 of ${before}`,
    now: `${hits.length} of ${chances.length}`,
    chances: chances.length,
    moment: hits.length ? clip(hits[0]) : null,
    windows: chances.map(clip),
    light,
  };
}

/** `mission` is the edge from the match you trained after; `next` is you in the new match. */
export function proofResult(mission: PlayerView, next: PlayerView): ProofResult {
  const edge = mission.edge;
  const light = lightOf(next.report.metrics.movement_heatmap.status);
  const none: ProofResult = { kind: "unmeasured", label: edge.proof.label, before: edge.proof.baseline, now: null, chances: 0, moment: null, windows: [], light };
  // "Help the cameras find you" is answered by how much of the match we saw you: no gate to pass first
  if (edge.id === "help-cameras") {
    const seen = (v: PlayerView) => (v.report.coverage.pct ?? 0) / 100;
    const more = seen(next) - seen(mission) >= MORE;
    return { ...none, kind: more ? "saw" : "not-yet", before: pct(seen(mission)), now: pct(seen(next)) };
  }
  // every other proof is about where you went, so it lives or dies with the movement map's gate
  if (!movementShown(next.report)) return none;
  const spells = next.context.spells;
  switch (edge.id) {
    case "show-for-ball": {
      const side = edge.side ?? "near";
      const baseline = mission.context.spells.filter((s) => s.side === side && s.response !== "unseen").length;
      return events(edge, baseline, spells.filter((s) => s.side === side), (s) => s.response === "followed", light);
    }
    case "hold-the-outlet": {
      const baseline = mission.context.spells.filter((s) => s.response !== "unseen").length;
      return events(edge, baseline, spells, (s) => s.response === "stayed", light);
    }
    case "through-middle":
    case "wide-angle": {
      const share = (v: PlayerView) => (edge.id === "through-middle" ? v.analysis.bands.centre : v.analysis.bands.far + v.analysis.bands.near);
      const more = share(next) - share(mission) >= MORE;
      return { ...none, kind: more ? "saw" : "not-yet", before: pct(share(mission)), now: pct(share(next)) };
    }
    case "other-end": {
      const more = next.analysis.reach - mission.analysis.reach >= MORE;
      return { ...none, kind: more ? "saw" : "not-yet", before: pct(mission.analysis.reach), now: pct(next.analysis.reach) };
    }
    case "finish-strong": {
      // your late pace as a share of your early pace: closer to 100% is a stronger finish
      const kept = (v: PlayerView) => {
        const h = v.analysis.halves;
        return h && h.firstRate > 0 && h.firstSeen >= 0.3 && h.secondSeen >= 0.3 ? h.secondRate / h.firstRate : null;
      };
      const before = kept(mission);
      const now = kept(next);
      if (before === null || now === null) return none;
      return { ...none, kind: now - before >= 0.1 ? "saw" : "not-yet", before: pct(before), now: pct(now) };
    }
    default:
      return none;
  }
}

// One match where it shows up is a sign, not a habit. The evidence builds over matches:
// a first sign, then showing up again, then part of your game. Only the last closes the
// block. A mission whose matches never settle it doesn't hold you forever: after a few
// looks you can choose a different edge, and the block closes as "not proven yet".

export type Level = "none" | "signal" | "repeated" | "sustained";

/** matches it has to show up in for each level */
export const LEVEL_MATCHES = { signal: 1, repeated: 2, sustained: 3 } as const;
/** looks before you can choose to move on without it being part of your game */
export const LOOK_LIMIT = 4;

export const LEVEL_LABEL: Record<Exclude<Level, "none">, string> = {
  signal: "First sign",
  repeated: "Showing up again",
  sustained: "Part of your game",
};

export interface Evidence {
  level: Level;
  /** test matches where it showed up */
  showed: number;
  /** test matches looked at, whatever they found */
  looked: number;
  /** the block is done: it's part of your game */
  complete: boolean;
  /** enough looks without settling it that you can choose a different edge */
  canMoveOn: boolean;
}

/** Results of every test match so far, oldest first. */
export function evidenceFrom(results: ProofResult[]): Evidence {
  const showed = results.filter((r) => r.kind === "saw").length;
  const level: Level = showed >= LEVEL_MATCHES.sustained ? "sustained" : showed >= LEVEL_MATCHES.repeated ? "repeated" : showed >= LEVEL_MATCHES.signal ? "signal" : "none";
  return { level, showed, looked: results.length, complete: level === "sustained", canMoveOn: level !== "sustained" && results.length >= LOOK_LIMIT };
}

/** The reveal's last line, in plain words. Never a grade, and never more than the evidence. */
export function proofLine(result: ProofResult, evidence: Evidence): { lead: string; lit: string; sub: string } {
  const sub = (text: string) => (evidence.canMoveOn ? `${text} We've looked in ${evidence.looked} matches now: keep going, or try a different edge.` : text);
  switch (result.kind) {
    case "saw":
      if (evidence.level === "sustained") return { lead: "This is becoming part of your game.", lit: "Block complete.", sub: `It showed up in ${evidence.showed} matches. Time to choose your next edge.` };
      if (evidence.level === "repeated") return { lead: "It's showing up again.", lit: "Your mission is in your game twice now.", sub: sub("One more match and it's becoming part of your game.") };
      return { lead: "We saw a first sign.", lit: "Your mission showed up in your game.", sub: sub("One match is a sign, not a habit yet. Let's see if it shows up again.") };
    case "not-yet": {
      const before = evidence.showed > 0 ? "It showed up before. One match without it doesn't undo that." : "Practice can take a few matches to show up in a game.";
      return result.chances
        ? { lead: `We saw ${result.chances === 1 ? "one chance" : `${result.chances} chances`}.`, lit: "Not yet. Keep the same mission.", sub: sub(before) }
        : { lead: "Much the same as last time.", lit: "Not yet. Keep the same mission.", sub: sub(before) };
    }
    case "no-chance":
      return { lead: "The ball hardly went there.", lit: "No chance to try it. Keep the mission.", sub: sub("Nothing to judge this time: one more match and we'll look again.") };
    default:
      return { lead: "We couldn't see enough of you.", lit: "Keep the mission for next time.", sub: sub("The cameras didn't see enough of your game to say either way.") };
  }
}
