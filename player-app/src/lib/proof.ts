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
  // every proof is about where you went, so it lives or dies with the movement map's gate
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
    default:
      return none;
  }
}

/** The reveal's last line, in plain words. Never a grade. */
export function proofLine(result: ProofResult): { lead: string; lit: string; sub: string } {
  switch (result.kind) {
    case "saw":
      return { lead: "We think we saw it.", lit: "What you practised showed up in your game.", sub: "Keep it going: next match, see if it shows up twice." };
    case "not-yet":
      return result.chances
        ? { lead: `We saw ${result.chances === 1 ? "one chance" : `${result.chances} chances`}.`, lit: "Not yet. Keep the same mission.", sub: "Practice can take a few matches to show up in a game." }
        : { lead: "Much the same as last time.", lit: "Not yet. Keep the same mission.", sub: "Practice can take a few matches to show up in a game." };
    case "no-chance":
      return { lead: "The ball hardly went there.", lit: "No chance to try it. Keep the mission.", sub: "Nothing to judge this time: one more match and we'll look again." };
    default:
      return { lead: "We couldn't see enough of you.", lit: "Keep the mission for next time.", sub: "The cameras didn't see enough of your game to say either way." };
  }
}
