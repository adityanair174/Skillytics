import { describe, expect, it } from "vitest";
import { data, data2 } from "./fixture";
import type { Side } from "../src/data/game";
import { type PlayerView, playerView } from "../src/data/match";
import { proofLine, proofResult } from "../src/lib/proof";

// Game 2's p14 is Game 4's p8. Game 2 came first, so it plays the match that set the
// mission and Game 4 the next one. (Same day, no training between: these test the rules,
// they aren't proof of anything.)
const g2 = playerView(data2, "p14")!;
const g4 = playerView(data, "p8")!;

function mission(view: PlayerView, side: Side): PlayerView {
  const seen = view.context.spells.filter((s) => s.side === side && s.response !== "unseen");
  const went = seen.filter((s) => s.response === "followed").length;
  return { ...view, edge: { ...view.edge, id: "show-for-ball", side, proof: { ...view.edge.proof, label: `Runs towards the ball on the ${side} side`, baseline: `${went} of ${seen.length}` } } };
}

describe("the answer to a mission", () => {
  it("sees the run when it happens, and keeps the moment to show", () => {
    const r = proofResult(mission(g2, "far"), g4);
    expect(r.kind).toBe("saw");
    expect([r.before, r.now]).toEqual(["2 of 4", "2 of 2"]);
    const first = g4.context.spells.find((s) => s.side === "far" && s.response === "followed")!;
    expect(r.moment?.start).toBeCloseTo(first.start, 5);
  });

  it("says not yet, with the chances, when the run doesn't show", () => {
    const r = proofResult(mission(g2, "near"), g4);
    expect(r.kind).toBe("not-yet");
    expect(r.now).toBe("0 of 3");
    expect(r.chances).toBe(3);
    expect(r.moment).toBeNull();
    expect(r.windows).toHaveLength(3);
    expect(proofLine(r).lead).toBe("We saw 3 chances.");
  });

  it("compares shares for the space missions, and only calls more at 15 points", () => {
    expect(g2.edge.id).toBe("wide-angle");
    const r = proofResult(g2, g4);
    expect(r.kind).toBe("not-yet");
    expect(r.before).toMatch(/^about \d+%$/);
  });

  it("doesn't judge a match that gave no chance", () => {
    const empty = { ...g4, context: { ...g4.context, spells: g4.context.spells.filter((s) => s.side !== "near") } };
    const r = proofResult(mission(g2, "near"), empty);
    expect(r.kind).toBe("no-chance");
    expect(proofLine(r).lit).toBe("No chance to try it. Keep the mission.");
  });

  it("says nothing when the new match's movement is held back", () => {
    const held = { ...g4, report: { ...g4.report, metrics: { ...g4.report.metrics, movement_heatmap: { ...g4.report.metrics.movement_heatmap, status: "withheld" as const } } } };
    expect(proofResult(mission(g2, "far"), held).kind).toBe("unmeasured");
  });

  it("is never a grade", () => {
    const kinds = [proofResult(mission(g2, "far"), g4), proofResult(mission(g2, "near"), g4), proofResult(g2, g4)];
    for (const r of kinds) {
      const { lead, lit, sub } = proofLine(r);
      expect(`${lead} ${lit} ${sub}`).not.toMatch(/fail|wrong|bad|should|missed|poor/i);
    }
    expect(proofLine(kinds[0]).lead).toBe("We think we saw it.");
  });
});
