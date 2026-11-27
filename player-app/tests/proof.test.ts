import { describe, expect, it } from "vitest";
import { data, data2 } from "./fixture";
import type { Side } from "../src/data/game";
import { edgeFor } from "../src/data/edge";
import { focusInput } from "../src/data/focus";
import { type PlayerView, playerView } from "../src/data/match";
import { type ProofResult, LOOK_LIMIT, evidenceFrom, proofLine, proofResult } from "../src/lib/proof";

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
    expect(proofLine(r, evidenceFrom([r])).lead).toBe("We saw 3 chances.");
  });

  it("compares shares for the space missions, and only calls more at 15 points", () => {
    // Game 2's p14 played mostly through the middle, but so did that match's other players: the
    // focus picks their busy spell instead. The mission here is the wide-angle one, built by name.
    expect(g2.edge.id).toBe("busy-fifteen");
    const wide = { ...g2, edge: edgeFor("wide-angle", focusInput(data2, "p14")!)! };
    const r = proofResult(wide, g4);
    expect(r.kind).toBe("not-yet");
    expect(r.before).toMatch(/^about \d+%$/);
  });

  it("doesn't judge a match that gave no chance", () => {
    const empty = { ...g4, context: { ...g4.context, spells: g4.context.spells.filter((s) => s.side !== "near") } };
    const r = proofResult(mission(g2, "near"), empty);
    expect(r.kind).toBe("no-chance");
    expect(proofLine(r, evidenceFrom([r])).lit).toBe("No chance to try it. Keep the mission.");
  });

  it("says nothing when the new match's movement is held back", () => {
    const held = { ...g4, report: { ...g4.report, metrics: { ...g4.report.metrics, movement_heatmap: { ...g4.report.metrics.movement_heatmap, status: "withheld" as const } } } };
    expect(proofResult(mission(g2, "far"), held).kind).toBe("unmeasured");
  });

  it("is never a grade", () => {
    const kinds = [proofResult(mission(g2, "far"), g4), proofResult(mission(g2, "near"), g4), proofResult(g2, g4)];
    for (const r of kinds) {
      const { lead, lit, sub } = proofLine(r, evidenceFrom([r]));
      expect(`${lead} ${lit} ${sub}`).not.toMatch(/fail|wrong|bad|should|missed|poor/i);
    }
    expect(proofLine(kinds[0], evidenceFrom([kinds[0]])).lead).toBe("We saw a first sign.");
  });
});

describe("evidence builds over matches", () => {
  const saw = proofResult(mission(g2, "far"), g4);
  const notYet = proofResult(mission(g2, "near"), g4);
  const none: ProofResult = { ...notYet, kind: "no-chance", chances: 0 };

  it("calls one showing a first sign, never a habit", () => {
    const e = evidenceFrom([saw]);
    expect(e.level).toBe("signal");
    expect(e.complete).toBe(false);
    const line = proofLine(saw, e);
    expect(line.lead).toBe("We saw a first sign.");
    expect(`${line.lead} ${line.lit} ${line.sub}`).not.toMatch(/part of your game\.|complete|practised/i);
  });

  it("climbs to showing up again, then part of your game, which closes the block", () => {
    expect(evidenceFrom([saw, notYet, saw]).level).toBe("repeated");
    expect(proofLine(saw, evidenceFrom([saw, saw])).lead).toBe("It's showing up again.");
    const done = evidenceFrom([saw, saw, saw]);
    expect(done).toMatchObject({ level: "sustained", complete: true, canMoveOn: false });
    expect(proofLine(saw, done).lit).toBe("Block complete.");
  });

  it("remembers a sign through a match without it", () => {
    expect(proofLine(notYet, evidenceFrom([saw, notYet])).sub).toMatch(/^It showed up before/);
  });

  it("lets you move on after enough looks, without pretending it worked", () => {
    const looks = Array.from({ length: LOOK_LIMIT }, (_, i) => (i === 0 ? saw : none));
    const e = evidenceFrom(looks);
    expect(e).toMatchObject({ level: "signal", canMoveOn: true, complete: false });
    expect(proofLine(none, e).sub).toMatch(/try a different edge/);
    expect(evidenceFrom(looks.slice(0, LOOK_LIMIT - 1)).canMoveOn).toBe(false);
  });
});
