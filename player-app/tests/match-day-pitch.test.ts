import { describe, expect, it } from "vitest";
import { bundle, data } from "./fixture";
import { bandSpan } from "../src/data/analysis";
import { edgeTarget } from "../src/data/edge";
import { playerView } from "../src/data/match";
import { runTarget, targetStrips } from "../src/lib/matchday";

const field = bundle.match.field;

describe("the match-day plan on the pitch", () => {
  it("lights the strip the edge is about", () => {
    expect(targetStrips({ kind: "band", axis: "y", from: 2, to: 6 })).toEqual([[2, 6]]);
    expect(targetStrips({ kind: "bands", axis: "y", ranges: [[0, 3], [9, 12]] })).toEqual([[0, 3], [9, 12]]);
    expect(targetStrips({ kind: "none" })).toEqual([]);
    expect(targetStrips({ kind: "pace" })).toEqual([]);
  });

  it("runs from where you usually play into the nearest strip, a little inside it", () => {
    const near = bandSpan("near", field);
    const end = runTarget({ x: 15, y: field.width_m / 2 }, [near], field);
    expect(end).not.toBeNull();
    expect(end?.y).toBeGreaterThan(near[0]);
    expect(end?.y).toBeLessThan(near[1]);
    expect(end?.x).toBeGreaterThanOrEqual(15);
    // two strips: the nearer one wins
    const both = runTarget({ x: 10, y: field.width_m * 0.45 }, [bandSpan("far", field), near], field);
    expect(both?.y).toBeLessThan(field.width_m / 2);
  });

  it("draws no run when you're already in the strip, or there's nothing to run to", () => {
    const centre = bandSpan("centre", field);
    expect(runTarget({ x: 10, y: (centre[0] + centre[1]) / 2 }, [centre], field)).toBeNull();
    expect(runTarget(null, [centre], field)).toBeNull();
    expect(runTarget({ x: 10, y: 1 }, [], field)).toBeNull();
  });

  it("keeps the run on the pitch for every player in the match", () => {
    for (const p of bundle.players) {
      const view = playerView(data, p.key);
      if (!view) continue;
      const end = runTarget(view.analysis.avg, targetStrips(edgeTarget(view.edge, field)), field);
      if (!end) continue;
      expect(end.x).toBeGreaterThan(0);
      expect(end.x).toBeLessThan(field.length_m);
      expect(end.y).toBeGreaterThan(0);
      expect(end.y).toBeLessThan(field.width_m);
    }
  });
});
