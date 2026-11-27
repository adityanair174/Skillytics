import { describe, expect, it } from "vitest";
import type { PlayerAnalysis } from "../src/data/analysis";
import { edgeFor } from "../src/data/edge";
import {
  type FocusInput,
  MIN_STRENGTH,
  chooseFocus,
  focusInput,
  goalOf,
  matchNorms,
  normsFrom,
  positionKind,
  scoreFocuses,
  teamChoices,
  teammatesOf,
} from "../src/data/focus";
import type { Finding } from "../src/data/insights";
import { playerView } from "../src/data/match";
import { proofResult } from "../src/lib/proof";
import { bundle, data } from "./fixture";

const p8 = focusInput(data, "p8")!;
const norms = matchNorms(data);

/** p8 as if this were a whole match in which they faded: 70% of their early pace late on. */
function faded(input: FocusInput, late = 0.7): FocusInput {
  const tempo: Finding = { id: "tempo-earlier", family: "tempo", tag: "Pattern to review", title: "You started quicker.", body: "", light: "soft", evidence: [{ start: 0, end: 10, label: "First half" }], overlay: { kind: "none" } };
  const analysis: PlayerAnalysis = { ...input.analysis, halves: { firstRate: 100, secondRate: 100 * late, firstSeen: 0.8, secondSeen: 0.8 } };
  return { ...input, whole: true, tempo, analysis };
}

describe("what a player tells us", () => {
  it("reads the card's positions and the goals", () => {
    expect(positionKind("Defender")).toBe("back");
    expect(positionKind("Goalkeeper")).toBe("keeper");
    expect(positionKind("")).toBeNull();
    expect(goalOf("engine")).toBe("engine");
    expect(goalOf("win")).toBeNull();
  });
});

describe("the match's yardstick", () => {
  it("is the middle and a robust spread of the players' shares, never tighter than 5 points", () => {
    expect(norms.players).toBeGreaterThan(2);
    for (const s of Object.values(norms.band)) {
      expect(s.median).toBeGreaterThanOrEqual(0);
      expect(s.median).toBeLessThanOrEqual(1);
      expect(s.spread).toBeGreaterThanOrEqual(0.05);
    }
    const same = normsFrom(Array.from({ length: 5 }, () => p8.analysis));
    expect(same.band.centre.median).toBeCloseTo(p8.analysis.bands.centre, 6);
    expect(same.band.centre.spread).toBe(0.05);
  });
});

describe("choosing a focus", () => {
  it("keeps the demo's focus: Arjun shows for the ball on the near side", () => {
    expect(playerView(data, "p8")!.edge.id).toBe("show-for-ball");
  });

  it("gives every player one focus, from what their own match shows", () => {
    for (const p of bundle.players) {
      const view = playerView(data, p.key);
      if (!view) continue;
      expect(view.edge.id).toBe(view.focus.id);
      if (!["baseline", "keeper", "help-cameras"].includes(view.focus.id)) expect(view.focus.strength).toBeGreaterThanOrEqual(MIN_STRENGTH);
    }
  });

  it("never gives a keeper an outfield focus, and lets a player say they aren't one", () => {
    expect(chooseFocus(p8, norms, { position: "keeper", goal: null }).id).toBe("keeper");
    const flagged = { ...p8, keeper: true };
    expect(chooseFocus(flagged, norms).id).toBe("keeper");
    expect(chooseFocus(flagged, norms, { position: "middle", goal: null }).id).not.toBe("keeper");
  });

  it("asks a player we couldn't follow to help the cameras find them", () => {
    const held = { ...p8, report: { ...p8.report, metrics: { ...p8.report.metrics, movement_heatmap: { ...p8.report.metrics.movement_heatmap, status: "withheld" as const } } } };
    const choice = chooseFocus(held, norms);
    expect(choice.id).toBe("help-cameras");
    const edge = edgeFor("help-cameras", { ...held, seenPct: 26 })!;
    expect(edge.proof.baseline).toBe("about 25%");
    expect(`${edge.title} ${edge.mission}`).toMatch(/tap yourself/i);
  });

  it("scores a lane share by how far it sits from the match's other players", () => {
    const wide = scoreFocuses(p8, norms).find((s) => s.id === "wide-angle");
    if (wide) expect(wide.strength).toBeLessThan(0.75);
    // the same share in a match where everyone else stayed wide stands right out
    const others = normsFrom(Array.from({ length: 6 }, () => ({ ...p8.analysis, bands: { far: 0.45, centre: 0.1, near: 0.45 } })));
    const tall = { ...p8, findings: [...p8.findings.filter((f) => f.family !== "space"), { ...p8.findings[0], id: "space-centre", family: "space" as const }] };
    const s = scoreFocuses(tall, others).find((x) => x.id === "wide-angle")!;
    expect(s.strength).toBe(1);
  });

  it("points the focus at what the player wants", () => {
    const input = faded(p8);
    expect(chooseFocus(input, norms).id).toBe("show-for-ball");
    expect(chooseFocus(input, norms, { position: null, goal: "engine" }).id).toBe("finish-strong");
  });

  it("only reads a late fade in a whole match", () => {
    const clip = { ...faded(p8), whole: false };
    expect(scoreFocuses(clip, norms).some((s) => s.id === "finish-strong")).toBe(false);
    expect(scoreFocuses(faded(p8), norms).find((s) => s.id === "finish-strong")!.strength).toBeCloseTo(0.75, 5);
    // barely fading isn't worth a focus
    expect(scoreFocuses(faded(p8, 0.84), norms).find((s) => s.id === "finish-strong")?.strength ?? 0).toBeLessThan(MIN_STRENGTH);
  });

  it("doesn't send a whole team the same way: two teammates ahead of you on it, and a close second wins", () => {
    const own = scoreFocuses(p8, norms).sort((a, b) => b.strength - a.strength);
    const [first] = own;
    const crowded = new Map([[first.id, [{ key: "a", strength: first.strength + 0.1 }, { key: "b", strength: first.strength + 0.2 }]]]);
    const pushed = chooseFocus(p8, norms, undefined, crowded);
    const second = own[1];
    // the crowded focus loses 0.3: a second focus within that wins, else the first still stands (weaker)
    if (second && second.strength > first.strength - 0.3) expect(pushed.id).toBe(second.id);
    else expect(pushed.ranked.find((r) => r.id === first.id)!.strength).toBeCloseTo(first.strength - 0.3, 6);
    // a synthetic second option just behind: it takes over
    const close = { ...p8, findings: [...p8.findings.filter((f) => f.family !== "intensity"), { ...p8.findings[0], id: "intensity-busiest", family: "intensity" as const }] };
    const rankedClose = scoreFocuses(close, norms).sort((a, b) => b.strength - a.strength);
    if (rankedClose.length > 1 && rankedClose[1].strength > rankedClose[0].strength - 0.3) {
      expect(chooseFocus(close, norms, undefined, new Map([[rankedClose[0].id, [{ key: "a", strength: 1 }, { key: "b", strength: 1 }]]])).id).toBe(rankedClose[1].id);
    }
    // one teammate ahead is fine, and so is a focus you asked for
    expect(chooseFocus(p8, norms, undefined, new Map([[first.id, [{ key: "a", strength: first.strength + 0.1 }]]])).id).toBe(first.id);
    // equal strengths: the two earliest keys keep it, the rest move on
    const tied = new Map([[first.id, [{ key: "a1", strength: first.strength }, { key: "a2", strength: first.strength }]]]);
    expect(chooseFocus(p8, norms, undefined, tied).ranked.find((r) => r.id === first.id)!.strength).toBeCloseTo(first.strength - 0.3, 6);
    expect(chooseFocus(p8, norms, { position: null, goal: "ball" }, crowded).id).toBe(first.id === "show-for-ball" ? "show-for-ball" : pushed.id);
  });

  it("counts only teammates, and never you", () => {
    const team = teamChoices(data);
    const mates = teammatesOf(data, "p8");
    const p8Team = bundle.players.find((p) => p.key === "p8")!.team;
    const expected = [...team].filter(([k, v]) => k !== "p8" && v.team === p8Team).length;
    expect([...mates.values()].reduce((n, v) => n + v.length, 0)).toBe(expected);
  });

  it("says nothing when no pattern stands out", () => {
    const flat = { ...p8, findings: [], pattern: null };
    expect(chooseFocus(flat, norms).id).toBe("baseline");
  });
});

describe("the answer for the new focuses", () => {
  it("compares your late pace with your early pace", () => {
    const view = playerView(data, "p8")!;
    const mission = { ...view, analysis: { ...view.analysis, halves: { firstRate: 100, secondRate: 70, firstSeen: 0.8, secondSeen: 0.8 } }, edge: edgeFor("finish-strong", faded(p8))! };
    const better = { ...view, analysis: { ...view.analysis, halves: { firstRate: 100, secondRate: 90, firstSeen: 0.8, secondSeen: 0.8 } } };
    const same = { ...view, analysis: { ...view.analysis, halves: { firstRate: 100, secondRate: 72, firstSeen: 0.8, secondSeen: 0.8 } } };
    expect(proofResult(mission, better).kind).toBe("saw");
    expect(proofResult(mission, same).kind).toBe("not-yet");
  });

  it("answers 'help the cameras' by how much of the match we saw you, held back or not", () => {
    const view = playerView(data, "p8")!;
    const low = { ...view, report: { ...view.report, coverage: { ...view.report.coverage, pct: 26 } } };
    const mission = { ...low, edge: edgeFor("help-cameras", { ...p8, seenPct: 26 })! };
    const seenMore = { ...view, report: { ...view.report, coverage: { ...view.report.coverage, pct: 64 } } };
    expect(proofResult(mission, seenMore).kind).toBe("saw");
    expect(proofResult(mission, low).kind).toBe("not-yet");
  });
});
