import { describe, expect, it } from "vitest";
import { engineFigures, engineRead } from "../src/data/engine";
import { type PlayerView, playerView } from "../src/data/match";
import { buildStory } from "../src/data/story";
import { data } from "./fixture";

const view = playerView(data, "p8")!;
const frames = buildStory(data, view);
const WHOLE = 1465;

const halves = (v: PlayerView, firstRate: number, secondRate: number, seen = 0.8): PlayerView => ({
  ...v,
  analysis: { ...v.analysis, halves: { firstRate, secondRate, firstSeen: seen, secondSeen: seen } },
});

const withheld = (v: PlayerView, key: "movement_heatmap" | "work_rate"): PlayerView => ({
  ...v,
  report: { ...v.report, metrics: { ...v.report.metrics, [key]: { ...v.report.metrics[key], status: "withheld" as const } } },
});

describe("your engine, in a line", () => {
  it("calls a fade over a whole match, with how much of your early pace you kept", () => {
    const r = engineRead(halves(view, 1.6, 1.12), WHOLE, frames);
    expect(r.kind).toBe("faded");
    expect(`${r.lead} ${r.lit}`).toBe("You started quicker than you finished.");
    expect(r.sub).toMatch(/about 70% of the ground a minute/);
    expect(r.sub).toMatch(/last 12 minutes.*first 12 minutes/);
    expect(r.focus).toBe("finish-strong");
    expect(r.levels).toEqual({ first: 1.6, last: 1.12 });
  });

  it("calls a strong finish the other way round", () => {
    const r = engineRead(halves(view, 1.0, 1.25), WHOLE, frames);
    expect(r.kind).toBe("finished");
    expect(r.sub).toMatch(/about 125%/);
  });

  it("never calls a difference under 15%, or a half the cameras barely saw", () => {
    expect(engineRead(halves(view, 1.0, 0.9), WHOLE, frames).kind).not.toMatch(/faded|finished/);
    expect(engineRead(halves(view, 1.6, 1.0, 0.2), WHOLE, frames).kind).not.toMatch(/faded|finished/);
  });

  it("doesn't read a fade into a 90-second clip: its busiest spell instead", () => {
    const r = engineRead(halves(view, 1.6, 1.0), data.bundle.match.duration_s, frames);
    expect(r.kind).not.toMatch(/faded|finished/);
    if (view.analysis.busiest && view.analysis.busiest.rate >= view.analysis.busiest.typical * 1.4) {
      expect(r.kind).toBe("busiest");
      expect(r.lead).toMatch(/^Your busiest spell came at \d+:\d\d,$/);
    }
  });

  it("only says 'no big change' when both halves were seen well enough to compare", () => {
    const flat = engineRead(halves(view, 1.0, 1.05), WHOLE, frames);
    if (flat.kind === "rhythm") expect(flat.sub).toMatch(/No big change/);
    const unseen = engineRead(halves(view, 1.0, 1.05, 0.1), WHOLE, frames);
    if (unseen.kind === "rhythm") expect(unseen.sub).not.toMatch(/No big change/);
  });

  it("holds back, with the way to fix it, when your movement or work rate is held back", () => {
    for (const key of ["movement_heatmap", "work_rate"] as const) {
      const r = engineRead(withheld(view, key), WHOLE, frames);
      expect(r.kind).toBe("held");
      expect(r.sub).toMatch(/A few taps/);
      expect(r.levels).toBeNull();
    }
  });

  it("is never a grade", () => {
    for (const v of [halves(view, 1.6, 1.0), halves(view, 1.0, 1.4), view]) {
      const r = engineRead(v, WHOLE, frames);
      expect(`${r.lead} ${r.lit} ${r.sub}`).not.toMatch(/bad|poor|lazy|weak|should|fail/i);
    }
  });
});

describe("your engine's numbers", () => {
  it("shows ground, work rate and top speed as rounded estimates", () => {
    const f = engineFigures(view);
    expect(f.map((x) => x.label)).toEqual(["Ground covered", "Work rate", "Top speed"]);
    for (const x of f) if (x.value) expect(x.value.startsWith("~")).toBe(true);
  });

  it("reads a whole match's ground in kilometres", () => {
    const long = { ...view, report: { ...view.report, metrics: { ...view.report.metrics, distance: { ...view.report.metrics.distance, value: 2268, status: "directional" as const } } } };
    expect(engineFigures(long)[0]).toEqual({ label: "Ground covered", value: "~2.3", unit: "km" });
  });

  it("leaves a held-back number empty rather than guessing", () => {
    const held = { ...view, report: { ...view.report, metrics: { ...view.report.metrics, work_rate: { ...view.report.metrics.work_rate, status: "withheld" as const } } } };
    expect(engineFigures(held)[1].value).toBeNull();
  });
});
