import { describe, expect, it } from "vitest";
import { bundle, data } from "./fixture";
import { playerView } from "../src/data/match";
import { numbersRead, paceSeconds, scaleMax } from "../src/data/numbers";
import { buildStory } from "../src/data/story";
import { paceOf } from "../src/data/moments";

const duration = bundle.match.duration_s;

describe("the read over your numbers", () => {
  it("says Arjun's game in the story's own words", () => {
    const view = playerView(data, "p8")!;
    // Game 4's p8 ran but never sprinted (sprint share 0%), so the line doesn't claim a burst
    expect(numbersRead(buildStory(data, view))).toEqual({ lead: "Through the middle. Mostly a walk and a jog.", lit: "Then you picked it up." });
  });

  it.each(bundle.players.map((p) => p.key))("is a real sentence for %s, never the placeholder", (key) => {
    const view = playerView(data, key)!;
    const read = numbersRead(buildStory(data, view));
    if (!read) return;
    expect(`${read.lead} ${read.lit}`).not.toMatch(/second by second|\bp\d+\b/);
  });
});

describe.each(bundle.players.map((p) => p.key))("the pace strip for %s", (key) => {
  const view = playerView(data, key)!;
  const strip = paceSeconds(view.analysis.speed, data.hz, duration);

  it("has one bar per second, and a gap where the cameras lost you", () => {
    expect(strip).toHaveLength(Math.floor(duration));
    for (const s of strip) {
      if (s.speed === null) expect(s.pace).toBeNull();
      else {
        expect(Number.isFinite(s.speed)).toBe(true);
        expect(s.pace).toBe(paceOf(s.speed));
      }
    }
    const seen = strip.filter((s) => s.speed !== null).length;
    expect(Math.abs(seen - view.analysis.observedS)).toBeLessThanOrEqual(8);
  });

  it("never shows a sprint when the pace mix has no sprinting", () => {
    const zones = view.report.metrics.speed_zones;
    if (zones.status === "withheld" || (zones.sprint_m ?? 0) > 0) return;
    expect(strip.some((s) => s.pace === "sprint")).toBe(false);
  });
});

describe("scales", () => {
  it("end on a round number with room for both values", () => {
    expect(scaleMax(65, 95)).toBe(120);
    expect(scaleMax(65)).toBe(90);
    expect(scaleMax(18)).toBe(25);
  });
});
