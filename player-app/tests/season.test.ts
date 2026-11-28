import { describe, expect, it } from "vitest";
import { type SeasonMatch, personalBests, seasonLine, seasonTotals, specOf } from "../src/data/season";
import type { PlayerReport } from "../src/data/types";
import { bundle } from "./fixture";

const base = bundle.players.find((p) => p.key === "p8")!;

/** p8's report with these numbers (m/s, m/min, m, sprint m); null = held back. */
function report(speed: number | null, rate: number | null, metres: number | null, sprint: number | null = 40, seen = 600): PlayerReport {
  const m = base.metrics;
  const val = <T extends { status: string; value?: number | null }>(p: T, v: number | null): T => ({ ...p, status: v === null ? "withheld" : "directional", value: v });
  return {
    ...base,
    coverage: { ...base.coverage, observed_s: seen },
    metrics: {
      ...m,
      sustained_top_speed: val(m.sustained_top_speed, speed),
      work_rate: val(m.work_rate, rate),
      distance: val(m.distance, metres),
      speed_zones: { ...m.speed_zones, status: sprint === null ? "withheld" : "directional", sprint_m: sprint },
    },
  };
}

const match = (id: string, order: number, r: PlayerReport): SeasonMatch => ({ id, title: id.toUpperCase(), order, report: r });

describe("your season's line", () => {
  it("runs in the order the matches were played, with a gap where a number is held back", () => {
    const line = seasonLine([match("c", 3, report(6, 90, 2000)), match("a", 1, report(6, 70, 1500)), match("b", 2, report(6, null, 1800))], "work_rate");
    expect(line.map((p) => [p.id, p.value])).toEqual([
      ["a", 70],
      ["b", null],
      ["c", 90],
    ]);
  });

  it("shows numbers the way the app rounds them", () => {
    expect(specOf("work_rate").shown(93)).toBe("~95");
    // as trust.formatSpeed rounds a directional top speed: half a metre a second, then km/h
    expect(specOf("sustained_top_speed").shown(6.4)).toBe("~23");
    expect(specOf("sustained_top_speed").shown(6.6)).toBe("~23");
    expect(specOf("sustained_top_speed").shown(6.8)).toBe("~25");
    expect([specOf("distance").shown(2268), specOf("distance").unit(2268)]).toEqual(["~2.3", "km"]);
    expect([specOf("distance").shown(96), specOf("distance").unit(96)]).toEqual(["~100", "m"]);
  });
});

describe("personal bests", () => {
  it("are first marks after one match", () => {
    const bests = personalBests([match("a", 1, report(6.4, 95, 2268, 120))]);
    expect(bests.map((b) => [b.key, b.value, b.unit, b.status])).toEqual([
      ["fastest", "~23", "km/h", "first"],
      ["work", "~95", "m/min", "first"],
      ["ground", "~2.3", "km", "first"],
      ["sprint", "~120", "m", "first"],
    ]);
  });

  it("are new when the latest match beats them, and stand when an earlier match still holds them", () => {
    const bests = personalBests([match("a", 1, report(6.4, 95, 2268)), match("b", 2, report(7.0, 80, 2500))]);
    const by = Object.fromEntries(bests.map((b) => [b.key, b]));
    expect([by.fastest.status, by.fastest.matchId]).toEqual(["new", "b"]);
    expect([by.work.status, by.work.matchId, by.work.value]).toEqual(["standing", "a", "~95"]);
    expect(by.ground.status).toBe("new");
  });

  it("don't move for a beat the rounding can't show", () => {
    // 6.40 and 6.45 m/s both read ~23 km/h: the earlier match keeps it
    const bests = personalBests([match("a", 1, report(6.4, 95, 2268)), match("b", 2, report(6.45, 95, 2268))]);
    const fastest = bests.find((b) => b.key === "fastest")!;
    expect([fastest.matchId, fastest.status]).toEqual(["a", "standing"]);
  });

  it("aren't a best of nothing: no sprinting means no sprinting best", () => {
    expect(personalBests([match("a", 1, report(6.4, 95, 2268, 0))]).map((b) => b.key)).not.toContain("sprint");
  });

  it("never come from a held-back number", () => {
    const bests = personalBests([match("a", 1, report(null, null, null, null)), match("b", 2, report(5, null, 1200, null))]);
    expect(bests.map((b) => b.key)).toEqual(["fastest", "ground"]);
    expect(bests.every((b) => b.matchId === "b" && b.status === "first")).toBe(true);
    expect(personalBests([match("a", 1, report(null, null, null, null))])).toEqual([]);
  });

  it("are never anyone else's: only your own matches go in", () => {
    for (const b of personalBests([match("a", 1, report(6.4, 95, 2268)), match("b", 2, report(7, 99, 2600))])) {
      expect(["a", "b"]).toContain(b.matchId);
    }
  });
});

describe("season totals", () => {
  it("add up your matches, minutes on camera and the ground that shows", () => {
    const t = seasonTotals([match("a", 1, report(6, 90, 2000, 40, 1200)), match("b", 2, report(6, 90, null, 40, 900))]);
    expect(t).toEqual({ matches: 2, minutes: 35, ground: { metres: 2000, matches: 1 } });
    expect(seasonTotals([match("a", 1, report(6, 90, null))]).ground).toBeNull();
  });
});
