import { describe, expect, it } from "vitest";
import { formatCount, formatDistance, formatSpeed, formatWorkRate, formatZones, lightOf, overallLine, possessionLine } from "../src/data/trust";
import type { MatchBundle, MetricPayload, SpeedZones, TeamPossession } from "../src/data/types";
import { bundle } from "./fixture";

const withheld: MetricPayload = { status: "withheld", value: null };

describe("light levels", () => {
  it("maps statuses to light", () => {
    expect(lightOf("available")).toBe("lit");
    expect(lightOf("directional")).toBe("soft");
    expect(lightOf("withheld")).toBe("dark");
    expect(lightOf(undefined)).toBe("dark");
  });
});

describe("withheld metrics never become numbers", () => {
  it("returns null for every formatter", () => {
    expect(formatDistance(withheld)).toBeNull();
    expect(formatWorkRate(withheld)).toBeNull();
    expect(formatSpeed(withheld)).toBeNull();
    expect(formatCount(withheld)).toBeNull();
  });

  it("ignores a value that leaked into a withheld payload", () => {
    expect(formatDistance({ status: "withheld", value: 120 })).toBeNull();
    expect(formatSpeed({ status: "withheld", value: 4.2 })).toBeNull();
  });

  it("withholds zones", () => {
    const zones: SpeedZones = { status: "withheld", walk_m: null, jog_m: null, run_m: null, sprint_m: null };
    expect(formatZones(zones)).toBeNull();
  });
});

describe("directional precision (post-game spec)", () => {
  it("rounds distance to 10 m and says about", () => {
    expect(formatDistance({ status: "directional", value: 98.5 })).toMatchObject({ value: "100", unit: "m", qualifier: "about", light: "soft" });
    expect(formatDistance({ status: "directional", value: 90.46 })).toMatchObject({ value: "90" });
  });

  it("rounds speed to 0.5 m/s", () => {
    expect(formatSpeed({ status: "directional", value: 3.69 })).toMatchObject({ value: "3.5", qualifier: "about", kmh: "~13 km/h" });
    expect(formatSpeed({ status: "directional", value: 5.06 })).toMatchObject({ value: "5" });
  });

  it("rounds work rate to 5 m/min", () => {
    expect(formatWorkRate({ status: "directional", value: 66.62 })).toMatchObject({ value: "65", qualifier: "about" });
  });

  it("rounds zone shares to 5%", () => {
    const zones: SpeedZones = { status: "directional", walk_m: 34.5, jog_m: 31.1, run_m: 2.1, sprint_m: 0 };
    const out = formatZones(zones);
    expect(out?.light).toBe("soft");
    expect(out?.shares.map((s) => s.share)).toEqual([50, 45, 5, 0]);
  });
});

describe("measured precision", () => {
  it("keeps metres and tenths when verified", () => {
    expect(formatDistance({ status: "available", value: 98.5 })).toMatchObject({ value: "99", qualifier: "" });
    expect(formatSpeed({ status: "available", value: 3.69 })).toMatchObject({ value: "3.7", qualifier: "" });
  });
});

describe("overall trust line", () => {
  it("is derived from statuses, not a single flag", () => {
    expect(overallLine(["available", "available"]).light).toBe("lit");
    expect(overallLine(["directional", "withheld"]).title).toBe("Estimated patterns");
    expect(overallLine(["withheld"]).light).toBe("dark");
  });
});

describe("who had more of the ball", () => {
  const withPossession = (possession: TeamPossession | null | undefined): MatchBundle => ({ ...bundle, possession });

  it("says nothing without a call the report allows", () => {
    expect(possessionLine(withPossession(undefined), "team_a")).toBeNull(); // a bundle from before 0.6.0
    expect(possessionLine(withPossession(null), "team_a")).toBeNull();
    expect(possessionLine(withPossession({ status: "withheld", call: "team_a", share: null }), "team_a")).toBeNull();
  });

  it("names who had more, softly, and never a number when only the call passed", () => {
    const call = (c: TeamPossession["call"]) => withPossession({ status: "directional", call: c, share: null });
    const mine = possessionLine(call("team_a"), "team_a");
    expect(mine).toMatchObject({ light: "soft", title: "Your team had more of the ball" });
    expect(possessionLine(call("team_a"), "team_b")?.title).toBe(`${bundle.teams.team_a.name} had more of the ball`);
    expect(possessionLine(call("even"), "team_b")?.title).toBe("The ball was shared about evenly");
    expect(JSON.stringify(mine)).not.toMatch(/\d+%/);
  });

  it("rounds a share to 5 points when the shares themselves passed", () => {
    const shared = withPossession({ status: "directional", call: "team_a", share: { team_a: 61.3, team_b: 38.7 } });
    expect(possessionLine(shared, "team_a")?.title).toBe("Your team had about 60% of the ball");
    expect(possessionLine(shared, "team_b")?.title).toBe("Your team had about 40% of the ball");
  });
});
