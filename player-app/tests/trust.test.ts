import { describe, expect, it } from "vitest";
import {
  coverageWaits,
  formatCount,
  formatDistance,
  formatSpeed,
  formatWorkRate,
  formatZones,
  lightOf,
  onTheBall,
  overallLine,
  possessionLine,
  possessionStrip,
  teamTouchesLine,
} from "../src/data/trust";
import type { MatchBundle, MetricPayload, PlayerReport, SpeedZones, TeamBallStat, TeamPossession } from "../src/data/types";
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

describe("each team's touches", () => {
  // QF-1's report with `team_ball_stats`: team touches open as an estimate
  const qf1: TeamBallStat = { status: "directional", reason_codes: ["team_ball_estimate"], teams: { team_a: 284, team_b: 221 } };
  const explanation = "Each team's total comes from detected touches. Checked against hand-labelled match minutes: an estimate, not an exact count.";
  const withTouches = (touches: TeamBallStat): MatchBundle => ({
    ...bundle,
    team_ball: { touches },
    trust: { ...bundle.trust, eligibility: { ...bundle.trust.eligibility, team_touches: { status: touches.status, explanation } } },
  });

  it("says nothing unless the report shows them", () => {
    expect(teamTouchesLine({ ...bundle, team_ball: undefined }, "team_a")).toBeNull(); // a bundle from a report without the block
    expect(teamTouchesLine({ ...bundle, team_ball: null }, "team_a")).toBeNull(); // QF-2: withheld for calibration
    expect(teamTouchesLine(withTouches({ ...qf1, status: "withheld" }), "team_a")).toBeNull();
  });

  it("rounds an estimate to about 10, your team first, in the report's own words", () => {
    const line = teamTouchesLine(withTouches(qf1), "team_b");
    expect(line?.light).toBe("soft");
    expect(line?.rows).toEqual([
      { team: "team_b", label: "Your team", value: "about 220 touches" },
      { team: "team_a", label: bundle.teams.team_a.name, value: "about 280 touches" },
    ]);
    expect(line?.note).toBe(explanation);
    expect(JSON.stringify(line)).not.toMatch(/284|221/); // never an estimate's exact count
  });

  it("rounds smaller counts to 5, and says nothing when there are too few to round", () => {
    const small = teamTouchesLine(withTouches({ ...qf1, teams: { team_a: 43, team_b: 27 } }), "team_a");
    expect(small?.rows.map((row) => row.value)).toEqual(["about 45 touches", "about 25 touches"]);
    expect(teamTouchesLine(withTouches({ ...qf1, teams: { team_a: 2, team_b: 1 } }), "team_a")).toBeNull();
  });

  it("shows exact counts only once the report verifies them", () => {
    const line = teamTouchesLine(withTouches({ ...qf1, status: "available" }), "team_a");
    expect(line?.light).toBe("lit");
    expect(line?.rows.map((row) => row.value)).toEqual(["284 touches", "221 touches"]);
  });
});

describe("your own ball numbers", () => {
  const player = bundle.players[0];
  const withBall = (metrics: Partial<PlayerReport["metrics"]>): PlayerReport => ({ ...player, metrics: { ...player.metrics, ...metrics } });
  const held: MetricPayload = { status: "withheld", value: null, reason_codes: ["ball_events_unvalidated"] };

  it("keeps a dark slot for each until the report lights it", () => {
    const rows = onTheBall(withBall({ touches: held, passing: held, tackles: { ...held } }));
    expect(rows.map((r) => [r.label, r.light, r.value])).toEqual([
      ["Touches", "dark", null],
      ["Passes", "dark", null],
      ["Tackles", "dark", null],
    ]);
    // A bundle from before tackles existed still gets the slot.
    expect(onTheBall(withBall({ touches: held, passing: held, tackles: undefined }))[2]).toMatchObject({ light: "dark", value: null });
  });

  it("lights each one on its own, rounded when estimated", () => {
    const rows = onTheBall(
      withBall({
        touches: { status: "directional", value: 33 },
        passing: { status: "withheld", value: null, attempts: 12, completed: 9 },
        tackles: { status: "available", won: 3, lost: 1 },
      }),
    );
    expect(rows.map((r) => r.value)).toEqual(["about 35", null, "3 won"]);
    expect(rows.map((r) => r.light)).toEqual(["soft", "dark", "lit"]);
  });
});

describe("who had the ball, 5 minutes at a time", () => {
  const segs: TeamPossession["segments"] = [
    { start_s: 0, end_s: 300, call: "team_a" },
    { start_s: 300, end_s: 600, call: "even" },
    { start_s: 600, end_s: 900, call: "team_b" },
    { start_s: 900, end_s: 1200, call: null },
  ];
  const withSegments = (status: TeamPossession["status"], segments = segs): MatchBundle => ({
    ...bundle,
    possession: { status, call: "team_a", share: null, segments },
  });

  it("reads each stretch from your side, in the kit colour of the team that had more", () => {
    const strip = possessionStrip(withSegments("directional"), "team_b");
    expect(strip?.map((s) => s.kind)).toEqual(["theirs", "even", "yours", "none"]);
    expect(strip?.[0].kit).toBe(bundle.teams.team_a.kit);
    expect(strip?.[1].kit).toBeNull();
  });

  it("shows nothing when possession is withheld or no stretch has a call", () => {
    expect(possessionStrip(withSegments("withheld"), "team_a")).toBeNull();
    expect(possessionStrip(withSegments("directional", [{ start_s: 0, end_s: 300, call: null }]), "team_a")).toBeNull();
    expect(possessionStrip({ ...bundle, possession: undefined }, "team_a")).toBeNull();
    // A 90-second sample is one stretch: no strip, the ball card's call is enough.
    expect(possessionStrip(withSegments("directional", [{ start_s: 0, end_s: 90, call: "team_a" }]), "team_a")).toBeNull();
  });
});

describe("numbers waiting on how much of you the cameras saw", () => {
  const player = (key: string) => bundle.players.find((p) => p.key === key)!;

  it("folds the figures held back only for coverage, each with the mark it needs", () => {
    // p3 was seen for 55% of Game 4: top speed shows, the other three wait
    expect(coverageWaits(player("p3"), bundle, { sustained_top_speed: true })).toEqual([
      { key: "work_rate", label: "Work rate", gate: 60 },
      { key: "distance", label: "Ground covered", gate: 70 },
      { key: "accel_efforts", label: "Strong efforts", gate: 60 },
    ]);
    expect(coverageWaits(player("p2"), bundle, { sustained_top_speed: true, work_rate: true, accel_efforts: true })).toEqual([
      { key: "distance", label: "Ground covered", gate: 70 },
    ]);
    expect(coverageWaits(player("p8"), bundle, { sustained_top_speed: true, work_rate: true, distance: true, accel_efforts: true })).toEqual([]);
  });

  it("leaves out a figure held back for any other reason", () => {
    const p = player("p3");
    const capped = { ...p, metrics: { ...p.metrics, work_rate: { status: "withheld", value: null, reason_codes: ["player_speed_cap_hit"] } } } as PlayerReport;
    expect(coverageWaits(capped, bundle, { sustained_top_speed: true }).map((w) => w.key)).toEqual(["distance", "accel_efforts"]);
  });

  it("has nothing to say when the report has no coverage figure", () => {
    const p = player("p3");
    expect(coverageWaits({ ...p, coverage: { ...p.coverage, pct: null } } as PlayerReport, bundle, {})).toEqual([]);
  });
});
