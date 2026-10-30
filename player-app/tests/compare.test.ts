import { describe, expect, it } from "vitest";
import { data, data2 } from "./fixture";
import { playerView } from "../src/data/match";
import { compareTarget, compareWithYourself } from "../src/lib/compare";

// Game 2 p14 and Game 4 p8 are the same player (checked by eye at six moments).
const p8 = playerView(data, "p8")!;
const p14 = playerView(data2, "p14")!;
const game = (view: typeof p8, title: string) => ({ view, title, duration: 90 });
const verdicts = (c: ReturnType<typeof compareWithYourself>) => [c.speed?.verdict, c.work?.verdict, c.pace?.verdict, c.where?.verdict].filter(Boolean).join(" | ");

describe("you vs you, number by number", () => {
  const c = compareWithYourself(game(p14, "Game 2"), game(p8, "Game 4"));

  it("reads Arjun's two games the way Ghost does", () => {
    expect(c.title).toBe("Game 2");
    expect(c.work).toMatchObject({ now: 65, then: 95, same: false, verdict: "Busier in Game 2", light: "soft" });
    expect(c.where).toMatchObject({ now: 85, then: 85, same: true, verdict: "Much the same as Game 2" });
  });

  it("calls a top speed the same when the rounded numbers are the same", () => {
    expect(c.speed).toMatchObject({ now: 18, then: 18, same: true, verdict: "About as quick as in Game 2" });
  });

  it("compares the pace mix on the share run, not the rounded bars", () => {
    expect(c.pace?.same).toBe(false);
    expect(c.pace?.verdict).toBe("More running in Game 2");
    expect(c.pace?.then.map((z) => z.zone)).toEqual(["walk", "jog", "run", "sprint"]);
  });

  it("names the busier game the same way round in either direction", () => {
    const back = compareWithYourself(game(p8, "Game 4"), game(p14, "Game 2"));
    expect(back.work?.verdict).toBe("Busier in Game 2");
    expect(back.pace?.verdict).toBe("More running in Game 2");
  });

  it("only calls a difference at 15% or more", () => {
    const rate = (r: number) => ({ ...p8, report: { ...p8.report, metrics: { ...p8.report.metrics, work_rate: { ...p8.report.metrics.work_rate, value: r } } } });
    expect(compareWithYourself(game(rate(70), "Game 2"), game(rate(77), "Game 4")).work?.verdict).toBe("About the same as Game 2");
    expect(compareWithYourself(game(rate(70), "Game 2"), game(rate(90), "Game 4")).work?.verdict).toBe("Busier in Game 4");
  });

  it("leaves a number out when either game holds it back", () => {
    const p3 = playerView(data, "p3")!;
    expect(p3.report.metrics.work_rate.status).toBe("withheld");
    const withheld = compareWithYourself(game(p14, "Game 2"), game(p3, "Game 4"));
    expect(withheld.work).toBeNull();
    expect(withheld.pace).toBeNull();
  });

  it("describes two games, never progress or a grade", () => {
    for (const key of ["p2", "p3", "p5", "p8"]) {
      const view = playerView(data, key)!;
      const text = verdicts(compareWithYourself(game(p14, "Game 2"), game(view, "Game 4")));
      expect(text).not.toMatch(/improv|better|worse|progress|declin|dropp|slower|lazy|fitter|unfit/i);
    }
  });
});

describe("which match to compare with", () => {
  it("is your latest match before this one", () => {
    expect(compareTarget([{ order: 1 }, { order: 3 }, { order: 2 }])).toEqual({ order: 3 });
    expect(compareTarget([])).toBeNull();
  });
});
