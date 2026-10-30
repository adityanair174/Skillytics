import { describe, expect, it } from "vitest";
import { addDays, dayLabel, daysBetween, planDays } from "../src/data/plan";

const today = "2026-10-03";

describe("planning the week between games", () => {
  it("without a match, suggests tomorrow and then every other day", () => {
    expect(planDays(today, null, 2)).toEqual(["2026-10-04", "2026-10-06"]);
  });

  it("spreads sessions before the match, on separate days, leaving a rest day", () => {
    const match = addDays(today, 7);
    const days = planDays(today, match, 2);
    expect(days).toHaveLength(2);
    for (const day of days) {
      expect(daysBetween(today, day)).toBeGreaterThanOrEqual(0);
      expect(daysBetween(day, match)).toBeGreaterThanOrEqual(2);
    }
    expect(days[0] < days[1]).toBe(true);
  });

  it("keeps sessions inside the last week before a far-off match", () => {
    const match = addDays(today, 20);
    for (const day of planDays(today, match, 2)) {
      const before = daysBetween(day, match);
      expect(before).toBeGreaterThanOrEqual(1);
      expect(before).toBeLessThanOrEqual(7);
    }
  });

  it("packs both sessions into the only day there is", () => {
    expect(planDays(today, addDays(today, 1), 2)).toEqual([today, today]);
  });

  it("treats a match day in the past like no match day", () => {
    expect(planDays(today, addDays(today, -2), 2)).toEqual(planDays(today, null, 2));
  });

  it("names nearby days the way people say them", () => {
    expect(dayLabel(today, today)).toBe("Today");
    expect(dayLabel(addDays(today, 1), today)).toBe("Tomorrow");
    expect(dayLabel(addDays(today, -1), today)).toBe("Yesterday");
  });
});
