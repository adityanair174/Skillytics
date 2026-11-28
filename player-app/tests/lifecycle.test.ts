import { describe, expect, it } from "vitest";
import { type LifecycleInput, stageFor } from "../src/data/lifecycle";

const fresh: LifecycleInput = { storyWatched: false, edgeUnderstood: false, sessionsLeft: 2, matchToday: false, nextMatch: null, latestTest: null, proofSeen: false };

describe("Today shows one thing, by where you are in the loop", () => {
  it("walks the week in order: story, edge, training, match day", () => {
    expect(stageFor(fresh)).toBe("story");
    expect(stageFor({ ...fresh, storyWatched: true })).toBe("edge");
    expect(stageFor({ ...fresh, storyWatched: true, edgeUnderstood: true })).toBe("train");
    expect(stageFor({ ...fresh, storyWatched: true, edgeUnderstood: true, sessionsLeft: 0 })).toBe("match-day");
    // your highlights come straight after the story, when there are any
    expect(stageFor({ ...fresh, storyWatched: true, highlights: true })).toBe("highlights");
    expect(stageFor({ ...fresh, storyWatched: true, highlights: true, highlightsWatched: true })).toBe("edge");
    expect(stageFor({ ...fresh, highlights: true })).toBe("story");
  });

  it("puts the mission first on match day, even with sessions left", () => {
    expect(stageFor({ ...fresh, storyWatched: true, edgeUnderstood: true, matchToday: true })).toBe("match-day");
  });

  it("won't skip understanding your edge to get to training", () => {
    expect(stageFor({ ...fresh, storyWatched: true, sessionsLeft: 0 })).toBe("edge");
  });

  it("lets the answer step in front of everything when a new match arrives, then hands over to your journey", () => {
    expect(stageFor({ ...fresh, latestTest: "game9" })).toBe("proof");
    expect(stageFor({ ...fresh, storyWatched: true, edgeUnderstood: true, sessionsLeft: 1, latestTest: "game9" })).toBe("proof");
    expect(stageFor({ ...fresh, latestTest: "game9", proofSeen: true })).toBe("journey");
  });

  it("asks you to find yourself when your next match is in, before anything else", () => {
    expect(stageFor({ ...fresh, storyWatched: true, edgeUnderstood: true, sessionsLeft: 0, nextMatch: "game5" })).toBe("find");
    expect(stageFor({ ...fresh, nextMatch: "game5", latestTest: "game4b", proofSeen: true })).toBe("find");
  });
});
