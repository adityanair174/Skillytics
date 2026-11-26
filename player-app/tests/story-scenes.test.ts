import { describe, expect, it } from "vitest";
import { playerView } from "../src/data/match";
import { buildStory } from "../src/data/story";
import { buildScenes, linesAt, sceneForFrame } from "../src/data/storyScenes";
import type { MatchData } from "../src/data/types";
import { data } from "./fixture";

const view = playerView(data, "p8");
if (!view) throw new Error("fixture player p8 missing");
const frames = buildStory(data, view);
const scenes = buildScenes(data, view, frames, { matchNo: 1 });

/** The same match, as if it had been a whole one: the story should read in minutes. */
function asLongMatch(d: MatchData, seconds: number): MatchData {
  return { ...d, bundle: { ...d.bundle, match: { ...d.bundle.match, duration_s: seconds } } };
}

describe("the staged story", () => {
  it("opens on the slate, in the dark, and ends where the next match begins", () => {
    expect(scenes[0].id).toBe("open");
    expect(scenes[0].beats[0].cue.light).toBe(0);
    expect(scenes[0].beats[0].kicker).toMatch(/1:30/);
    const last = scenes[scenes.length - 1];
    expect(last.id).toBe("next");
    expect(last.enter).toBe("portal-out");
    expect(last.beats[last.beats.length - 1].cta).toBe("end");
  });

  it("tells the frames in buildStory's order, so deep links land on the right scene", () => {
    const order = scenes.map((s) => s.frame);
    expect([...order].sort((a, b) => a - b)).toEqual(order);
    const moment = frames.findIndex((f) => f.kind === "moment");
    expect(scenes[sceneForFrame(scenes, moment)].id).toBe("moment");
    expect(sceneForFrame(scenes, 0)).toBe(0);
    expect(sceneForFrame(scenes, 99)).toBe(scenes.length - 1);
  });

  it("gives each scene its own way in", () => {
    const enters = Object.fromEntries(scenes.map((s) => [s.id, s.enter]));
    expect(enters.open).toBe("daybreak");
    expect(enters.game).toBe("wash");
    expect(enters.moment).toBe("slam");
    expect(enters.rhythm).toBe("line");
  });

  it("puts the ball's call on the board only when the report shows who had more", () => {
    const withCall = (status: "directional" | "withheld", call: "team_a" | "team_b" | null): MatchData => ({
      ...data,
      bundle: { ...data.bundle, possession: { status, call, share: null, segments: [] } },
    });
    const shown = withCall("directional", view.report.team);
    const ball = buildScenes(shown, view, buildStory(shown, view), { matchNo: 1 }).find((s) => s.id === "ball");
    const flaps = ball?.beats.find((b) => b.flaps)?.flaps;
    expect(flaps?.value).toBe(data.bundle.teams[view.report.team].name.toUpperCase());
    expect(flaps?.tone).toBe("yours");
    expect(ball?.enter).toBe("flaps");

    const held = withCall("withheld", null);
    const quiet = buildScenes(held, view, buildStory(held, view), { matchNo: 1 });
    expect(quiet.flatMap((s) => s.beats).some((b) => b.flaps)).toBe(false);
  });

  it("lets the moment and the ball spells open the real footage", () => {
    for (const id of ["moment", "ball"] as const) {
      const scene = scenes.find((s) => s.id === id);
      if (!scene) continue;
      expect(scene.beats.some((b) => b.cta === "show-me")).toBe(true);
      expect(frames[scene.frame].clips.length).toBeGreaterThan(0);
    }
  });

  it("never shows a touch, pass or tackle number", () => {
    const words = scenes.flatMap((s) => s.beats).map((b) => [b.kicker, b.lead, b.lit, b.sub].join(" ")).join(" ");
    expect(words).not.toMatch(/\d+\s*(touches|passes|tackles)/i);
  });

  it("only piles up pitch lengths when there are at least two of them", () => {
    const rhythm = scenes.find((s) => s.id === "rhythm");
    const lengths = rhythm?.beats.find((b) => b.cue.lengths > 0);
    const metres = data.bundle.players.find((p) => p.key === "p8")!.metrics.distance.value as number;
    expect(Boolean(lengths)).toBe(Math.round(metres / data.bundle.match.field.length_m) >= 2);
  });

  it("reads a whole match in minutes", () => {
    const long = asLongMatch(data, 1465.6);
    const longFrames = buildStory(long, view);
    expect(longFrames[0].lead).toBe("24 minutes of Game 4.");
    expect(longFrames[0].short.split(" ").length).toBeLessThanOrEqual(6);
    expect(buildScenes(long, view, longFrames, { matchNo: 3 })[0].beats[0].kicker).toMatch(/24:25/);
  });

  it("builds a scene's words line by line, starting afresh where a beat says so", () => {
    const open = scenes[0];
    const lines = linesAt(open, open.beats.length - 1);
    expect(lines.some((l) => l.text === "We found you.")).toBe(true);
    expect(lines.some((l) => l.text === open.beats[1].lead)).toBe(false);
    const game = scenes.find((s) => s.id === "game")!;
    expect(linesAt(game, 1).filter((l) => l.part === "lead" || l.part === "lit")).toHaveLength(2);
  });

  it("numbers your line of matches from this one", () => {
    const next = buildScenes(data, view, frames, { matchNo: 4 }).find((s) => s.id === "next")!;
    expect(next.beats[0].kicker).toBe("MATCH 04");
    expect(next.beats[1].kicker).toMatch(/^MATCH 05/);
  });
});
