import { describe, expect, it } from "vitest";
import { bundle, data } from "./fixture";
import { type LogEntry, entriesFor, workSummary } from "../src/data/log";
import { playerView } from "../src/data/match";
import { frameIndex } from "../src/data/story";
import { blockIdFor } from "../src/data/training";
import { movementShown } from "../src/data/trust";

const views = bundle.players.map((p) => playerView(data, p.key)).filter((v) => v !== null);

describe("pictures of a player's movement follow the movement map's gate", () => {
  it("are shown when the map is estimated and held back when it is withheld", () => {
    for (const view of views) {
      expect(movementShown(view.report)).toBe(view.report.metrics.movement_heatmap.status !== "withheld");
      const held = { ...view.report, metrics: { ...view.report.metrics, movement_heatmap: { ...view.report.metrics.movement_heatmap, status: "withheld" as const } } };
      expect(movementShown(held)).toBe(false);
    }
  });
});

describe("one device, several players", () => {
  it("gives every player their own training block, even with the same edge", () => {
    const ids = views.map((v) => blockIdFor(bundle.match.id, v));
    expect(new Set(ids).size).toBe(ids.length);
    for (const v of views) expect(blockIdFor(bundle.match.id, v)).toContain(`:${v.report.key}:`);
  });

  it("never shows one player's practice log to another", () => {
    const entry = (player: string, kind: LogEntry["kind"], blockId?: string): LogEntry => ({
      id: `${player}-${kind}-${blockId ?? "x"}`,
      player,
      day: "2026-10-03",
      at: "2026-10-03T10:00:00.000Z",
      kind,
      blockId,
      sessionId: kind === "session" ? "s1" : undefined,
      title: "x",
      minutes: 10,
    });
    const entries = [entry("p8", "session", "game4:p8:show-for-ball"), entry("p2", "session", "game4:p2:show-for-ball"), entry("p2", "other")];
    expect(entriesFor(entries, "p8").map((e) => e.player)).toEqual(["p8"]);
    expect(workSummary(entries, "game4:p8:show-for-ball", "p8")).toEqual({ sessions: 1, other: 0, minutes: 10 });
    expect(entriesFor(entries, null)).toEqual([]);
  });
});

describe("deep links into a story", () => {
  it("land on a frame that exists", () => {
    expect(frameIndex("999", 9)).toBe(8);
    expect(frameIndex("3", 9)).toBe(2);
    expect(frameIndex(null, 9)).toBe(0);
    expect(frameIndex("0", 9)).toBe(0);
    expect(frameIndex("-4", 9)).toBe(0);
    expect(frameIndex("frame", 9)).toBe(0);
    expect(frameIndex("2.7", 9)).toBe(1);
    expect(frameIndex("5", 0)).toBe(0);
  });
});
