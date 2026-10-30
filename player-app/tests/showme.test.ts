import { describe, expect, it } from "vitest";
import { bundle, data } from "./fixture";
import type { EdgeId } from "../src/data/edge";
import { playerView } from "../src/data/match";
import { replayHref } from "../src/data/replay";
import { showMeClips, showMeLines, suggestedTarget } from "../src/lib/showme";

const field = bundle.match.field;
const views = bundle.players.map((p) => playerView(data, p.key)).filter((v) => v !== null);
const p8 = playerView(data, "p8")!;
const dist = (a: { x: number; y: number }, b: { x: number; y: number }) => Math.hypot(a.x - b.x, a.y - b.y);

describe("the run to try", () => {
  it("goes towards the ball and stops about five metres short of it", () => {
    const me = { x: 18, y: 13 };
    const ball = { x: 22, y: 25 };
    const to = suggestedTarget(p8.edge, field, me, ball)!;
    expect(dist(to, ball)).toBeCloseTo(5, 5);
    expect(dist(to, ball)).toBeLessThan(dist(me, ball));
  });

  it("is still a real step when you're already close, and stays on the pitch", () => {
    const close = suggestedTarget(p8.edge, field, { x: 10, y: 20 }, { x: 10, y: 23 })!;
    expect(dist(close, { x: 10, y: 20 })).toBeCloseTo(2, 5);
    const edgeOfPitch = suggestedTarget(p8.edge, field, { x: 1, y: 26 }, { x: -3, y: 40 })!;
    expect(edgeOfPitch.x).toBeGreaterThanOrEqual(0.5);
    expect(edgeOfPitch.y).toBeLessThanOrEqual(field.width_m - 0.5);
  });

  it("has nowhere to go when you're on the ball already", () => {
    expect(suggestedTarget(p8.edge, field, { x: 10, y: 20 }, { x: 10.2, y: 20.1 })).toBeNull();
  });

  it("holds the middle for the outlet edge", () => {
    const outlet = { ...p8.edge, id: "hold-the-outlet" as EdgeId };
    expect(suggestedTarget(outlet, field, { x: 12, y: 24 }, { x: 14, y: 26 })).toEqual({ x: 12, y: field.width_m / 2 });
  });
});

describe("Show me what you mean, on Game 4", () => {
  it("walks the edge's own evidence clips, each with your real path and the ball's", () => {
    const clips = showMeClips(data, p8);
    expect(p8.edge.id).toBe("show-for-ball");
    expect(clips.map((c) => c.title)).toEqual(p8.edge.evidence.map((e) => e.label));
    for (const c of clips) {
      expect(c.path.length).toBeGreaterThan(1);
      expect(c.ball.length).toBeGreaterThan(1);
      expect(c.passFrom).not.toBeNull();
      expect(c.to).not.toBeNull();
      // the ghost ends up nearer the ball than you were
      expect(dist(c.to!, c.passFrom!)).toBeLessThan(dist(c.from, c.passFrom!));
    }
  });

  it("starts the ghost where you were when the clip began", () => {
    for (const c of showMeClips(data, p8)) expect(dist(c.from, c.path[0])).toBeLessThan(2);
  });

  it("leaves the ball out of edges that aren't about the ball", () => {
    for (const view of views.filter((v) => v.edge.id !== "show-for-ball" && v.edge.id !== "hold-the-outlet")) {
      for (const c of showMeClips(data, view)) {
        expect(c.ball).toEqual([]);
        expect(c.passFrom).toBeNull();
      }
    }
  });

  it("frames it as an experiment, never as what you should have done", () => {
    const ids: EdgeId[] = ["show-for-ball", "hold-the-outlet", "through-middle", "wide-angle", "other-end", "busy-fifteen", "baseline"];
    for (const id of ids) {
      const lines = showMeLines({ ...p8.edge, id });
      for (const line of Object.values(lines)) expect(line).not.toMatch(/should|wrong|mistake/i);
    }
  });

  it("links straight to the walkthrough", () => {
    expect(replayHref("game4", { edge: true })).toBe("/replay/game4?edge=1");
  });
});
