import { describe, expect, it } from "vitest";
import { type SceneTiming, TRANSITION_S, advance, atEnd, back, createEngine, jump, stepEngine, transitionProgress } from "../src/lib/storyEngine";

const scenes: SceneTiming[] = [
  { enter: "daybreak", beats: [{ dur: 1, hold: 1 }, { dur: 2, hold: 1 }] },
  { enter: "wash", beats: [{ dur: 1, hold: 2 }] },
  { enter: "portal-out", beats: [{ dur: 1, hold: 1 }, { dur: 1, hold: 1 }] },
];

/** run `seconds` of frames at 60 fps */
function run(e: ReturnType<typeof createEngine>, seconds: number, auto = true) {
  for (let t = 0; t < seconds; t += 1 / 60) stepEngine(e, scenes, 1 / 60, { auto });
  return e;
}

describe("story engine", () => {
  it("builds the current beat over its duration, then waits its hold before moving on", () => {
    const e = createEngine(scenes);
    run(e, 0.5);
    expect(e.p[0]).toBeGreaterThan(0.45);
    expect(e.p[0]).toBeLessThan(0.55);
    run(e, 0.6);
    expect(e.p[0]).toBe(1);
    expect(e.beat).toBe(0);
    run(e, 1);
    expect(e.beat).toBe(1);
  });

  it("a tap reveals the next beat in the same scene, and earlier beats catch up", () => {
    const e = createEngine(scenes);
    run(e, 0.1, false);
    advance(e, scenes);
    expect(e.beat).toBe(1);
    run(e, 0.4, false);
    expect(e.p[0]).toBe(1);
    expect(e.scene).toBe(0);
  });

  it("changes scene through the next scene's transition, switching halfway", () => {
    const e = createEngine(scenes, 0, 1);
    advance(e, scenes);
    expect(e.trans?.name).toBe("wash");
    expect(e.scene).toBe(0);
    run(e, TRANSITION_S.wash * 0.4, false);
    expect(e.scene).toBe(0);
    run(e, TRANSITION_S.wash * 0.2, false);
    expect(e.scene).toBe(1);
    expect(e.beat).toBe(0);
    run(e, TRANSITION_S.wash, false);
    expect(e.trans).toBeNull();
  });

  it("hurries a running transition when tapped, instead of queueing another", () => {
    const e = createEngine(scenes, 0, 1);
    advance(e, scenes);
    advance(e, scenes);
    expect(e.trans?.speed).toBeGreaterThan(1);
    run(e, TRANSITION_S.wash / 3, false);
    expect(e.trans).toBeNull();
    expect(e.scene).toBe(1);
  });

  it("does not move on by itself while the next scene is still behind the cut", () => {
    const e = createEngine(scenes, 0, 1);
    advance(e, scenes);
    const half = TRANSITION_S.wash / 2;
    run(e, half * 0.9);
    expect(e.scene).toBe(0);
    expect(transitionProgress(e)).toBeGreaterThan(0.4);
  });

  it("goes back across a scene into its last beat, already built", () => {
    const e = createEngine(scenes, 1, 0);
    back(e, scenes);
    expect(e.trans?.reverse).toBe(true);
    expect(e.trans?.name).toBe("wash");
    run(e, TRANSITION_S.wash, false);
    expect(e.scene).toBe(0);
    expect(e.beat).toBe(1);
    expect(e.p).toEqual([1, 1]);
  });

  it("unbuilds a later beat when going back within a scene", () => {
    const e = createEngine(scenes, 2, 1);
    run(e, 1.2, false);
    expect(e.p[1]).toBe(1);
    back(e, scenes);
    run(e, 0.2, false);
    expect(e.beat).toBe(0);
    expect(e.p[1]).toBeLessThan(0.6);
  });

  it("waits at the last beat of the last scene", () => {
    const e = createEngine(scenes, 2, 1);
    run(e, 10);
    expect(atEnd(e, scenes)).toBe(true);
    advance(e, scenes);
    expect(e.trans).toBeNull();
    expect(atEnd(e, scenes)).toBe(true);
  });

  it("reduced motion: builds and cuts at once, but still rests on each beat", () => {
    const e = createEngine(scenes, 0, 1);
    advance(e, scenes);
    stepEngine(e, scenes, 1 / 60, { auto: true, instant: true });
    expect(e.trans).toBeNull();
    expect(e.scene).toBe(1);
    expect(e.p[0]).toBe(1);
    expect(e.beat).toBe(0);
  });

  it("jumps straight to a scene for deep links, clamped", () => {
    const e = createEngine(scenes);
    jump(e, scenes, 9);
    expect(e.scene).toBe(2);
    expect(e.trans).toBeNull();
    expect(createEngine(scenes, -3).scene).toBe(0);
  });
});
