import { describe, expect, it } from "vitest";
import { allDrills, sessionNeeds } from "../src/data/edge";
import { H, W, buildScene } from "../src/lib/drills";

describe("drills", () => {
  const drills = allDrills();

  it("every drill says what it needs and has a demo", () => {
    expect(drills.length).toBeGreaterThan(20);
    for (const { drill } of drills) {
      expect(drill.needs.length).toBeGreaterThan(0);
      expect(drill.demo.kind).toBeTruthy();
    }
  });

  it("every demo is a valid loop on the training ground", () => {
    for (const { drill } of drills) {
      const scene = buildScene(drill.demo);
      expect(scene.dur).toBeGreaterThan(1);
      for (const track of [scene.player, scene.ball]) {
        if (!track) continue;
        expect(track[0].t).toBe(0);
        expect(track[track.length - 1].t).toBe(1);
        for (let i = 1; i < track.length; i++) expect(track[i].t).toBeGreaterThanOrEqual(track[i - 1].t);
        for (const { p } of track) {
          expect(p[0]).toBeGreaterThanOrEqual(0);
          expect(p[0]).toBeLessThanOrEqual(W);
          expect(p[1]).toBeGreaterThanOrEqual(0);
          expect(p[1]).toBeLessThanOrEqual(H);
        }
      }
      for (const f of scene.flashes) expect(f.t1).toBeGreaterThan(f.t0);
    }
  });

  it("lists a session's kit once, without redundant entries", () => {
    const session = drills.filter((d) => d.block === "show-for-ball" && d.session === "Show for the ball").map((d) => d.drill);
    const needs = sessionNeeds({ id: "s1", when: "Session 1", title: "Show for the ball", drills: session });
    expect(new Set(needs).size).toBe(needs.length);
    expect(needs).not.toContain("2 markers");
    expect(needs).toContain("3 markers");
  });
});
