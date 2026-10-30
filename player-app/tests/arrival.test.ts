import { describe, expect, it } from "vitest";
import { bundle, data } from "./fixture";
import { ARRIVE_AT, SETTLED_AT, trailExtent } from "../src/lib/arrival";
import { type Mat3, type Pt, fitHomography, fitRobust, invert, project } from "../src/lib/homography";
import { positionAt } from "../src/data/load";

const H: Mat3 = [0.02, 0.004, -3, -0.001, 0.05, -2, 0.00001, 0.0009, 1];
const grid: Pt[] = [];
for (let x = 100; x <= 1500; x += 350) for (let y = 150; y <= 650; y += 125) grid.push({ x, y });

describe("the camera-to-pitch mapping", () => {
  it("recovers a known mapping from its points, and inverts", () => {
    const fit = fitHomography(grid, grid.map((p) => project(H, p)!))!;
    for (const p of grid) {
      const q = project(fit, p)!;
      const r = project(H, p)!;
      expect(Math.hypot(q.x - r.x, q.y - r.y)).toBeLessThan(1e-6);
    }
    const inv = invert(fit)!;
    const back = project(inv, project(fit, { x: 640, y: 320 })!)!;
    expect(back.x).toBeCloseTo(640, 6);
    expect(back.y).toBeCloseTo(320, 6);
  });

  it("shrugs off a tracker slip", () => {
    const dst = grid.map((p) => project(H, p)!);
    dst[3] = { x: dst[3].x + 9, y: dst[3].y - 7 };
    const fit = fitRobust(grid, dst)!;
    expect(fit.used).toBe(grid.length - 1);
    expect(fit.median).toBeLessThan(1e-6);
  });

  it("needs four points", () => {
    expect(fitHomography(grid.slice(0, 3), grid.slice(0, 3))).toBeNull();
  });

  it("fits Game 4's frame from the players' feet to within a metre or so", () => {
    const { claim } = bundle;
    const src: Pt[] = [];
    const dst: Pt[] = [];
    for (const person of claim.people) {
      const at = positionAt(data.byKey.get(person.key)!, claim.t, data.hz);
      if (!at) continue;
      src.push({ x: (person.box[0] + person.box[2]) / 2, y: person.box[3] });
      dst.push({ x: at[0], y: at[1] });
    }
    const fit = fitRobust(src, dst)!;
    expect(fit.used).toBeGreaterThanOrEqual(5);
    expect(fit.median).toBeLessThan(1.5);
  });
});

describe("the arrival's trail", () => {
  it("grows out of the found moment and covers the whole game once it settles", () => {
    const full = 60.8;
    let prev = 0;
    for (let t = 0; t <= SETTLED_AT + 1; t += 0.1) {
      const e = trailExtent(t, full);
      expect(e).toBeGreaterThanOrEqual(prev - 1e-9);
      prev = e;
    }
    expect(trailExtent(0.5, full)).toBe(0);
    expect(trailExtent(ARRIVE_AT, full)).toBeCloseTo(10, 5);
    expect(trailExtent(SETTLED_AT, full)).toBeCloseTo(full, 5);
  });
});
