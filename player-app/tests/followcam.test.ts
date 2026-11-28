import { describe, expect, it } from "vitest";
import { type Box, type Cam, type Footage, autoCameras } from "../src/data/replay";
import { MIN_WINDOW, cropFor, fitWindow, planShot, seenShare, shotAt } from "../src/lib/followcam";

const FRAME: [number, number] = [1920, 1080];
const PORTRAIT = 375 / 812;

/** Footage built from a function of the sample: where the player's box is in each camera (null = unseen). */
function footageOf(n: number, at: (i: number) => Partial<Record<Cam, Box | null>>): Footage {
  const boxes = { left: new Int16Array(4 * n).fill(-1), right: new Int16Array(4 * n).fill(-1) };
  for (let i = 0; i < n; i++) {
    const cams = at(i);
    for (const cam of ["left", "right"] as Cam[]) {
      const b = cams[cam];
      if (b) boxes[cam].set(b.map(Math.round), 4 * i);
    }
  }
  return { hz: 10, frame: FRAME, src: { left: "l.mp4", right: "r.mp4" }, label: { left: "L", right: "R" }, boxes, auto: autoCameras(boxes, n, FRAME), n };
}

const runner = (x: number, y = 600, tall = 60): Box => [x - 12, y - tall, x + 12, y];
const inside = (box: Box, c: { x: number; y: number; w: number; h: number }) =>
  box[0] >= c.x - 0.5 && box[2] <= c.x + c.w + 0.5 && box[1] >= c.y - 0.5 && box[3] <= c.y + c.h + 0.5;

describe("the window around a player", () => {
  it("has the screen's shape and stays inside the frame, sliding at the edges", () => {
    const c = cropFor([4, 500, 30, 560], FRAME, PORTRAIT, "follow");
    expect(c.w / c.h).toBeCloseTo(PORTRAIT, 5);
    expect(c.x).toBe(0);
    expect(c.y).toBeGreaterThanOrEqual(0);
    expect(c.y + c.h).toBeLessThanOrEqual(FRAME[1] + 1e-6);
  });

  it("is never tighter than the footage can take, and wide means the whole height", () => {
    expect(cropFor(runner(900, 400, 20), FRAME, PORTRAIT, "close").h).toBe(MIN_WINDOW);
    expect(cropFor(runner(900), FRAME, PORTRAIT, "wide").h).toBe(FRAME[1]);
  });

  it("fits a landscape screen without squashing it", () => {
    const c = fitWindow(960, 540, 5000, FRAME, 2.4);
    expect(c.w).toBe(FRAME[0]);
    expect(c.w / c.h).toBeCloseTo(2.4, 5);
  });
});

describe("a planned shot", () => {
  it("glides with a runner and always keeps them in the window", () => {
    const f = footageOf(120, (i) => ({ left: runner(300 + i * 10) }));
    const plan = planShot(f, 1, 10, PORTRAIT)!;
    let last = -1;
    for (let t = 1; t <= 10; t += 0.1) {
      const s = shotAt(plan, f, t);
      expect(s.cam).toBe("left");
      expect(s.box).not.toBeNull();
      expect(inside(s.box!, s.crop)).toBe(true);
      const centre = s.crop.x + s.crop.w / 2;
      expect(centre).toBeGreaterThanOrEqual(last - 0.5);
      last = centre;
    }
  });

  it("leaves a little room ahead of the runner", () => {
    const f = footageOf(120, (i) => ({ left: runner(300 + i * 12) }));
    const plan = planShot(f, 1, 10, PORTRAIT)!;
    const s = shotAt(plan, f, 5);
    const player = (s.box![0] + s.box![2]) / 2;
    expect(s.crop.x + s.crop.w / 2).toBeGreaterThan(player);
  });

  it("cuts to the other camera, never pans across", () => {
    // left sees the player for 6 s, then only the right camera does
    const f = footageOf(120, (i) => (i < 60 ? { left: runner(1500) } : { right: runner(400) }));
    const plan = planShot(f, 2, 10, PORTRAIT)!;
    expect(shotAt(plan, f, 4).cam).toBe("left");
    expect(shotAt(plan, f, 8).cam).toBe("right");
    const right = shotAt(plan, f, 8);
    expect(inside(right.box!, right.crop)).toBe(true);
    // just after the cut the window is already on the right camera's player, not halfway from the left one
    const cut = plan.cam.findIndex((c) => c === "right");
    const firstRight = shotAt(plan, f, (plan.i0 + cut) / f.hz + 0.01);
    expect(firstRight.crop.x + firstRight.crop.w / 2).toBeLessThan(900);
  });

  it("holds through a moment the cameras lose the player, then finds them again", () => {
    const f = footageOf(120, (i) => (i >= 40 && i < 50 ? {} : { left: runner(600 + i * 4) }));
    const plan = planShot(f, 2, 9, PORTRAIT)!;
    const lost = shotAt(plan, f, 4.5);
    expect(lost.box).toBeNull();
    expect(lost.cam).toBe("left");
    expect(Number.isFinite(lost.crop.x)).toBe(true);
    expect(shotAt(plan, f, 6).box).not.toBeNull();
  });

  it("isn't planned for a stretch neither camera saw", () => {
    const f = footageOf(60, () => ({}));
    expect(planShot(f, 1, 4, PORTRAIT)).toBeNull();
  });

  it("knows how much of a stretch the player was in view", () => {
    const f = footageOf(100, (i) => (i < 50 ? { left: runner(800) } : {}));
    expect(seenShare(f, 0, 9.9)).toBeCloseTo(0.5, 1);
  });
});
