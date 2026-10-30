import { describe, expect, it } from "vitest";
import { autoCameras, boxAt, replayHref } from "../src/data/replay";

const FRAME: [number, number] = [1920, 1080];

/** n samples of one camera, with boxes where `rows` gives them. */
function track(n: number, rows: Record<number, [number, number, number, number]>): Int16Array {
  const out = new Int16Array(4 * n).fill(-1);
  for (const [i, box] of Object.entries(rows)) out.set(box, 4 * Number(i));
  return out;
}

describe("the player's box in the footage", () => {
  it("eases between samples and is null where the camera can't see them", () => {
    const b = track(4, { 0: [100, 100, 140, 200], 1: [200, 100, 240, 200] });
    expect(boxAt(b, 0, 10)).toEqual([100, 100, 140, 200]);
    expect(boxAt(b, 0.05, 10)?.[0]).toBeCloseTo(150);
    expect(boxAt(b, 0.3, 10)).toBeNull();
  });
});

describe("choosing a camera", () => {
  it("follows the camera that can see you, and doesn't flicker on a short preference", () => {
    const n = 30;
    const big: [number, number, number, number] = [800, 300, 860, 500];
    const small: [number, number, number, number] = [800, 300, 830, 380];
    const left: Record<number, [number, number, number, number]> = {};
    const right: Record<number, [number, number, number, number]> = {};
    for (let i = 0; i < n; i++) {
      left[i] = big;
      right[i] = i >= 10 && i < 14 ? [800, 300, 870, 560] : small; // right briefly better
    }
    const cams = autoCameras({ left: track(n, left), right: track(n, right) }, n, FRAME);
    expect(new Set(cams)).toEqual(new Set(["left"]));
  });

  it("switches at once when the current camera loses you", () => {
    const n = 10;
    const box: [number, number, number, number] = [800, 300, 860, 500];
    const left: Record<number, typeof box> = { 0: box, 1: box, 2: box };
    const right: Record<number, typeof box> = {};
    for (let i = 0; i < n; i++) right[i] = [800, 300, 830, 380];
    const cams = autoCameras({ left: track(n, left), right: track(n, right) }, n, FRAME);
    expect(cams.slice(0, 3)).toEqual(["left", "left", "left"]);
    expect(cams[3]).toBe("right");
  });
});

describe("Show me links", () => {
  it("carry moments, or windows with a caption, or a second", () => {
    expect(replayHref("game4", { moments: ["fastest-48"] })).toBe("/replay/game4?m=fastest-48");
    expect(new URLSearchParams(replayHref("game4", { moments: ["a", "b"] }).split("?")[1]).get("ms")).toBe("a,b");
    const w = new URLSearchParams(replayHref("game4", { windows: [{ start: 1.12, end: 3.6 }], label: "Ball near" }).split("?")[1]);
    expect(w.get("w")).toBe("1.1-3.6");
    expect(w.get("label")).toBe("Ball near");
    expect(replayHref("game4", { t: 48.44 })).toBe("/replay/game4?t=48.4");
  });
});
