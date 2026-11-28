import { describe, expect, it } from "vitest";
import { MAX_SEGMENTS, exposureSegments } from "../src/components/Exposure";

// The fingerprint used to redraw every sample of the match on every frame of its draw-in
// (14,656 on QF-1, twice, blurred per stroke): about 3 s a frame. These pin the thinning that
// keeps a whole match to what the canvas can show.

function track(n: number, gapAt: number[] = []) {
  const x = new Float32Array(n);
  const y = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    x[i] = 10 + 8 * Math.sin(i / 50);
    y[i] = 10 + 6 * Math.cos(i / 70);
  }
  for (const i of gapAt) {
    x[i] = Number.NaN;
    y[i] = Number.NaN;
  }
  return { x, y };
}

describe("the fingerprint's segments", () => {
  it("keep every sample of a short clip", () => {
    const t = track(900);
    const seg = exposureSegments(t, new Float32Array(900).fill(2));
    expect(seg.n).toBe(899);
  });

  it("thin a whole match to what the canvas can show", () => {
    const n = 14656;
    const seg = exposureSegments(track(n), new Float32Array(n).fill(2));
    expect(seg.n).toBeLessThanOrEqual(MAX_SEGMENTS);
    expect(seg.n).toBeGreaterThan(MAX_SEGMENTS * 0.9);
  });

  it("never bridge a moment the cameras lost the player, even inside a thinned stride", () => {
    const n = 14656;
    const t = track(n, [5001]);
    const seg = exposureSegments(t, new Float32Array(n).fill(2));
    for (let i = 0; i < seg.n; i++) {
      expect(Number.isFinite(seg.x0[i]) && Number.isFinite(seg.x1[i])).toBe(true);
    }
    expect(seg.n).toBeLessThan(exposureSegments(track(n), new Float32Array(n).fill(2)).n);
  });

  it("keep a sprint bright even when it falls between the samples kept", () => {
    const n = 14656;
    const speed = new Float32Array(n).fill(1);
    speed[2001] = 7; // one fast sample, inside a stride
    const seg = exposureSegments(track(n), speed);
    let brightest = 0;
    for (let i = 0; i < seg.n; i++) brightest = Math.max(brightest, seg.level[i]);
    expect(brightest).toBe(7);
    for (let i = 0; i < seg.n; i++) {
      expect(seg.level[i]).toBeGreaterThanOrEqual(0);
      expect(seg.level[i]).toBeLessThanOrEqual(7);
    }
  });
});
