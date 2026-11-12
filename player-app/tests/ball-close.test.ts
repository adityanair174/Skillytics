import { describe, expect, it } from "vitest";
import { MIN_BOTH_SEEN_S, NEAR_M, ballCloseness } from "../src/data/ballClose";

const hz = 10;
const line = (n: number, at: (i: number) => number) => Float32Array.from({ length: n }, (_, i) => at(i));

describe("you and the ball, from positions alone", () => {
  it("counts the seconds you were near the ball, out of the seconds we saw you both", () => {
    const n = 40 * hz;
    // you stand still; the ball is 2 m away for 10 s, then 20 m away
    const track = { x: line(n, () => 10), y: line(n, () => 10) };
    const ball = { x: line(n, (i) => (i < 10 * hz ? 12 : 30)), y: line(n, () => 10), measured: new Uint8Array(n).fill(1) };
    const close = ballCloseness(track, ball, hz, 40);
    expect(close?.bothSeenS).toBe(40);
    expect(close?.nearS).toBe(10);
    expect(close?.closest?.dist).toBeCloseTo(2);
    expect(NEAR_M).toBe(5);
  });

  it("leaves a gap where the ball or the player was lost, and never counts it", () => {
    const n = 40 * hz;
    const track = { x: line(n, () => 10), y: line(n, () => 10) };
    const ball = { x: line(n, (i) => (i >= 20 * hz && i < 30 * hz ? Number.NaN : 12)), y: line(n, () => 10), measured: new Uint8Array(n).fill(1) };
    const close = ballCloseness(track, ball, hz, 40);
    expect(close?.bothSeenS).toBe(30);
    expect(close?.seconds[25].dist).toBeNull();
    expect(close?.nearS).toBe(30);
  });

  it("says nothing when we saw you both for too little of the match", () => {
    const n = 40 * hz;
    const track = { x: line(n, (i) => (i < (MIN_BOTH_SEEN_S - 1) * hz ? 10 : Number.NaN)), y: line(n, () => 10) };
    const ball = { x: line(n, () => 12), y: line(n, () => 10), measured: new Uint8Array(n).fill(1) };
    expect(ballCloseness(track, ball, hz, 40)).toBeNull();
  });
});
