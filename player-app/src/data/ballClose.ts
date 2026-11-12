import type { Ball } from "./types";

// You and the ball, from positions alone.
//
// Touches, passes and tackles need us to know who touched the ball, and that is not yet
// good enough to show. How far you were from the ball needs only where you were and where
// the ball was, both of which the cameras track directly. So this is what we can say
// honestly today: how much of the match you spent near the ball, second by second.

/** "near the ball" is within this many metres */
export const NEAR_M = 5;
/** below this many seconds of seeing both, we say nothing */
export const MIN_BOTH_SEEN_S = 15;
/** a second counts when at least this share of its samples has both you and the ball */
const MIN_SHARE = 0.3;

export interface BallSecond {
  /** the second's start, seconds */
  t: number;
  /** metres from you to the ball in that second (the median), or null where we lost either */
  dist: number | null;
}

export interface BallCloseness {
  seconds: BallSecond[];
  /** seconds in which we saw both you and the ball */
  bothSeenS: number;
  /** of those, the seconds you were within NEAR_M of it */
  nearS: number;
  /** the second you were closest, or null */
  closest: { t: number; dist: number } | null;
}

/** Your distance to the ball one second at a time; null when we saw you both for too little of the match. */
export function ballCloseness(track: { x: Float32Array; y: Float32Array }, ball: Ball, hz: number, duration: number): BallCloseness | null {
  const seconds: BallSecond[] = [];
  let bothSeenS = 0;
  let nearS = 0;
  let closest: { t: number; dist: number } | null = null;
  const n = Math.min(track.x.length, ball.x.length);
  for (let t = 0; t < Math.floor(duration); t++) {
    const from = Math.round(t * hz);
    const to = Math.min(n, Math.round((t + 1) * hz));
    const dists: number[] = [];
    for (let i = from; i < to; i++) {
      const d = Math.hypot(track.x[i] - ball.x[i], track.y[i] - ball.y[i]);
      if (Number.isFinite(d)) dists.push(d);
    }
    if (to <= from || dists.length < Math.max(1, (to - from) * MIN_SHARE)) {
      seconds.push({ t, dist: null });
      continue;
    }
    dists.sort((a, b) => a - b);
    const dist = dists[Math.floor(dists.length / 2)];
    seconds.push({ t, dist });
    bothSeenS += 1;
    if (dist <= NEAR_M) nearS += 1;
    if (!closest || dist < closest.dist) closest = { t, dist };
  }
  if (bothSeenS < MIN_BOTH_SEEN_S) return null;
  return { seconds, bothSeenS, nearS, closest };
}
