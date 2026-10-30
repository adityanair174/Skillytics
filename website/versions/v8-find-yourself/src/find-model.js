// "Find yourself in the game", as data: what the pinned scene shows at scroll progress p,
// the moment to freeze on, which player a tap lands on, and a player's path.
// No DOM here, so the tests can import it.

import { chaikin } from '../../../src/modules/replay.js';
import { lerp, ramp } from '../../../src/modules/timeline.js';

// If you don't pick yourself, the story follows an example player: tracked without a
// break for most of the clip. The page never presents that example as the visitor.
export const SUGGESTED = 9;
// Past this point, with nobody picked, the story continues with the example player.
export const AUTO_PICK_AT = 0.59;
// Where each step starts; before the first is the opening line.
export const STEPS = [0.17, 0.29, 0.39, 0.59, 0.75, 0.88];
// From here on the scene shows an illustration, not the real match.
export const ILLUSTRATED_FROM = STEPS[4];

// What the scene shows at progress p (0..1). `start` and `freeze` are keyframes: the
// match plays from one to the other, then holds while you find yourself.
export function findFrame(p, { start, freeze }) {
  return {
    // Desktop starts on the question alone. The pitch then arrives from the right
    // as that question leaves, and is fully settled for the first numbered beat.
    pitchReveal: ramp(p, 0.1, 0.18),
    lines: ramp(p, 0.1, 0.18),
    crowd: ramp(p, 0.15, 0.21),
    kf: lerp(start, freeze, ramp(p, 0.17, 0.29)),
    // rings round every player while you look for yourself
    hint: ramp(p, 0.39, 0.43) * (1 - ramp(p, 0.57, 0.61)),
    // everyone else steps back once you're picked
    others: 1 - ramp(p, 0.59, 0.64),
    tag: ramp(p, 0.59, 0.62) * (1 - ramp(p, 0.72, 0.75)),
    // your game draws itself
    path: ramp(p, 0.61, 0.74),
    // then one thing to try, as an illustration over the dimmed pitch
    overlay: ramp(p, 0.75, 0.79),
    space: ramp(p, 0.77, 0.81),
    ghost: ramp(p, 0.78, 0.85),
    ghostFade: 1 - ramp(p, 0.9, 0.94),
    tryTag: ramp(p, 0.83, 0.86) * (1 - ramp(p, 0.89, 0.91)),
    // and the next match: pass, run, the ball back, "There."
    pass: ramp(p, 0.88, 0.91),
    run: ramp(p, 0.9, 0.95),
    back: ramp(p, 0.95, 0.98),
    there: ramp(p, 0.97, 0.995),
    step: STEPS.filter((at) => p >= at).length,
    illustrated: p >= ILLUSTRATED_FROM,
  };
}

// The moment to freeze on: the busiest keyframe between `from` and `to` (most players
// on the pitch) in which the suggested player is there too.
export function freezeFrame(players, from, to, gid = SUGGESTED) {
  let best = from;
  let most = -1;
  for (let kf = from; kf <= Math.min(to, players.length - 1); kf += 1) {
    const frame = players[kf];
    if (!frame.some(([id]) => id === gid)) continue;
    if (frame.length > most) {
      most = frame.length;
      best = kf;
    }
  }
  return best;
}

// The player under a tap: the nearest dot within `reach` pixels, or null.
export function nearestPlayer(dots, x, y, reach) {
  let found = null;
  let closest = reach;
  for (const dot of dots) {
    const distance = Math.hypot(dot.x - x, dot.y - y);
    if (distance <= closest) {
      closest = distance;
      found = dot.gid;
    }
  }
  return found;
}

// A player's whole path in the clip, broken wherever tracking lost them for longer than
// `maxGap` keyframes, each piece smoothed.
export function pathPieces(track, maxGap = 3) {
  const pieces = [];
  let piece = [];
  for (const point of track.points) {
    if (piece.length && point.kf - piece[piece.length - 1].kf > maxGap) {
      pieces.push(piece);
      piece = [];
    }
    piece.push(point);
  }
  if (piece.length) pieces.push(piece);
  return pieces.filter((part) => part.length > 1).map((part) => chaikin(part, 2));
}
