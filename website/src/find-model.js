// "Find yourself in the game", as data: what the pinned scene shows at scroll progress p,
// the moment to freeze on, which player a tap lands on, and a player's path.
// No DOM here, so the tests can import it.

import { chaikin } from './modules/replay.js';
import { lerp, ramp } from './modules/timeline.js';

// If you don't pick yourself, the story follows an example player: tracked without a
// break for most of the clip. The page never presents that example as the visitor.
export const SUGGESTED = 9;
// Past this point, with nobody picked, the story continues with the example player.
export const AUTO_PICK_AT = 0.59;
// Where each step starts; before the first is the opening line.
export const STEPS = [0.17, 0.27, 0.39, 0.59, 0.75, 0.88];
// From here on the scene shows an illustration, not the real match.
export const ILLUSTRATED_FROM = STEPS[4];
// The camera has risen to the match view by here, before anyone can be picked.
export const RISEN_AT = 0.36;
// 06 Next game: from here the camera comes back down to the pitch for your next match.
export const NEXT_GAME_AT = STEPS[5];

// Under the opening line the match plays on its own, in real time; from here scroll
// takes over the match clock, carrying on from wherever it had got to.
export const PLAYS_ON_ITS_OWN_UNTIL = 0.04;

// What the scene shows at progress p (0..1). `start` and `freeze` are keyframes: the
// match plays from one to the other, then holds while you find yourself. `idle` is how
// many keyframes it played on its own under the opening line.
export function findFrame(p, { start, freeze, idle = 0 }) {
  return {
    // The opening line sits over a drawing of the pitch on match day, players and all.
    // As the line leaves, the drawing moves across to make room for the words.
    stage: ramp(p, 0.1, 0.2),
    lines: 1,
    crowd: 1,
    // 01 Play: the two cameras switch on, and each shows the half it films
    lit: ramp(p, 0.12, 0.17),
    cover: ramp(p, 0.17, 0.25) * (1 - ramp(p, 0.29, RISEN_AT)),
    // 02 Your match: the camera rises until it looks straight down, the match view;
    // 06 Next game: it comes back down to the pitch, where the cameras film again
    rise: ramp(p, 0.27, RISEN_AT) * (1 - ramp(p, NEXT_GAME_AT, NEXT_GAME_AT + 0.05)),
    kf: lerp(start + idle, freeze, ramp(p, PLAYS_ON_ITS_OWN_UNTIL, RISEN_AT)),
    // rings round every player while you look for yourself
    hint: ramp(p, 0.39, 0.43) * (1 - ramp(p, 0.57, 0.61)),
    // everyone else steps back once you're picked
    others: 1 - ramp(p, 0.59, 0.64),
    tag: ramp(p, 0.59, 0.62) * (1 - ramp(p, 0.72, 0.75)),
    // your game draws itself
    path: ramp(p, 0.61, 0.74),
    // the open space at that moment shows up around your path, with everyone else back, faintly
    spaces: ramp(p, 0.68, 0.71) * (1 - ramp(p, 0.75, 0.78)),
    // then one thing to try, as an illustration over the dimmed pitch
    overlay: ramp(p, 0.75, 0.79),
    space: ramp(p, 0.77, 0.81),
    ghost: ramp(p, 0.78, 0.85),
    ghostFade: 1 - ramp(p, 0.9, 0.94),
    tryTag: ramp(p, 0.83, 0.86) * (1 - ramp(p, 0.89, 0.91)),
    // and the next match, once the camera is down: pass, run, the ball back, "Ball back."
    pass: ramp(p, 0.905, 0.935),
    run: ramp(p, 0.92, 0.96),
    back: ramp(p, 0.955, 0.98),
    there: ramp(p, 0.97, 0.995),
    step: STEPS.filter((at) => p >= at).length,
    illustrated: p >= ILLUSTRATED_FROM,
  };
}

// How far the match has played on its own after another `dt` seconds: real time, easing
// to a stop at `limit` keyframes if nobody scrolls (a held frame, not a jolt).
export function playOn(idle, dt, kfHz, limit) {
  const left = limit - idle;
  if (left <= 0.01) return limit;
  const pace = Math.max(0.1, Math.min(1, left / (kfHz * 2.5)));
  return Math.min(limit, idle + dt * kfHz * pace);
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

// Tracking positions wobble a little from frame to frame. A gaussian average over about
// half a second (sigma in keyframes) takes the wobble out without moving the run itself;
// the ends stay where they are.
export function smoothPoints(points, sigma = 1.6) {
  if (points.length < 3) return points;
  const reach = Math.ceil(sigma * 3);
  return points.map((point, index) => {
    if (index === 0 || index === points.length - 1) return point;
    let x = 0;
    let y = 0;
    let total = 0;
    for (let offset = -reach; offset <= reach; offset += 1) {
      const other = points[index + offset];
      if (!other) continue;
      const weight = Math.exp(-(offset * offset) / (2 * sigma * sigma));
      x += other.x * weight;
      y += other.y * weight;
      total += weight;
    }
    return { kf: point.kf, x: x / total, y: y / total };
  });
}

// A player's whole path in the clip, broken wherever tracking lost them for longer than
// `maxGap` keyframes. Each piece is smoothed, then its corners rounded.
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
  return pieces.filter((part) => part.length > 1).map((part) => chaikin(smoothPoints(part), 3));
}

// The next-match illustration, drawn on the same pitch as the real match. Positions are
// shares of the pitch (0..1 along its length and width); attack is to the right.
// You pass to a teammate, run round the defender into the space, and the ball comes back.
export const LESSON = {
  you: [0.377, 0.667],
  mate: [0.632, 0.319],
  rivals: [[0.518, 0.609], [0.781, 0.464], [0.868, 0.754]],
  space: { at: [0.702, 0.739], r: [0.11, 0.109] },
  run: [[0.377, 0.667], [0.447, 0.841], [0.588, 0.855], [0.702, 0.739]],
  ghost: [[0.377, 0.667], [0.447, 0.841], [0.588, 0.855], [0.684, 0.754]],
  passTo: [0.618, 0.341],
  backTo: [0.689, 0.71],
  there: [0.82, 0.62],
  tryTag: [0.702, 0.95],
};

const bezier = ([a, b, c, d], t) => {
  const u = 1 - t;
  return [0, 1].map((k) => u * u * u * a[k] + 3 * u * u * t * b[k] + 3 * u * t * t * c[k] + t * t * t * d[k]);
};

// The illustration in metres on a pitch (bounds as from playBounds), moved so that "you"
// starts at `anchor` (where your real path ended) as far as the pitch allows.
export function lessonGeometry(bounds, anchor = null, steps = 48) {
  const left = bounds.x0 + 0.4;
  const right = bounds.x1 - 0.4;
  const top = bounds.y0 + 0.4;
  const bottom = bounds.y1 - 0.4;
  const place = ([u, v]) => [left + u * (right - left), top + v * (bottom - top)];
  const curve = (points) => Array.from({ length: steps + 1 }, (_, i) => place(bezier(points, i / steps)));
  const shape = {
    you: place(LESSON.you),
    mate: place(LESSON.mate),
    rivals: LESSON.rivals.map(place),
    space: { at: place(LESSON.space.at), r: [LESSON.space.r[0] * (right - left), LESSON.space.r[1] * (bottom - top)] },
    run: curve(LESSON.run),
    ghost: curve(LESSON.ghost),
    pass: [place(LESSON.you), place(LESSON.passTo)],
    back: [place(LESSON.mate), place(LESSON.backTo)],
    there: place(LESSON.there),
    tryTag: place(LESSON.tryTag),
  };
  if (!anchor) return shape;
  // shift towards the anchor, but keep the players, runs and space a metre inside the lines
  const all = [shape.you, shape.mate, ...shape.rivals, ...shape.run,
    [shape.space.at[0] + shape.space.r[0], shape.space.at[1] + shape.space.r[1]],
    [shape.space.at[0] - shape.space.r[0], shape.space.at[1] - shape.space.r[1]]];
  const span = (k) => [Math.min(...all.map((p) => p[k])), Math.max(...all.map((p) => p[k]))];
  const shift = (k, lo, hi) => {
    const [min, max] = span(k);
    const want = anchor[k] - shape.you[k];
    return Math.min(Math.max(want, lo + 1 - min), hi - 1 - max);
  };
  const dx = shift(0, left, right);
  const dy = shift(1, top, bottom);
  const move = ([x, y]) => [x + dx, y + dy];
  return {
    you: move(shape.you),
    mate: move(shape.mate),
    rivals: shape.rivals.map(move),
    space: { at: move(shape.space.at), r: shape.space.r },
    run: shape.run.map(move),
    ghost: shape.ghost.map(move),
    pass: shape.pass.map(move),
    back: shape.back.map(move),
    there: move(shape.there),
    tryTag: move(shape.tryTag),
  };
}

// The first share `u` (0..1) of a polyline, ending exactly u of the way along it.
export function partOf(points, u) {
  if (u <= 0 || points.length < 2) return [];
  if (u >= 1) return points;
  const lengths = [0];
  for (let i = 1; i < points.length; i += 1) lengths.push(lengths[i - 1] + Math.hypot(points[i][0] - points[i - 1][0], points[i][1] - points[i - 1][1]));
  const target = lengths.at(-1) * u;
  const out = [points[0]];
  for (let i = 1; i < points.length; i += 1) {
    if (lengths[i] < target) {
      out.push(points[i]);
      continue;
    }
    const t = (target - lengths[i - 1]) / (lengths[i] - lengths[i - 1] || 1);
    out.push([lerp(points[i - 1][0], points[i][0], t), lerp(points[i - 1][1], points[i][1], t)]);
    break;
  }
  return out;
}

// The most open spot on the pitch: the point furthest from every player in `others`
// ([x, y] in metres), kept `margin` metres inside the lines. Returns { at, clear } where
// `clear` is the distance to the nearest player.
export function openSpace(others, bounds, margin = 3.5, step = 1) {
  let best = { at: [(bounds.x0 + bounds.x1) / 2, (bounds.y0 + bounds.y1) / 2], clear: -1 };
  for (let x = bounds.x0 + margin; x <= bounds.x1 - margin; x += step) {
    for (let y = bounds.y0 + margin; y <= bounds.y1 - margin; y += step) {
      let clear = Infinity;
      for (const [ox, oy] of others) clear = Math.min(clear, Math.hypot(ox - x, oy - y));
      if (clear > best.clear) best = { at: [x, y], clear };
    }
  }
  return best;
}
