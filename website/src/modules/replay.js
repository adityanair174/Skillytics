// The real-match replay, as data: tracks from the exported pilot match
// (public/data/territory_hero.json, from product_pipeline/scripts/export_territory_portrait.py),
// where each player was, and what the scroll-driven replay shows at progress p.
// No DOM here, so the tests can import it.

import { lerp, ramp } from './timeline.js';

// The player the replay follows, and the stretch of the 90-second export where
// their track is unbroken (keyframes 1 to 142 at 3 Hz: about 47 seconds).
export const FOLLOW = { gid: 9, from: 1, to: 142 };

// players[kf] = [[gid, team, x, y], ...]  →  gid → { gid, team, points: [{ kf, x, y }] }
export function tracksFrom(data) {
  const tracks = new Map();
  data.players.forEach((frame, kf) => {
    for (const [gid, team, x, y] of frame) {
      if (!tracks.has(gid)) tracks.set(gid, { gid, team, points: [] });
      tracks.get(gid).points.push({ kf, x, y });
    }
  });
  return tracks;
}

// Where a track is at fractional keyframe f. Short gaps (up to maxGap keyframes)
// are bridged; outside the track, or inside a longer gap, there's no position.
export function positionAt(track, f, maxGap = 3) {
  const points = track.points;
  if (!points.length || f < points[0].kf || f > points[points.length - 1].kf) return null;
  let lo = 0;
  let hi = points.length - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (points[mid].kf <= f) lo = mid;
    else hi = mid - 1;
  }
  const a = points[lo];
  if (a.kf === f || lo === points.length - 1) return { x: a.x, y: a.y };
  const b = points[lo + 1];
  if (b.kf - a.kf > maxGap) return null;
  const u = (f - a.kf) / (b.kf - a.kf);
  return { x: lerp(a.x, b.x, u), y: lerp(a.y, b.y, u) };
}

const mix = (a, b, u) => ({ kf: lerp(a.kf, b.kf, u), x: lerp(a.x, b.x, u), y: lerp(a.y, b.y, u) });

// Chaikin corner cutting: turns 3 Hz samples into a path that reads like a run.
// Keeps both ends, and keyframes stay in order, so the path can still be cut by time.
export function chaikin(points, iterations = 2) {
  let current = points;
  for (let n = 0; n < iterations; n += 1) {
    if (current.length < 3) return current;
    const next = [current[0]];
    for (let i = 0; i < current.length - 1; i += 1) {
      next.push(mix(current[i], current[i + 1], 0.25), mix(current[i], current[i + 1], 0.75));
    }
    next.push(current[current.length - 1]);
    current = next;
  }
  return current;
}

// The part of a path walked by keyframe f, ending exactly at f.
export function pathUntil(points, f) {
  const out = [];
  for (let i = 0; i < points.length; i += 1) {
    const point = points[i];
    if (point.kf <= f) {
      out.push(point);
      continue;
    }
    const previous = points[i - 1];
    if (previous) out.push(mix(previous, point, (f - previous.kf) / (point.kf - previous.kf)));
    break;
  }
  return out;
}

// The area the players actually used, plus a margin, in metres.
export function playBounds(data, margin = 1) {
  let x0 = Infinity;
  let x1 = -Infinity;
  let y0 = Infinity;
  let y1 = -Infinity;
  for (const frame of data.players) {
    for (const [, , x, y] of frame) {
      x0 = Math.min(x0, x);
      x1 = Math.max(x1, x);
      y0 = Math.min(y0, y);
      y1 = Math.max(y1, y);
    }
  }
  return { x0: x0 - margin, x1: x1 + margin, y0: y0 - margin, y1: y1 + margin };
}

// Fit the play area into a box (pixels). In a tall box (or when asked) the pitch stands
// upright, its length running down the screen.
export function fitPitch(bounds, box, upright = box.h > box.w * 1.05) {
  const length = bounds.x1 - bounds.x0;
  const width = bounds.y1 - bounds.y0;
  const spanX = upright ? width : length;
  const spanY = upright ? length : width;
  const scale = Math.min(box.w / spanX, box.h / spanY);
  const ox = box.x + (box.w - spanX * scale) / 2;
  const oy = box.y + (box.h - spanY * scale) / 2;
  const at = upright
    ? (x, y) => [ox + (bounds.y1 - y) * scale, oy + (x - bounds.x0) * scale]
    : (x, y) => [ox + (x - bounds.x0) * scale, oy + (y - bounds.y0) * scale];
  return { scale, upright, at };
}

// What the replay shows at scroll progress p (0..1). In order: the pitch draws in,
// every player appears, the match runs, one player is picked out, their path is
// kept, and at the end only the path is left.
export function replayFrame(p, from = FOLLOW.from, to = FOLLOW.to) {
  const appear = ramp(p, 0.07, 0.15);
  const focus = ramp(p, 0.4, 0.47);
  return {
    lines: ramp(p, 0, 0.07),
    crowd: appear * (1 - 0.82 * focus) * (1 - ramp(p, 0.84, 0.92)),
    you: appear * (1 - ramp(p, 0.86, 0.93)),
    focus,
    trail: ramp(p, 0.42, 0.52),
    glow: ramp(p, 0.86, 0.96),
    kf: lerp(from, to, ramp(p, 0.17, 0.84)),
  };
}

// 00:00 from seconds.
export const clock = (seconds) => {
  const s = Math.max(0, Math.floor(seconds));
  return `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`;
};
