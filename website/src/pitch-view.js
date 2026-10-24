// The match scene's camera, and the pitch as it is on match day.
//
// The scene opens on a drawing of the pitch: isometric, looking down at 30° from a corner,
// with the turf, both goals and the mast at the halfway line that carries the two cameras.
// Then the camera rises until it looks straight down. That overhead view is the match view,
// and there `pitchView` is exactly `fitPitch`, so the dots you pick from are the players you
// just watched. No DOM here, so the tests can import it.

import { fitPitch } from './modules/replay.js';
import { lerp, smoothstep } from './modules/timeline.js';

// Turned 45° about the pitch, looking down at 30°.
export const ISO = { turn: Math.PI / 4, tilt: Math.PI / 6 };

// The camera at `rise` (0 isometric, 1 straight down). Overhead, the pitch lies across a
// wide screen and stands upright on a tall one, as in fitPitch. `nudge` turns a low camera
// a little (it follows the pointer on desktop) and fades out as the camera rises.
export function viewAngles(rise, upright = false, nudge = 0) {
  const u = smoothstep(rise);
  return {
    turn: lerp(ISO.turn + nudge, upright ? Math.PI / 2 : 0, u),
    tilt: lerp(ISO.tilt, Math.PI / 2, u),
  };
}

// Where things land on screen. `bounds` is the play area (playBounds), `box` is in pixels and
// `extra` lists [x, y, z] points of the drawing that must stay on screen while the camera is
// low; as it rises, the fit hands over to the pitch alone (unless `whole`, which keeps the
// whole drawing in the box at any height). at(x, y, z) gives pixels for a point z metres
// above the pitch.
export function pitchView(bounds, box, { rise = 1, upright = box.h > box.w * 1.05, extra = [], nudge = 0, whole = false } = {}) {
  const cx = (bounds.x0 + bounds.x1) / 2;
  const cy = (bounds.y0 + bounds.y1) / 2;
  const view = (scale, turn, tilt, at) => ({
    scale,
    upright,
    turn,
    tilt,
    at,
    // how near a point on the pitch is to the viewer: paint the nearer ones later
    depth: (x, y) => (x - cx) * Math.sin(turn) + (y - cy) * Math.cos(turn),
    // how far a face with outward normal (nx, ny) turns towards the viewer (> 0 is seen)
    facing: (nx, ny) => nx * Math.sin(turn) + ny * Math.cos(turn),
    // which way that face points on screen, from -1 (left) to 1 (right)
    side: (nx, ny) => nx * Math.cos(turn) - ny * Math.sin(turn),
  });

  if (rise >= 1) {
    const fit = fitPitch(bounds, box, upright);
    return view(fit.scale, fit.upright ? Math.PI / 2 : 0, Math.PI / 2, (x, y) => fit.at(x, y));
  }

  const plane = ({ turn, tilt }) => {
    const cosT = Math.cos(turn);
    const sinT = Math.sin(turn);
    const sinE = Math.sin(tilt);
    const cosE = Math.cos(tilt);
    return (x, y, z = 0) => {
      const dx = x - cx;
      const dy = y - cy;
      return [dx * cosT - dy * sinT, (dx * sinT + dy * cosT) * sinE - z * cosE];
    };
  };
  const spread = (project, points) => {
    const out = { u0: Infinity, u1: -Infinity, v0: Infinity, v1: -Infinity };
    for (const [x, y, z] of points) {
      const [u, v] = project(x, y, z);
      out.u0 = Math.min(out.u0, u);
      out.u1 = Math.max(out.u1, u);
      out.v0 = Math.min(out.v0, v);
      out.v1 = Math.max(out.v1, v);
    }
    return out;
  };

  // The fit ignores the nudge, so the drawing keeps its size while it turns.
  const still = plane(viewAngles(rise, upright));
  const corners = [[bounds.x0, bounds.y0, 0], [bounds.x1, bounds.y0, 0], [bounds.x1, bounds.y1, 0], [bounds.x0, bounds.y1, 0]];
  const pitch = spread(still, corners);
  const drawing = extra.length ? spread(still, [...corners, ...extra]) : pitch;
  const w = whole ? 0 : smoothstep(rise);
  const u0 = lerp(drawing.u0, pitch.u0, w);
  const u1 = lerp(drawing.u1, pitch.u1, w);
  const v0 = lerp(drawing.v0, pitch.v0, w);
  const v1 = lerp(drawing.v1, pitch.v1, w);
  const scale = Math.min(box.w / (u1 - u0), box.h / (v1 - v0));
  const ox = box.x + (box.w - (u1 - u0) * scale) / 2 - u0 * scale;
  const oy = box.y + (box.h - (v1 - v0) * scale) / 2 - v0 * scale;

  const angles = viewAngles(rise, upright, nudge);
  const project = nudge ? plane(angles) : still;
  return view(scale, angles.turn, angles.tilt, (x, y, z = 0) => {
    const [u, v] = project(x, y, z);
    return [ox + u * scale, oy + v * scale];
  });
}

// The pitch on match day, in metres around the play area (bounds as from playBounds; the
// lines sit 0.4 m inside it, as in the match view). The two cameras share one mast at the
// halfway line behind the near touchline: the largest y, which is the bottom of both
// camera frames. Each covers one half, overlapping a little in the middle.
export function matchDay(bounds) {
  const left = bounds.x0 + 0.4;
  const right = bounds.x1 - 0.4;
  const top = bounds.y0 + 0.4;
  const bottom = bounds.y1 - 0.4;
  const midX = (left + right) / 2;
  const midY = (top + bottom) / 2;
  // a 16 x 7 ft goal, the small-sided standard, its net sloping back to the ground
  const goal = { width: 4.88, height: 2.13, depth: 1.3, back: 1.1 };
  const mast = { x: midX, y: bottom + 1.8, height: 6, arm: 0.9 };
  const turf = { x0: left - goal.depth - 1, x1: right + goal.depth + 1, y0: top - 1.2, y1: bottom + 2.8, depth: 0.8 };
  const cameras = [-1, 1].map((end) => ({
    at: [mast.x + end * mast.arm, mast.y, mast.height],
    aim: [midX + (end * (right - left)) / 4, midY],
    covers: end < 0
      ? { x0: left, x1: midX + 1.5, y0: top, y1: bottom }
      : { x0: midX - 1.5, x1: right, y0: top, y1: bottom },
  }));
  return { left, right, top, bottom, midX, midY, goal, mast, turf, cameras };
}

// The points of the match-day drawing that must stay on screen while the camera is low.
export function matchDayExtent({ turf, mast, left, right, top }) {
  const ground = [[turf.x0, turf.y0], [turf.x1, turf.y0], [turf.x1, turf.y1], [turf.x0, turf.y1]];
  return [
    ...ground.map(([x, y]) => [x, y, 0]),
    ...ground.map(([x, y]) => [x, y, -turf.depth]),
    [mast.x, mast.y, mast.height + 0.4],
    // players' heads on the far touchline
    [left, top, 2],
    [right, top, 2],
  ];
}

// Where the pitch goes on screen (pixels). For the story, desktop keeps the left 29% for
// the words and phones keep the bottom of the screen for them.
export function storyBox(width, height, desktop) {
  if (desktop) {
    const from = width * 0.29;
    const side = Math.max(48, (width - from) * 0.07);
    return { x: from + side, y: 88, w: width - from - side * 2, h: Math.max(80, height - 160) };
  }
  const phone = width < 680;
  const side = phone ? 16 : Math.max(48, width * 0.07);
  const top = phone ? 104 : 88;
  // short phone screens (two browser toolbars) get tighter words, so less room for them
  const bottom = phone ? (height < 720 ? 200 : 236) : 72;
  return { x: side, y: top, w: width - side * 2, h: Math.max(80, height - top - bottom) };
}

// Whether the match view stands the pitch upright. A phone held upright always does, however
// little height the browser leaves (Chrome on iPhone keeps a bar at the top and the bottom,
// which used to tip the pitch onto its side); anything else follows the shape of the box.
export const uprightFor = (width, box, desktop) => (!desktop && width < 680) || box.h > box.w * 1.05;

// Under the opening line, the drawing sits centred below it.
export function openingBox(width, height, desktop) {
  if (desktop) return { x: width * 0.14, y: height * 0.34, w: width * 0.72, h: height * 0.6 };
  const side = width < 680 ? 16 : Math.max(48, width * 0.07);
  return { x: side, y: height * 0.33, w: width - side * 2, h: height * 0.5 };
}

export const mixBox = (a, b, u) => ({ x: lerp(a.x, b.x, u), y: lerp(a.y, b.y, u), w: lerp(a.w, b.w, u), h: lerp(a.h, b.h, u) });
