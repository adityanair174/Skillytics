// The match story: one pitch that changes as you scroll.
// The opening line sits over a drawing of the pitch on match day: the turf, the goals, the
// mast with the two cameras, and the players of a real pilot match standing on it.
// 01 Play: the cameras switch on and show the half each one films. 02 Your match: the
// camera rises until it looks straight down, and the players become dots.
// 03 Find yourself: the match holds and you pick a dot (or follow an example).
// 04 Your movement: everyone else steps back and the selected player's path draws.
// 05 One thing to try: an illustrated run on the same pitch, carrying on from where the
// real path ended. 06 Next game: the camera comes back down to match day, the cameras film
// again, and you make the run, pass and get the ball back, standing on the pitch.

import { applyBeats } from './modules/scenes.js';
import { clock, pathUntil, playBounds, positionAt, tracksFrom } from './modules/replay.js';
import { lerp, ramp, smoothstep } from './modules/timeline.js';
import { AUTO_PICK_AT, NEXT_GAME_AT, PLAYS_ON_ITS_OWN_UNTIL, RISEN_AT, STEPS, SUGGESTED, findFrame, freezeFrame, lessonGeometry, nearestPlayer, openSpace, partOf, pathPieces, playOn } from './find-model.js';
import { matchDay, matchDayExtent, mixBox, openingBox, pitchView, storyBox, uprightFor } from './pitch-view.js';

const LIME = [203, 250, 115];
const PAPER = [238, 238, 229];
const RIVAL = [124, 138, 118];
const KEEPER = [176, 186, 170];
const TAIL_STEPS = 5;
// The match-day drawing: solids shaded by the way they face the light (from the left),
// with a lighter top. The cameras are the one lit part while they film.
const TURF = { top: [15, 24, 17], lit: [12, 19, 14], dark: [7, 11, 8] };
const METAL = { top: [66, 74, 67], lit: [44, 51, 46], dark: [25, 30, 27] };
const LENS = { top: LIME, lit: [166, 210, 92], dark: [104, 138, 58] };
const SHADOW = [0, 0, 0];
const mixRGB = (a, b, u) => a.map((value, i) => Math.round(lerp(value, b[i], u)));

const rgba = ([r, g, b], a) => `rgba(${r},${g},${b},${a.toFixed(3)})`;


export function mountFind(section) {
  const canvas = section.querySelector('[data-find-canvas]');
  const ctx = canvas.getContext('2d');
  const beats = section.querySelectorAll('[data-beat]');
  const clockOut = section.querySelector('[data-find-clock]');
  const status = section.querySelector('[data-find-status]');
  // the six steps as a bar on phones and tablets, filling as you go
  const segments = [...section.querySelectorAll('.find__progress i')];
  let filled = '';
  const coarse = window.matchMedia('(pointer: coarse)').matches;
  const wide = window.matchMedia('(min-width: 900px)');
  // phones redraw this on every scroll frame: a little less resolution keeps it smooth
  const dpr = Math.min(window.devicePixelRatio || 1, coarse ? 1.5 : 2);
  const reach = coarse ? 30 : 22;
  let size = { width: 0, height: 0 };
  let model = null;
  let progress = 0;
  let chosen = null;
  let pickedByYou = false;
  let hovered = null;
  let dots = [];
  // how far the pointer has turned the match-day drawing (radians, desktop only)
  let nudge = 0;
  // what the canvas last showed, so an unchanged frame isn't drawn again
  let drawnKey = '';
  // where the choose-a-player pulse is (0..1), or -1 when it isn't running
  let pulse = -1;
  // the shader layer that lights steps 04–06 (find-glow.js), when the browser can run it
  let glow = null;
  const spots = new Map();
  const pieces = new Map();
  const lessons = new Map();

  const piecesOf = (gid) => {
    if (!pieces.has(gid)) pieces.set(gid, pathPieces(model.byGid.get(gid)));
    return pieces.get(gid);
  };

  function choose(gid, byYou) {
    chosen = gid;
    pickedByYou = byYou;
    status.textContent = byYou ? 'That player is selected. Keep scrolling to see your game.' : 'Showing an example player.';
    render();
  }

  function drawTag(x, y, radius, label, alpha) {
    if (alpha <= 0) return;
    ctx.font = '500 12px "DM Mono", monospace';
    ctx.fillStyle = rgba(LIME, alpha);
    const toRight = x + 150 < size.width;
    ctx.textAlign = toRight ? 'left' : 'right';
    ctx.fillText(label, toRight ? x + radius * 2 + 10 : x - radius * 2 - 10, y + 4);
    ctx.textAlign = 'left';
  }

  // The camera for this frame. Under the opening line the drawing sits centred below it,
  // then moves to where the story keeps the pitch (beside the words on desktop, above them
  // on phones) and rises to the match view.
  function viewFor(f) {
    const desktop = wide.matches;
    const story = storyBox(size.width, size.height, desktop);
    let box = f.stage >= 1 ? story : mixBox(openingBox(size.width, size.height, desktop), story, smoothstep(f.stage));
    // On a narrower screen the low drawing runs a little past the edges (only the corners
    // of the turf), so the pitch is bigger. It's back inside by the time the camera is up.
    if (!desktop && f.rise < 1) {
      const bleed = size.width * 0.13 * (1 - smoothstep(f.rise));
      box = { ...box, x: box.x - bleed, w: box.w + bleed * 2 };
    }
    return pitchView(model.bounds, box, {
      rise: f.rise,
      upright: uprightFor(size.width, story, desktop),
      extra: model.extent,
      nudge: f.rise < 1 ? nudge : 0,
    });
  }

  function line(points, fit) {
    ctx.beginPath();
    points.forEach(([x, y], index) => {
      const [sx, sy] = fit.at(x, y);
      if (index === 0) ctx.moveTo(sx, sy);
      else ctx.lineTo(sx, sy);
    });
  }

  function drawPitch(fit, alpha) {
    if (alpha <= 0) return;
    const { x0, x1, y0, y1 } = model.bounds;
    const left = x0 + 0.4;
    const right = x1 - 0.4;
    const top = y0 + 0.4;
    const bottom = y1 - 0.4;
    const midX = (left + right) / 2;
    const midY = (top + bottom) / 2;
    const stripe = (right - left) / 10;
    ctx.fillStyle = rgba([150, 200, 120], 0.03 * alpha);
    for (let i = 0; i < 10; i += 2) {
      line([[left + i * stripe, top], [left + (i + 1) * stripe, top], [left + (i + 1) * stripe, bottom], [left + i * stripe, bottom]], fit);
      ctx.fill();
    }
    ctx.lineWidth = 1;
    ctx.strokeStyle = rgba(PAPER, 0.17 * alpha);
    const arc = (cx, cy, r, from, to, steps = 40) =>
      Array.from({ length: steps + 1 }, (_, i) => {
        const angle = lerp(from, to, i / steps);
        return [cx + r * Math.cos(angle), cy + r * Math.sin(angle)];
      });
    for (const points of [
      [[left, top], [right, top], [right, bottom], [left, bottom], [left, top]],
      [[midX, top], [midX, bottom]],
      arc(midX, midY, 3, 0, Math.PI * 2, 64),
      arc(left, midY, 4.5, -Math.PI / 2, Math.PI / 2),
      arc(right, midY, 4.5, Math.PI / 2, Math.PI * 1.5),
    ]) {
      line(points, fit);
      ctx.stroke();
    }
  }

  // ---------- The pitch on match day, while the camera is low ----------

  function shape(points, fit) {
    ctx.beginPath();
    points.forEach(([x, y, z = 0], index) => {
      const [sx, sy] = fit.at(x, y, z);
      if (index === 0) ctx.moveTo(sx, sy);
      else ctx.lineTo(sx, sy);
    });
  }

  // One face of a solid, filled in its tone and edged with a fine line.
  function face(points, fit, colour, alpha, edge) {
    shape(points, fit);
    ctx.closePath();
    ctx.fillStyle = rgba(colour, alpha);
    ctx.fill();
    ctx.strokeStyle = rgba(PAPER, edge * alpha);
    ctx.lineWidth = 0.8;
    ctx.stroke();
  }

  // A side turned towards the light (the left) takes the lighter tone.
  const toneOf = (fit, normal, tones) => (fit.side(...normal) < 0 ? tones.lit : tones.dark);

  // The turf the pitch is marked on: the sides you can see, then its top.
  function drawTurf(fit, alpha) {
    const { x0, x1, y0, y1, depth } = model.day.turf;
    const sides = [
      { normal: [0, 1], from: [x0, y1], to: [x1, y1] },
      { normal: [1, 0], from: [x1, y1], to: [x1, y0] },
      { normal: [0, -1], from: [x1, y0], to: [x0, y0] },
      { normal: [-1, 0], from: [x0, y0], to: [x0, y1] },
    ];
    for (const { normal, from, to } of sides) {
      if (fit.facing(...normal) <= 0.001) continue;
      face([[...from, 0], [...to, 0], [...to, -depth], [...from, -depth]], fit, toneOf(fit, normal, TURF), alpha, 0.14);
    }
    face([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], fit, TURF.top, alpha, 0.14);
  }

  // What each camera films: its half of the pitch, lit faintly, filling from the near
  // touchline to the far one as the cameras switch on.
  function coverOf({ covers: { x0, x1, y0, y1 } }, sweep) {
    const far = lerp(y1, y0, sweep);
    return [[x0, y1], [x1, y1], [x1, far], [x0, far]];
  }

  function drawCover(fit, sweep, alpha) {
    for (const camera of model.day.cameras) {
      shape(coverOf(camera, sweep), fit);
      ctx.closePath();
      ctx.fillStyle = rgba(LIME, 0.07 * alpha);
      ctx.fill();
      ctx.setLineDash([3, 5]);
      ctx.strokeStyle = rgba(LIME, 0.34 * alpha);
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }

  // The edges of each camera's view, from the camera to the corners of what it films.
  function drawRays(fit, sweep, alpha) {
    ctx.strokeStyle = rgba(LIME, 0.17 * alpha);
    ctx.lineWidth = 1;
    for (const camera of model.day.cameras) {
      const [cx, cy] = fit.at(...camera.at);
      for (const [x, y] of coverOf(camera, sweep)) {
        const [sx, sy] = fit.at(x, y, 0);
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(sx, sy);
        ctx.stroke();
      }
    }
  }

  // A goal on its line: posts and crossbar, a frame sloping back to the ground, a net.
  function drawGoal(fit, end, alpha) {
    const { left, right, midY, goal } = model.day;
    const x = end < 0 ? left : right;
    const back = x + end * goal.depth;
    const a = midY - goal.width / 2;
    const b = midY + goal.width / 2;
    const stroke = (points) => {
      shape(points, fit);
      ctx.stroke();
    };
    ctx.save();
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    // the net: over the top and down the back, then across, and along each side
    ctx.strokeStyle = rgba(PAPER, 0.12 * alpha);
    ctx.lineWidth = 0.8;
    for (let i = 1; i < 8; i += 1) {
      const y = lerp(a, b, i / 8);
      stroke([[x, y, goal.height], [back, y, goal.back], [back, y, 0]]);
    }
    for (const t of [1 / 3, 2 / 3]) {
      const over = [lerp(x, back, t), lerp(goal.height, goal.back, t)];
      stroke([[over[0], a, over[1]], [over[0], b, over[1]]]);
      stroke([[back, a, goal.back * t], [back, b, goal.back * t]]);
      for (const y of [a, b]) stroke([[over[0], y, 0], [over[0], y, over[1]]]);
    }
    // the frame
    ctx.strokeStyle = rgba(PAPER, 0.5 * alpha);
    ctx.lineWidth = Math.max(1.2, fit.scale * 0.08);
    for (const y of [a, b]) stroke([[x, y, 0], [x, y, goal.height], [back, y, goal.back], [back, y, 0], [x, y, 0]]);
    stroke([[x, a, goal.height], [x, b, goal.height]]);
    stroke([[back, a, goal.back], [back, b, goal.back]]);
    stroke([[back, a, 0], [back, b, 0]]);
    ctx.restore();
  }

  // A solid box (centre and half sizes in metres, turned `yaw` about the upright): the
  // sides you can see, then its top, each in the tone of the way it faces.
  function block(fit, [cx, cy, cz], [hx, hy, hz], yaw, tones, alpha) {
    const c = Math.cos(yaw);
    const s = Math.sin(yaw);
    const at = ([f, w, z]) => [cx + f * c - w * s, cy + f * s + w * c, cz + z];
    const sides = [
      { normal: [c, s], from: [hx, -hy], to: [hx, hy] },
      { normal: [-s, c], from: [hx, hy], to: [-hx, hy] },
      { normal: [-c, -s], from: [-hx, hy], to: [-hx, -hy] },
      { normal: [s, -c], from: [-hx, -hy], to: [hx, -hy] },
    ];
    for (const { normal, from, to } of sides) {
      if (fit.facing(...normal) <= 0.001) continue;
      face([at([...from, hz]), at([...to, hz]), at([...to, -hz]), at([...from, -hz])], fit, toneOf(fit, normal, tones), alpha, 0.24);
    }
    face([at([-hx, -hy, hz]), at([hx, -hy, hz]), at([hx, hy, hz]), at([-hx, hy, hz])], fit, tones.top, alpha, 0.24);
  }

  // The mast at the halfway line: a base plate, the small recorder box on the pitch side,
  // the pole, and an arm carrying the two cameras, lit while they film.
  function drawMast(fit, lit, alpha) {
    const { x, y, height, arm } = model.day.mast;
    block(fit, [x, y, 0.08], [0.5, 0.5, 0.08], 0, METAL, alpha);
    block(fit, [x, y - 0.24, 1.55], [0.2, 0.11, 0.28], 0, METAL, alpha);
    const [px, base] = fit.at(x, y, 0.16);
    const [, tip] = fit.at(x, y, height);
    const half = Math.max(1.6, fit.scale * 0.11);
    ctx.fillStyle = rgba(METAL.lit, alpha);
    ctx.fillRect(px - half, tip, half, base - tip);
    ctx.fillStyle = rgba(METAL.dark, alpha);
    ctx.fillRect(px, tip, half, base - tip);
    ctx.strokeStyle = rgba(PAPER, 0.24 * alpha);
    ctx.lineWidth = 0.8;
    ctx.strokeRect(px - half, tip, half * 2, base - tip);
    const tones = {
      top: mixRGB(METAL.top, LENS.top, lit),
      lit: mixRGB(METAL.lit, LENS.lit, lit),
      dark: mixRGB(METAL.dark, LENS.dark, lit),
    };
    const camera = ({ at, aim }) => {
      // while they film, a soft light round each camera
      if (lit > 0) {
        const [cx, cy] = fit.at(...at);
        ctx.fillStyle = rgba(LIME, 0.14 * lit * alpha);
        ctx.beginPath();
        ctx.arc(cx, cy, Math.max(10, fit.scale * 0.9), 0, Math.PI * 2);
        ctx.fill();
      }
      block(fit, at, [0.42, 0.19, 0.19], Math.atan2(aim[1] - at[1], aim[0] - at[0]), tones, alpha);
    };
    const [far, near] = [...model.day.cameras].sort((a, b) => fit.depth(a.at[0], a.at[1]) - fit.depth(b.at[0], b.at[1]));
    camera(far);
    block(fit, [x, y, height], [arm, 0.09, 0.09], 0, METAL, alpha);
    camera(near);
  }

  // A player standing on the pitch: a shadow, a body and a head. As the camera rises the
  // body shortens to nothing and the player becomes the dot they are in the match view.
  function drawPlayer(fit, { x, y }, colour, radius, low, lit) {
    const [fx, fy] = fit.at(x, y, 0);
    const r = lerp(lit ? radius * 1.4 : radius, Math.max(2.4, fit.scale * 0.27), low);
    const [, hips] = fit.at(x, y, 0.28);
    const [, shoulders] = fit.at(x, y, 1.12);
    if (low > 0) {
      ctx.fillStyle = rgba(SHADOW, 0.5 * low);
      ctx.beginPath();
      ctx.ellipse(fx, fy, r * 1.6, r * 1.6 * Math.sin(fit.tilt), 0, 0, Math.PI * 2);
      ctx.fill();
    }
    if (lit) {
      ctx.fillStyle = rgba(LIME, 0.2);
      ctx.beginPath();
      ctx.arc(fx, hips, r * 2.6, 0, Math.PI * 2);
      ctx.fill();
    }
    const alpha = lerp(0.9, 1, low);
    // the body: a round-ended column, with a dark rim so players in front read apart
    ctx.lineCap = 'round';
    for (const [colourOfPart, width, opacity] of [[SHADOW, r * 2 + 2, 0.55 * low], [colour, r * 2, alpha]]) {
      if (opacity <= 0) continue;
      if (hips - shoulders < 0.5) {
        ctx.fillStyle = rgba(colourOfPart, opacity);
        ctx.beginPath();
        ctx.arc(fx, hips, width / 2, 0, Math.PI * 2);
        ctx.fill();
        continue;
      }
      ctx.strokeStyle = rgba(colourOfPart, opacity);
      ctx.lineWidth = width;
      ctx.beginPath();
      ctx.moveTo(fx, hips);
      ctx.lineTo(fx, shoulders);
      ctx.stroke();
    }
    ctx.lineCap = 'butt';
    if (low > 0) {
      const [, head] = fit.at(x, y, 1.6);
      dot(fx, head, r * 0.82 + 1, SHADOW, 0.55 * low);
      dot(fx, head, r * 0.82, colour, low);
    }
  }

  const colourOf = (track) => (track.team === 2 ? KEEPER : track.team === model.homeTeam ? PAPER : RIVAL);

  // Where a player has just been: a short fading trail on the ground behind them.
  function drawTail(fit, track, kf, colour, alpha, from) {
    let previous = from;
    for (let step = 1; step <= TAIL_STEPS; step += 1) {
      const back = positionAt(track, kf - step * 0.5);
      if (!back) break;
      const point = fit.at(back.x, back.y);
      ctx.strokeStyle = rgba(colour, 0.3 * alpha * (1 - step / (TAIL_STEPS + 1)));
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(previous[0], previous[1]);
      ctx.lineTo(point[0], point[1]);
      ctx.stroke();
      previous = point;
    }
  }

  // While the camera is low, everything standing on the turf is painted back to front:
  // the players, the goals and the mast (`rig`: how much of the goals and mast is left).
  function drawStanding(fit, f, radius, low, rig) {
    const { day } = model;
    const standing = [];
    for (const track of model.tracks) {
      const now = positionAt(track, f.kf);
      if (!now) continue;
      const lit = track.gid === chosen;
      const colour = lit ? LIME : colourOf(track);
      drawTail(fit, track, f.kf, colour, f.crowd, fit.at(now.x, now.y));
      standing.push({ depth: fit.depth(now.x, now.y), draw: () => drawPlayer(fit, now, colour, radius, low, lit) });
    }
    if (rig > 0) standing.push(...rigOf(fit, f, rig));
    standing.sort((a, b) => a.depth - b.depth).forEach(({ draw }) => draw());
  }

  // The goals and the mast, ready to be painted in depth order with the players.
  function rigOf(fit, f, rig) {
    const { day } = model;
    return [
      ...[-1, 1].map((end) => ({ depth: fit.depth(end < 0 ? day.left : day.right, day.midY), draw: () => drawGoal(fit, end, rig) })),
      { depth: fit.depth(day.mast.x, day.mast.y), draw: () => drawMast(fit, f.lit, rig) },
    ];
  }

  // The ball: beside your feet from above, resting on the ground (with its shadow) when
  // the camera is low.
  function drawBall(fit, [x, y], radius, low, alpha) {
    const [gx, gy] = fit.at(x, y, 0);
    const [sx, sy] = fit.at(x, y, 0.11);
    // a little larger than life, so it reads at this scale
    const size = lerp(radius * 0.6, Math.max(3.4, fit.scale * 0.2), low);
    const cx = lerp(gx + radius * 0.7, sx + size * 0.9, low);
    const cy = lerp(gy - radius * 0.7, sy, low);
    if (low > 0) {
      ctx.fillStyle = rgba(SHADOW, 0.45 * low * alpha);
      ctx.beginPath();
      ctx.ellipse(gx + size * 0.9, gy, size * 1.2, size * 1.2 * Math.sin(fit.tilt), 0, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.fillStyle = rgba([255, 255, 255], alpha);
    ctx.strokeStyle = rgba([11, 19, 13], alpha);
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.arc(cx, cy, size, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }

  function dot(x, y, radius, colour, alpha, halo = 0) {
    if (halo) {
      ctx.fillStyle = rgba(colour, 0.2 * alpha * halo);
      ctx.beginPath();
      ctx.arc(x, y, radius * 2.6, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.fillStyle = rgba(colour, alpha);
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, Math.PI * 2);
    ctx.fill();
  }

  function ring(x, y, radius, colour, alpha, width = 1.2) {
    ctx.strokeStyle = rgba(colour, alpha);
    ctx.lineWidth = width;
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, Math.PI * 2);
    ctx.stroke();
  }

  // your path so far: a wide faint line under a bright one (no canvas blur: slow on phones)
  function drawPath(fit, kfNow, alpha = 1) {
    const drawn = piecesOf(chosen)
      .filter((piece) => piece[0].kf <= kfNow)
      .map((piece) => pathUntil(piece, kfNow).map(({ x, y }) => [x, y]))
      .filter((piece) => piece.length > 1);
    ctx.save();
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    const strokes = glow ? [[rgba(PAPER, 0.8 * alpha), 1.3]] : [[rgba(LIME, 0.16 * alpha), 8], [rgba(LIME, 0.92 * alpha), 2.2]];
    for (const [style, width] of strokes) {
      ctx.strokeStyle = style;
      ctx.lineWidth = width;
      for (const piece of drawn) {
        line(piece, fit);
        ctx.stroke();
      }
    }
    ctx.restore();
  }

  // The next match, on the same pitch: the space, the run to try, then the pass, the run,
  // the ball back and "Ball back.". It starts where your real path ended.
  function lessonFor(gid) {
    if (!lessons.has(gid)) {
      const end = piecesOf(gid).at(-1)?.at(-1);
      lessons.set(gid, lessonGeometry(model.bounds, end ? [end.x, end.y] : null));
    }
    return lessons.get(gid);
  }

  function polyline(points, fit) {
    ctx.beginPath();
    points.forEach(([x, y], index) => {
      const [sx, sy] = fit.at(x, y);
      if (index === 0) ctx.moveTo(sx, sy);
      else ctx.lineTo(sx, sy);
    });
  }

  // centred text, kept inside the screen (an upright pitch on a phone puts labels near the edge)
  function label(text, [x, y], font, colour) {
    ctx.font = font;
    const half = ctx.measureText(text).width / 2;
    const cx = Math.min(Math.max(x, half + 10), size.width - half - 10);
    ctx.textAlign = 'center';
    ctx.fillStyle = colour;
    ctx.fillText(text, cx, Math.min(Math.max(y, 24), size.height - 10));
    ctx.textAlign = 'left';
  }

  // Once the camera has come back down for 06 (`low` > 0), the players stand on the turf
  // again, painted back to front with the goals and the mast (`rig`), and the ball sits on
  // the ground.
  function drawLesson(fit, f, radius, lesson, low = 0, rig = 0) {
    const shown = f.overlay;
    const at = ([x, y]) => fit.at(x, y);
    ctx.save();
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    // the space you could run into
    if (f.space > 0 && !glow) {
      const { at: [cx, cy], r: [rx, ry] } = lesson.space;
      polyline(Array.from({ length: 49 }, (_, i) => [cx + rx * Math.cos((i / 48) * Math.PI * 2), cy + ry * Math.sin((i / 48) * Math.PI * 2)]), fit);
      ctx.fillStyle = rgba(LIME, 0.1 * f.space);
      ctx.fill();
      ctx.setLineDash([4, 6]);
      ctx.strokeStyle = rgba(LIME, 0.5 * f.space);
      ctx.lineWidth = 1.2;
      ctx.stroke();
      ctx.setLineDash([]);
    }
    // a teammate and three defenders (standing ones are drawn with you, further down)
    if (low <= 0) {
      for (const rival of lesson.rivals) dot(...at(rival), radius, RIVAL, 0.9 * shown);
      dot(...at(lesson.mate), radius, PAPER, 0.95 * shown);
    }
    // the run to try, drawn as a dashed arrow
    const ghostAlpha = 0.85 * f.ghostFade;
    if (f.ghost > 0 && ghostAlpha > 0) {
      const part = partOf(lesson.ghost, f.ghost);
      if (!glow) {
        ctx.setLineDash([7, 7]);
        ctx.strokeStyle = rgba(LIME, ghostAlpha);
        ctx.lineWidth = 2;
        polyline(part, fit);
        ctx.stroke();
        ctx.setLineDash([]);
      }
      if (f.ghost >= 0.98) {
        const [ex, ey] = at(part.at(-1));
        const [px, py] = at(part.at(-3) ?? part[0]);
        const angle = Math.atan2(ey - py, ex - px);
        ctx.fillStyle = rgba(LIME, ghostAlpha);
        ctx.beginPath();
        ctx.moveTo(ex + Math.cos(angle) * 9, ey + Math.sin(angle) * 9);
        ctx.lineTo(ex + Math.cos(angle + 2.5) * 9, ey + Math.sin(angle + 2.5) * 9);
        ctx.lineTo(ex + Math.cos(angle - 2.5) * 9, ey + Math.sin(angle - 2.5) * 9);
        ctx.fill();
      }
    }
    if (f.tryTag > 0) label('RUN INTO SPACE', at(lesson.tryTag), '500 12px "DM Mono", monospace', rgba(LIME, f.tryTag));
    // the next match: pass, run into the space, the ball back
    ctx.strokeStyle = rgba(PAPER, 0.55);
    ctx.lineWidth = 1.4;
    if (f.pass > 0) {
      polyline(partOf(lesson.pass, f.pass), fit);
      ctx.stroke();
    }
    if (f.back > 0) {
      polyline(partOf(lesson.back, f.back), fit);
      ctx.stroke();
    }
    const run = partOf(lesson.run, f.run);
    if (run.length > 1) {
      for (const [style, width] of glow ? [] : [[rgba(LIME, 0.18), 9], [rgba(LIME, 0.95), 2.8]]) {
        ctx.strokeStyle = style;
        ctx.lineWidth = width;
        polyline(run, fit);
        ctx.stroke();
      }
    }
    const you = run.length ? run.at(-1) : lesson.you;
    const ball = f.back > 0 ? partOf(lesson.back, f.back).at(-1) : f.pass > 0 ? partOf(lesson.pass, f.pass).at(-1) : lesson.you;
    if (low > 0) {
      const standing = [];
      const add = ([x, y], colour, lit) => standing.push({ depth: fit.depth(x, y), draw: () => drawPlayer(fit, { x, y }, colour, radius, low, lit) });
      lesson.rivals.forEach((rival) => add(rival, RIVAL, false));
      add(lesson.mate, PAPER, false);
      add(you, LIME, true);
      if (rig > 0) standing.push(...rigOf(fit, f, rig));
      standing.sort((a, b) => a.depth - b.depth).forEach(({ draw }) => draw());
      // the ball last: it's small, and at the end it lands at your feet, in front of you
      drawBall(fit, ball, radius, low, shown);
      // Ball back: a ring on the ground round you
      if (f.there > 0) {
        ctx.strokeStyle = rgba(LIME, 0.8 * f.there);
        ctx.lineWidth = 1.2;
        polyline(Array.from({ length: 41 }, (_, i) => [you[0] + 1.1 * Math.cos((i / 40) * Math.PI * 2), you[1] + 1.1 * Math.sin((i / 40) * Math.PI * 2)]), fit);
        ctx.stroke();
      }
    } else {
      const [yx, yy] = at(you);
      dot(yx, yy, radius * 1.4, LIME, shown, 1);
      if (f.there > 0) ring(yx, yy, radius * 3.2, LIME, 0.8 * f.there);
      drawBall(fit, ball, radius, 0, shown);
    }
    if (f.there > 0) label('Ball back.', at(lesson.there), `600 ${Math.round(Math.max(20, Math.min(46, fit.scale * 1.1)))}px "Space Grotesk", sans-serif`, rgba(LIME, f.there));
    ctx.restore();
  }

  function render() {
    if (!model || !size.width) return;
    const f = findFrame(progress, model.window);
    // the line between the words and the pitch appears once the drawing has moved across
    section.style.setProperty('--pitch-reveal', ramp(f.stage, 0.5, 1).toFixed(3));
    if (!pickedByYou && progress < STEPS[2]) {
      chosen = null;
      status.textContent = '';
    }
    else if (chosen === null && progress >= AUTO_PICK_AT) chosen = SUGGESTED;
    applyBeats(beats, progress);
    const fills = STEPS.map((at, k) => ramp(progress, at, STEPS[k + 1] ?? 1).toFixed(3));
    if (fills.join() !== filled) {
      filled = fills.join();
      segments.forEach((segment, k) => segment.style.setProperty('--fill', fills[k]));
    }

    // Skip the canvas when nothing on it would change (the match holds while you choose,
    // and scrolling within a held beat used to redraw the same picture every frame).
    const tagNow = pickedByYou ? 1 - ramp(progress, 0.71, 0.74) : f.tag;
    const key = [f.rise, f.stage, f.kf, f.hint, f.others, tagNow, f.path, f.overlay, f.space, f.ghost, f.ghostFade, f.tryTag, f.pass, f.run, f.back, f.there, f.lit, f.cover, f.spaces]
      .map((value) => value.toFixed(4)).join() + `|${chosen}|${hovered}|${nudge.toFixed(3)}|${pulse.toFixed(3)}|${size.width}x${size.height}`;
    if (key === drawnKey) return;
    drawnKey = key;

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, size.width, size.height);
    const fit = viewFor(f);
    const radius = Math.max(3.2, Math.min(5.5, fit.scale * 0.3));
    // how much of the match-day drawing is left: all of it until the camera rises. The
    // goals, the mast and what the cameras film leave in the first half of the rise.
    const low = 1 - smoothstep(f.rise);
    const rig = 1 - smoothstep(ramp(f.rise, 0, 0.55));
    if (low > 0) drawTurf(fit, low);
    drawPitch(fit, f.lines);
    if (rig > 0 && f.cover > 0) drawCover(fit, f.cover, rig);

    const chosenTrack = chosen === null ? null : model.byGid.get(chosen);
    const first = chosenTrack ? chosenTrack.points[0].kf : 0;
    const last = chosenTrack ? chosenTrack.points.at(-1).kf : 0;
    const kfPath = lerp(first, last, f.path);
    if (clockOut) clockOut.textContent = clock((f.path > 0 ? kfPath : f.kf) / model.kfHz);

    if (glow) glow.frame(glowState(f, fit, chosenTrack, kfPath));

    dots = [];
    if (f.rise < 1) {
      // 06: the camera is back down for your next match
      if (chosenTrack && f.overlay > 0) drawLesson(fit, f, radius, lessonFor(chosen), low, rig);
      else {
        drawStanding(fit, f, radius, low, rig);
        if (rig > 0 && f.cover > 0) drawRays(fit, f.cover, rig);
      }
      return;
    }
    for (const track of model.tracks) {
      if (track.gid === chosen) continue;
      const now = positionAt(track, f.kf);
      if (!now) continue;
      // everyone comes back, faintly, while the open space around them is shown
      const alpha = f.crowd * Math.max(f.others, glow ? 0.5 * f.spaces : 0);
      if (alpha <= 0.01) continue;
      const colour = colourOf(track);
      const [x, y] = fit.at(now.x, now.y);
      drawTail(fit, track, f.kf, colour, alpha, [x, y]);
      if (f.hint > 0) ring(x, y, radius + 7, track.gid === hovered ? LIME : PAPER, (track.gid === hovered ? 0.9 : 0.4) * f.hint * alpha);
      // while nobody is chosen, a ring swells out of each player in turn: tap one
      if (f.hint > 0 && pulse >= 0 && chosen === null) {
        const phase = (pulse + ((track.gid * 0.37) % 1)) % 1;
        ring(x, y, radius + 7 + phase * 16, LIME, (1 - phase) * 0.55 * f.hint * alpha, 1.4);
      }
      dot(x, y, radius, colour, 0.9 * alpha);
      if (track.gid === hovered && chosen === null) drawTag(x, y, radius, 'THIS PLAYER?', f.hint * alpha);
      if (f.crowd * f.others > 0.3) dots.push({ gid: track.gid, x, y });
    }

    if (chosenTrack) {
      const real = 1 - 0.85 * f.overlay;
      if (f.path > 0) drawPath(fit, kfPath, real);
      const at = f.path > 0 ? kfPath : f.kf;
      const head = positionAt(chosenTrack, at, 30) ?? chosenTrack.points.at(-1);
      const [x, y] = fit.at(head.x, head.y);
      dots.push({ gid: chosen, x, y });
      if (f.hint > 0) ring(x, y, radius + 7, LIME, 0.9 * f.hint);
      dot(x, y, radius * 1.4, LIME, f.crowd * (1 - f.overlay), 1);
      // A visitor's choice is theirs. An automatic or requested continuation stays
      // explicitly labelled as an example, because Skillytics does not identify them.
      const tag = pickedByYou ? 1 - ramp(progress, 0.71, 0.74) : f.tag;
      if (tag > 0) {
        const label = pickedByYou ? 'THAT’S ME' : 'EXAMPLE PLAYER';
        drawTag(x, y, radius, label, tag);
      }
      if (glow && f.spaces > 0) {
        const spot = spotFor(chosen, f.kf);
        if (spot.clear > 5) label('OPEN SPACE', fit.at(...spot.at), '500 12px "DM Mono", monospace', rgba([158, 230, 250], 0.95 * f.spaces));
      }
      if (f.overlay > 0) drawLesson(fit, f, radius, lessonFor(chosen));
    }
  }

  const othersAt = (kf) => model.tracks
    .filter((track) => track.gid !== chosen)
    .map((track) => positionAt(track, kf))
    .filter(Boolean)
    .map(({ x, y }) => [x, y]);

  // the most open spot on the pitch at the held moment, for the label
  function spotFor(gid, kf) {
    const key = `${gid}|${Math.round(kf)}`;
    if (!spots.has(key)) spots.set(key, openSpace(othersAt(kf), model.bounds));
    return spots.get(key);
  }

  // What the shader layer lights this frame, in metres on the pitch, with the same
  // projection the drawing uses (the three points give it the whole ground plane).
  function glowState(f, fit, chosenTrack, kfPath) {
    const a = fit.at(0, 0);
    const b = fit.at(1, 0);
    const c = fit.at(0, 1);
    const state = { active: false, a, bx: [b[0] - a[0], b[1] - a[1]], cy: [c[0] - a[0], c[1] - a[1]], bounds: model.bounds };
    if (!chosenTrack || (f.path <= 0 && f.overlay <= 0)) return state;
    state.active = true;
    const real = 1 - f.overlay;
    if (f.path > 0 && real > 0) {
      const head = positionAt(chosenTrack, kfPath, 30) ?? chosenTrack.points.at(-1);
      const arriving = Math.min(1, f.path * 14);
      state.heat = { id: chosen, points: chosenTrack.points, upTo: Math.floor(kfPath), amount: real * arriving };
      state.head = [head.x, head.y, real * arriving * (1 - 0.6 * f.spaces)];
      if (f.spaces > 0) {
        state.others = othersAt(f.kf);
        state.spaces = f.spaces * real;
      }
    }
    if (f.overlay > 0) {
      const lesson = lessonFor(chosen);
      const settled = 1 - 0.55 * f.there;
      state.rivals = lesson.rivals;
      state.cover = f.space * settled;
      state.pocket = { at: lesson.space.at, r: lesson.space.r, amount: f.space * settled };
      const run = partOf(lesson.run, f.run);
      if (run.length > 1) state.line = { points: run, amount: 1, dashed: false };
      else if (f.ghost > 0 && f.ghostFade > 0) state.line = { points: partOf(lesson.ghost, f.ghost), amount: f.ghostFade, dashed: true };
      const you = run.length ? run.at(-1) : lesson.you;
      state.shock = [you[0], you[1], f.there];
    }
    return state;
  }

  const scene = {
    el: section,
    setData(tracking) {
      const tracks = tracksFrom(tracking);
      const suggested = tracks.get(SUGGESTED);
      if (!suggested) return;
      const freeze = freezeFrame(tracking.players, 45, 140);
      const bounds = playBounds(tracking, 1.2);
      const day = matchDay(bounds);
      model = {
        tracks: [...tracks.values()],
        byGid: tracks,
        homeTeam: suggested.team,
        bounds,
        day,
        extent: matchDayExtent(day),
        kfHz: tracking.meta.kf_hz,
        window: { start: 1, freeze, idle: 0 },
      };
      resize();
      wake();
    },
    // hand over the shader layer for steps 04–06; without one the scene draws its own lines
    setGlow(layer) {
      glow = layer;
      drawnKey = '';
      render();
    },
    update(p) {
      progress = p;
      render();
      wake();
      wakePulse();
    },
  };

  // While the opening line is up and the scene is on screen, the match plays on its own in
  // real time, like a film of match day. Scroll takes over from wherever it got to.
  let onScreen = false;
  let idleFrame = null;
  let idleLast = 0;
  let idleDrawn = 0;
  function playIdle(now) {
    idleFrame = null;
    if (!model || !onScreen || progress >= PLAYS_ON_ITS_OWN_UNTIL) {
      idleLast = 0;
      return;
    }
    const dt = idleLast ? Math.min(0.1, (now - idleLast) / 1000) : 0;
    idleLast = now;
    const limit = (model.window.freeze - model.window.start) * 0.5;
    model.window.idle = playOn(model.window.idle, dt, model.kfHz, limit);
    // phones draw it at most 30 times a second
    if (!coarse || now - idleDrawn > 32) {
      idleDrawn = now;
      render();
    }
    if (model.window.idle < limit) idleFrame = requestAnimationFrame(playIdle);
    else idleLast = 0;
  }
  // While you choose, the rings round the players pulse one after another (at most 30
  // times a second), and stop as soon as someone is chosen or the beat is over.
  let pulseFrame = null;
  let pulseDrawn = 0;
  const pulsing = () => model && onScreen && chosen === null && progress >= STEPS[2] && progress < AUTO_PICK_AT;
  function pulseTick(now) {
    pulseFrame = null;
    if (!pulsing()) {
      if (pulse !== -1) {
        pulse = -1;
        render();
      }
      return;
    }
    if (now - pulseDrawn > 32) {
      pulseDrawn = now;
      pulse = (now % 1800) / 1800;
      render();
    }
    pulseFrame = requestAnimationFrame(pulseTick);
  }
  function wakePulse() {
    if (pulseFrame === null && pulsing()) pulseFrame = requestAnimationFrame(pulseTick);
  }

  function wake() {
    if (idleFrame === null && model && onScreen && progress < PLAYS_ON_ITS_OWN_UNTIL) idleFrame = requestAnimationFrame(playIdle);
  }
  if ('IntersectionObserver' in window) {
    new IntersectionObserver(([entry]) => {
      onScreen = entry.isIntersecting;
      wake();
      wakePulse();
    }).observe(section);
  }

  function resize() {
    const rect = canvas.getBoundingClientRect();
    size = { width: rect.width, height: rect.height };
    if (!size.width || !size.height) return;
    canvas.width = Math.round(size.width * dpr);
    canvas.height = Math.round(size.height * dpr);
    drawnKey = '';
    render();
  }
  new ResizeObserver(resize).observe(canvas);

  // Find yourself: tap (or click) the player you were, while the match holds.
  const canTap = () => model && progress >= STEPS[2] && progress < STEPS[4];
  const local = (event) => {
    const rect = canvas.getBoundingClientRect();
    return [event.clientX - rect.left, event.clientY - rect.top];
  };
  canvas.addEventListener('click', (event) => {
    if (!canTap()) return;
    const gid = nearestPlayer(dots, ...local(event), reach);
    if (gid !== null) choose(gid, true);
  });
  if (!coarse) {
    canvas.addEventListener('pointermove', (event) => {
      // While the camera is low, the drawing turns a little with the pointer.
      if (model && (progress < RISEN_AT || progress > NEXT_GAME_AT)) {
        nudge = (event.clientX / window.innerWidth - 0.5) * 0.24;
        render();
        return;
      }
      const next = canTap() ? nearestPlayer(dots, ...local(event), reach) : null;
      canvas.style.cursor = next === null ? '' : 'pointer';
      if (next !== hovered) {
        hovered = next;
        render();
      }
    });
  }
  // Follow an explicitly labelled example and go straight to the next beat.
  section.querySelector('[data-find-pick]')?.addEventListener('click', () => {
    choose(SUGGESTED, false);
    const top = section.getBoundingClientRect().top + window.scrollY;
    window.scrollTo({ top: top + (section.offsetHeight - window.innerHeight) * 0.62, behavior: 'smooth' });
  });

  return scene;
}
