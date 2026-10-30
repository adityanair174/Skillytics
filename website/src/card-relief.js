// The card's picture as a contour model: the real zones of the pilot player cut as plates,
// one per zone, stacked like a topographic model on a small night pitch. Every match adds
// height: the plates rise one at a time as the card fills in, until the top one, where they
// spent most time, is lit. It's drawn with the match scene's camera (pitch-view.js), looking
// down from a corner, a little lower as the model grows.
// The geometry has no DOM, so the tests can import it; drawing needs a canvas.

import { CONTOUR_LEVELS, contourSegments } from './modules/contours.js';
import { pitchView } from './pitch-view.js';
import { clamp, lerp, smoothstep } from './modules/timeline.js';

// The top of the model, in metres on the pitch's scale; every plate is an equal share.
export const RELIEF_HEIGHT = 5.6;
const TURF_DEPTH = 0.7;

const LIME = [203, 250, 115];
const PAPER = [238, 238, 229];
const DUSK = [22, 38, 25];
const TURF = { top: [17, 27, 19], lit: [12, 19, 14], dark: [7, 11, 8] };
const rgba = ([r, g, b], a = 1) => `rgba(${r},${g},${b},${a.toFixed(3)})`;
const mix = (a, b, u) => a.map((value, i) => Math.round(lerp(value, b[i], u)));
const darker = (colour, amount) => colour.map((value) => Math.round(value * (1 - amount)));

// A plate's colour: dusk green where they only passed through, rising to lime at the top.
export const plateColour = (k, count) => (k === count - 1 ? LIME : mix(DUSK, LIME, 0.1 + 0.6 * (k / (count - 1)) ** 1.4));

// The heat field with everything outside the pitch cleared, so the model stops at the lines.
// Upsampled sample (gx, gy) sits at ((gx / 2 + 0.5) cell, (gy / 2 + 0.5) cell) metres.
export function fieldInside(field, cell, bounds) {
  const values = Float32Array.from(field.values);
  for (let gy = 0; gy < field.ny; gy += 1) {
    const y = (gy / 2 + 0.5) * cell;
    for (let gx = 0; gx < field.nx; gx += 1) {
      const x = (gx / 2 + 0.5) * cell;
      if (x < bounds.x0 || x > bounds.x1 || y < bounds.y0 || y > bounds.y1) values[gy * field.nx + gx] = 0;
    }
  }
  return { ...field, values };
}

// The walls of every plate, in metres: each contour segment, turned so that walking from
// its first end to its second keeps the plate on the same hand, with the way it faces out.
export function reliefLevels(field, cell, levels = CONTOUR_LEVELS) {
  const at = (gx, gy) => field.values[gy * field.nx + gx];
  const sample = (x, y) => {
    const fx = (x / cell - 0.5) * 2;
    const fy = (y / cell - 0.5) * 2;
    const x0 = Math.floor(fx);
    const y0 = Math.floor(fy);
    if (x0 < 0 || y0 < 0 || x0 >= field.nx - 1 || y0 >= field.ny - 1) return 0;
    const u = fx - x0;
    const v = fy - y0;
    return (at(x0, y0) * (1 - u) + at(x0 + 1, y0) * u) * (1 - v) + (at(x0, y0 + 1) * (1 - u) + at(x0 + 1, y0 + 1) * u) * v;
  };
  const metres = ([gx, gy]) => [(gx / 2 + 0.5) * cell, (gy / 2 + 0.5) * cell];
  return levels.map((level) => ({
    level,
    walls: contourSegments(field.values, field.nx, field.ny, level).map(([p, q]) => {
      let [ax, ay] = metres(p);
      let [bx, by] = metres(q);
      const length = Math.hypot(bx - ax, by - ay) || 1;
      let nx = (by - ay) / length;
      let ny = -(bx - ax) / length;
      // step off the middle: if that's still on the plate, the outside is the other way
      if (sample((ax + bx) / 2 + nx * cell * 0.6, (ay + by) / 2 + ny * cell * 0.6) >= level) {
        nx = -nx;
        ny = -ny;
      }
      if ((bx - ax) * ny - (by - ay) * nx < 0) [ax, ay, bx, by] = [bx, by, ax, ay];
      return [ax, ay, bx, by, nx, ny];
    }),
  }));
}

// Each plate's bottom and top (metres) once `rings` zones have arrived (as ringsAt in
// card.js): a plate rises from the one below as its zone fills in.
export function terraces(rings, count = CONTOUR_LEVELS.length, height = RELIEF_HEIGHT) {
  const step = height / count;
  let below = 0;
  return Array.from({ length: count }, (_, k) => {
    const grow = smoothstep(clamp(rings - k));
    const plate = { bottom: below, top: below + step * grow, grow };
    below = plate.top;
    return plate;
  });
}

// The card's camera: higher (more map) for a first match, lower (more model) as the plates
// build up, turning slowly with the scroll and, on desktop, with the pointer (-0.5..0.5).
export function cardCamera(p, pointer = 0) {
  return { rise: lerp(0.42, 0.16, smoothstep(clamp(p))), nudge: lerp(-0.14, 0.12, clamp(p)) + pointer * 0.3 };
}

// Points that keep the whole model in its window: the turf, and the top above the busiest spot.
export function reliefExtent(bounds, peak) {
  const turf = turfOf(bounds);
  const ground = [[turf.x0, turf.y0], [turf.x1, turf.y0], [turf.x1, turf.y1], [turf.x0, turf.y1]];
  return [...ground.map(([x, y]) => [x, y, 0]), ...ground.map(([x, y]) => [x, y, -TURF_DEPTH]), [peak[0], peak[1], RELIEF_HEIGHT + 0.6]];
}

const turfOf = ({ x0, x1, y0, y1 }) => ({ x0: x0 - 0.8, x1: x1 + 0.8, y0: y0 - 0.8, y1: y1 + 0.8 });

// ---------- Drawing (needs a canvas) ----------

// One image per zone, in the plate's top colour, for laying each plate's top flat.
export function plateTops(field, levels = CONTOUR_LEVELS) {
  return levels.map((level, k) => {
    const canvas = document.createElement('canvas');
    canvas.width = field.nx;
    canvas.height = field.ny;
    const ctx = canvas.getContext('2d');
    const image = ctx.createImageData(field.nx, field.ny);
    const [r, g, b] = mix(plateColour(k, levels.length), PAPER, k === levels.length - 1 ? 0 : 0.08);
    field.values.forEach((value, index) => {
      if (value >= level) image.data.set([r, g, b, 255], index * 4);
    });
    ctx.putImageData(image, 0, 0);
    return canvas;
  });
}

function path(ctx, view, points) {
  ctx.beginPath();
  points.forEach(([x, y, z = 0], index) => {
    const [sx, sy] = view.at(x, y, z);
    if (index === 0) ctx.moveTo(sx, sy);
    else ctx.lineTo(sx, sy);
  });
}

// An image laid flat at height z, its pixels on the heat grid (as the flat card's zones).
function layFlat(ctx, view, image, field, cell, z) {
  const [ox, oy] = view.at(0, 0, z);
  const [ax, ay] = view.at(1, 0, z);
  const [bx, by] = view.at(0, 1, z);
  ctx.save();
  ctx.transform(ax - ox, ay - oy, bx - ox, by - oy, ox, oy);
  ctx.drawImage(image, cell / 4, cell / 4, (field.nx * cell) / 2, (field.ny * cell) / 2);
  ctx.restore();
}

// relief: { bounds, peak, cell, field, levels, tops, extent }. rings as ringsAt in card.js.
export function drawRelief(ctx, width, height, relief, rings, { p = 1, pointer = 0 } = {}) {
  const { bounds, peak, cell, field, levels, tops } = relief;
  const unit = width / 320;
  const pad = Math.max(10, width * 0.05);
  const camera = cardCamera(p, pointer);
  const view = pitchView(bounds, { x: pad, y: pad * 1.3, w: width - pad * 2, h: height - pad * 2.3 }, {
    rise: camera.rise,
    upright: false,
    extra: relief.extent,
    nudge: camera.nudge,
    whole: true,
  });

  ctx.clearRect(0, 0, width, height);
  const glow = ctx.createRadialGradient(width * 0.5, height * 0.45, 0, width * 0.5, height * 0.5, Math.max(width, height) * 0.75);
  glow.addColorStop(0, '#142316');
  glow.addColorStop(1, '#070c08');
  ctx.fillStyle = glow;
  ctx.fillRect(0, 0, width, height);

  // the turf: the sides you can see (the left one lighter), then its top and the lines
  const turf = turfOf(bounds);
  const sides = [
    { normal: [0, 1], from: [turf.x0, turf.y1], to: [turf.x1, turf.y1] },
    { normal: [1, 0], from: [turf.x1, turf.y1], to: [turf.x1, turf.y0] },
    { normal: [0, -1], from: [turf.x1, turf.y0], to: [turf.x0, turf.y0] },
    { normal: [-1, 0], from: [turf.x0, turf.y0], to: [turf.x0, turf.y1] },
  ];
  ctx.lineWidth = 0.8;
  for (const { normal, from, to } of sides) {
    if (view.facing(...normal) <= 0.001) continue;
    path(ctx, view, [[...from, 0], [...to, 0], [...to, -TURF_DEPTH], [...from, -TURF_DEPTH]]);
    ctx.closePath();
    ctx.fillStyle = rgba(view.side(...normal) < 0 ? TURF.lit : TURF.dark);
    ctx.fill();
    ctx.strokeStyle = rgba(PAPER, 0.12);
    ctx.stroke();
  }
  path(ctx, view, [[turf.x0, turf.y0], [turf.x1, turf.y0], [turf.x1, turf.y1], [turf.x0, turf.y1]]);
  ctx.closePath();
  ctx.fillStyle = rgba(TURF.top);
  ctx.fill();
  ctx.strokeStyle = rgba(PAPER, 0.12);
  ctx.stroke();
  const { x0, x1, y0, y1 } = bounds;
  const midX = (x0 + x1) / 2;
  const midY = (y0 + y1) / 2;
  const ring = (cx, cy, r, from, to, steps = 40) => Array.from({ length: steps + 1 }, (_, i) => {
    const angle = lerp(from, to, i / steps);
    return [cx + r * Math.cos(angle), cy + r * Math.sin(angle)];
  });
  ctx.strokeStyle = rgba(PAPER, 0.18);
  ctx.lineWidth = unit;
  for (const points of [
    [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]],
    [[midX, y0], [midX, y1]],
    ring(midX, midY, 3, 0, Math.PI * 2, 64),
    ring(x0, midY, 4.5, -Math.PI / 2, Math.PI / 2),
    ring(x1, midY, 4.5, Math.PI / 2, Math.PI * 1.5),
  ]) {
    path(ctx, view, points);
    ctx.stroke();
  }

  // the plates, bottom up: the walls you can see in three tones by the way they face,
  // then the plate's top, then its edge
  const plates = terraces(rings, levels.length);
  const last = levels.length - 1;
  levels.forEach(({ walls }, k) => {
    const { bottom, top, grow } = plates[k];
    if (grow <= 0.001) return;
    const colour = plateColour(k, levels.length);
    const tones = [[], [], []];
    for (const wall of walls) {
      const [, , , , nx, ny] = wall;
      if (view.facing(nx, ny) <= 0) continue;
      const side = view.side(nx, ny);
      tones[side < -0.35 ? 0 : side < 0.35 ? 1 : 2].push(wall);
    }
    tones.forEach((batch, tone) => {
      if (!batch.length) return;
      ctx.beginPath();
      for (const [ax, ay, bx, by] of batch) {
        const [a0x, a0y] = view.at(ax, ay, bottom);
        const [b0x, b0y] = view.at(bx, by, bottom);
        const [b1x, b1y] = view.at(bx, by, top);
        const [a1x, a1y] = view.at(ax, ay, top);
        ctx.moveTo(a0x, a0y);
        ctx.lineTo(b0x, b0y);
        ctx.lineTo(b1x, b1y);
        ctx.lineTo(a1x, a1y);
        ctx.closePath();
      }
      ctx.fillStyle = rgba(darker(colour, [0.3, 0.48, 0.64][tone]));
      ctx.fill();
    });
    ctx.globalAlpha = clamp(grow * 1.6);
    layFlat(ctx, view, tops[k], field, cell, top);
    ctx.globalAlpha = 1;
    ctx.strokeStyle = rgba(k === last ? LIME : mix(colour, LIME, 0.35), (0.4 + 0.07 * k) * grow);
    ctx.lineWidth = (0.7 + 0.1 * k) * unit;
    ctx.beginPath();
    for (const [ax, ay, bx, by] of walls) {
      const [sx, sy] = view.at(ax, ay, top);
      const [ex, ey] = view.at(bx, by, top);
      ctx.moveTo(sx, sy);
      ctx.lineTo(ex, ey);
    }
    ctx.stroke();
  });

  // where they spent most time, marked on the top plate once it's there
  const marked = clamp(rings - last);
  if (marked > 0) {
    const [px, py] = view.at(peak[0], peak[1], plates[last].top);
    ctx.globalAlpha = marked;
    ctx.fillStyle = rgba(LIME);
    ctx.beginPath();
    ctx.arc(px, py, 2.8 * unit, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = rgba(LIME, 0.85);
    ctx.lineWidth = unit;
    ctx.beginPath();
    ctx.ellipse(px, py, 8 * unit, 8 * unit * Math.sin(view.tilt), 0, 0, Math.PI * 2);
    ctx.stroke();
    const size = Math.max(8, 8.5 * unit);
    ctx.font = `500 ${size.toFixed(1)}px "DM Mono", monospace`;
    const label = 'MOST TIME HERE';
    const wide = ctx.measureText(label).width;
    // beside the spot when it fits clear of the card's stamp (58px, 12px from the top right
    // corner), otherwise under it; a dark backing keeps it readable over the plates
    let lx = px + 13 * unit;
    let ly = py + 3 * unit;
    if (lx + wide > width - pad || (lx + wide > width - 78 && ly - size < 82)) {
      lx = px - wide / 2;
      ly = py + 14 * unit + size;
    }
    ctx.fillStyle = 'rgba(7, 12, 8, .6)';
    ctx.fillRect(lx - 4 * unit, ly - size, wide + 8 * unit, size + 4 * unit);
    ctx.fillStyle = rgba(PAPER, 0.92);
    ctx.fillText(label, lx, ly);
    ctx.globalAlpha = 1;
  }
}
