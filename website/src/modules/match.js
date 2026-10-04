// Moment 3, "A real match": 47 seconds of real pilot tracking, seen from above and
// played by scrolling. Every player appears, then one is picked out and their path
// is kept; at the end only that path is left. The ball isn't drawn: its track in
// this export is too noisy to show as fact.

import { FOLLOW, chaikin, clock, fitPitch, pathUntil, playBounds, positionAt, replayFrame, tracksFrom } from './replay.js';
import { applyBeats } from './scenes.js';
import { lerp } from './timeline.js';

const LIME = [203, 250, 115];
const PAPER = [238, 238, 229];
const RIVAL = [124, 138, 118];
const KEEPER = [176, 186, 170];
const TAIL_STEPS = 6;

const rgba = ([r, g, b], a) => `rgba(${r},${g},${b},${a.toFixed(3)})`;
const mixColour = (a, b, u) => a.map((value, i) => Math.round(lerp(value, b[i], u)));

export function mountMatch(section) {
  const canvas = section.querySelector('[data-match-canvas]');
  const ctx = canvas.getContext('2d');
  const beats = section.querySelectorAll('[data-beat]');
  const clockOut = section.querySelector('[data-match-clock]');
  // phones redraw this on every scroll frame: a little less resolution keeps it smooth
  const dpr = Math.min(window.devicePixelRatio || 1, window.matchMedia('(pointer: coarse)').matches ? 1.5 : 2);
  let model = null;
  let width = 0;
  let height = 0;

  const scene = {
    el: section,
    p: 0,
    setData(data) {
      const tracks = tracksFrom(data);
      const you = tracks.get(FOLLOW.gid);
      if (!you) return;
      model = {
        others: [...tracks.values()].filter((track) => track.gid !== FOLLOW.gid),
        you,
        path: chaikin(you.points.filter((point) => point.kf >= FOLLOW.from && point.kf <= FOLLOW.to), 2),
        bounds: playBounds(data, 1.2),
        kfHz: data.meta.kf_hz,
      };
      resize();
    },
    update(p) {
      scene.p = p;
      applyBeats(beats, p);
      draw();
    },
  };

  function resize() {
    const rect = canvas.getBoundingClientRect();
    width = rect.width;
    height = rect.height;
    if (!width || !height) return;
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    draw();
  }
  new ResizeObserver(resize).observe(canvas);

  // Room for the label above and the captions below.
  function stage() {
    const phone = width < 680;
    const side = phone ? 18 : Math.max(48, width * 0.06);
    const top = phone ? 118 : 108;
    const bottom = phone ? 168 : 128;
    return { x: side, y: top, w: width - side * 2, h: Math.max(80, height - top - bottom) };
  }

  function line(points, fit) {
    ctx.beginPath();
    points.forEach(([x, y], i) => {
      const [sx, sy] = fit.at(x, y);
      if (i === 0) ctx.moveTo(sx, sy);
      else ctx.lineTo(sx, sy);
    });
  }

  const arc = (cx, cy, r, from, to, steps = 40) =>
    Array.from({ length: steps + 1 }, (_, i) => {
      const angle = lerp(from, to, i / steps);
      return [cx + r * Math.cos(angle), cy + r * Math.sin(angle)];
    });

  function drawPitch(fit, alpha) {
    if (alpha <= 0) return;
    const { x0, x1, y0, y1 } = model.bounds;
    const inset = 0.4;
    const left = x0 + inset;
    const right = x1 - inset;
    const top = y0 + inset;
    const bottom = y1 - inset;
    const midX = (left + right) / 2;
    const midY = (top + bottom) / 2;
    // mown stripes, barely there
    const stripe = (right - left) / 10;
    for (let i = 0; i < 10; i += 2) {
      line([[left + i * stripe, top], [left + (i + 1) * stripe, top], [left + (i + 1) * stripe, bottom], [left + i * stripe, bottom]], fit);
      ctx.fillStyle = rgba([150, 200, 120], 0.03 * alpha);
      ctx.fill();
    }
    ctx.lineWidth = 1;
    ctx.strokeStyle = rgba(PAPER, 0.17 * alpha);
    line([[left, top], [right, top], [right, bottom], [left, bottom], [left, top]], fit);
    ctx.stroke();
    line([[midX, top], [midX, bottom]], fit);
    ctx.stroke();
    line(arc(midX, midY, 3, 0, Math.PI * 2, 64), fit);
    ctx.stroke();
    line(arc(left, midY, 4.5, -Math.PI / 2, Math.PI / 2), fit);
    ctx.stroke();
    line(arc(right, midY, 4.5, Math.PI / 2, Math.PI * 1.5), fit);
    ctx.stroke();
  }

  // Glows are a faint halo drawn underneath: canvas shadow blur is slow on phones.
  function dot(x, y, radius, colour, alpha, glow = 0) {
    if (glow) {
      ctx.fillStyle = rgba(colour, 0.2 * alpha * glow);
      ctx.beginPath();
      ctx.arc(x, y, radius * 2.6, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.fillStyle = rgba(colour, alpha);
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, Math.PI * 2);
    ctx.fill();
  }

  function drawCrowd(fit, frame, radius) {
    if (frame.crowd <= 0) return;
    for (const track of model.others) {
      const now = positionAt(track, frame.kf);
      if (!now) continue;
      const colour = track.team === model.you.team ? PAPER : track.team === 2 ? KEEPER : RIVAL;
      // a short tail: the last second, fading
      let previous = fit.at(now.x, now.y);
      for (let step = 1; step <= TAIL_STEPS; step += 1) {
        const back = positionAt(track, frame.kf - step * 0.5);
        if (!back) break;
        const point = fit.at(back.x, back.y);
        ctx.strokeStyle = rgba(colour, 0.32 * frame.crowd * (1 - step / (TAIL_STEPS + 1)));
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.moveTo(previous[0], previous[1]);
        ctx.lineTo(point[0], point[1]);
        ctx.stroke();
        previous = point;
      }
      const [x, y] = fit.at(now.x, now.y);
      dot(x, y, radius, colour, 0.9 * frame.crowd);
    }
  }

  function drawYou(fit, frame, radius) {
    const walked = pathUntil(model.path, frame.kf);
    if (!walked.length) return;
    if (frame.trail > 0) {
      const shown = walked.slice(0, Math.max(2, Math.round(walked.length * frame.trail))).map((point) => [point.x, point.y]);
      ctx.save();
      ctx.lineJoin = 'round';
      ctx.lineCap = 'round';
      // the glow: a wide, faint line underneath
      ctx.strokeStyle = rgba(LIME, 0.14 + 0.12 * frame.glow);
      ctx.lineWidth = lerp(7, 11, frame.glow);
      line(shown, fit);
      ctx.stroke();
      ctx.strokeStyle = rgba(LIME, 0.92);
      ctx.lineWidth = lerp(2, 2.8, frame.glow);
      line(shown, fit);
      ctx.stroke();
      ctx.restore();
    }
    const head = walked[walked.length - 1];
    const [x, y] = fit.at(head.x, head.y);
    if (frame.focus > 0 && frame.you > 0) {
      ctx.strokeStyle = rgba(LIME, 0.75 * frame.focus * frame.you);
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.arc(x, y, lerp(34, 14, frame.focus), 0, Math.PI * 2);
      ctx.stroke();
    }
    const colour = mixColour(PAPER, LIME, frame.focus);
    dot(x, y, lerp(radius, radius * 1.5, frame.focus), colour, frame.you, frame.focus);
    // once the match is over, a small mark where the path ends
    if (frame.glow > 0) dot(x, y, 3, LIME, frame.glow);
  }

  function draw() {
    if (!model || !width) return;
    const frame = replayFrame(scene.p);
    if (clockOut) clockOut.textContent = clock((frame.kf - FOLLOW.from) / model.kfHz);
    section.style.setProperty('--end', frame.glow.toFixed(3));
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);
    const fit = fitPitch(model.bounds, stage());
    const radius = Math.max(3, Math.min(5, fit.scale * 0.28));
    drawPitch(fit, frame.lines);
    drawCrowd(fit, frame, radius);
    drawYou(fit, frame, radius);
  }

  return scene;
}
