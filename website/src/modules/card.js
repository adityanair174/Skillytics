// Moment 5, "Your card": a player card that fills in from Match 01 to Match 20.
// Its picture is real: the pilot player's heat drawn as contour lines (more rings
// each stage, like a map being surveyed) under the path they ran in the replay.
// The card only earns its name at Match 12. Numbers and stages are illustrative.

import { heatContours } from './contours.js';
import { FOLLOW, chaikin, fitPitch, playBounds, tracksFrom } from './replay.js';
import { goToStage } from './scenes.js';
import { lerp, stageAt } from './timeline.js';

const PENDING = { title: 'Still finding out.', pending: true, line: 'One match in. Your card starts here.' };
const NAMED = { title: 'The box-to-box runner.', pending: false, line: 'From end to end, always finding the next piece of the game.' };
export const CARD_STAGES = [
  { match: 1, label: '01 / A starting point', copy: 'One game gives the movement somewhere to live.', ...PENDING, rings: 0, stats: { matches: 1, moments: 2, milestones: 0 } },
  { match: 5, label: '05 / A pattern appears', copy: 'The same spaces begin to feel like part of your game.', ...PENDING, line: 'A pattern is starting to show.', rings: 2, stats: { matches: 5, moments: 7, milestones: 1 } },
  { match: 12, label: '12 / Your game gets a name', copy: 'Enough matches to say how you play. Not a name you pick. One you earn.', ...NAMED, rings: 4, stats: { matches: 12, moments: 18, milestones: 2 } },
  { match: 20, label: '20 / A story you can keep', copy: 'The card becomes a record of showing up.', ...NAMED, rings: 7, stats: { matches: 20, moments: 31, milestones: 4 } },
];

const LIME = '#cbfa73';
const two = (value) => String(Math.round(value)).padStart(2, '0');

function line(ctx, fit, points) {
  ctx.beginPath();
  points.forEach(([x, y], index) => {
    const [sx, sy] = fit.at(x, y);
    if (index === 0) ctx.moveTo(sx, sy);
    else ctx.lineTo(sx, sy);
  });
}

const arc = (cx, cy, r, from, to, steps = 36) =>
  Array.from({ length: steps + 1 }, (_, i) => {
    const angle = lerp(from, to, i / steps);
    return [cx + r * Math.cos(angle), cy + r * Math.sin(angle)];
  });

// The card's picture, at any size: night pitch, contour rings, the real path.
// `rings` can be fractional while a new ring fades in.
export function drawArt(ctx, width, height, model, rings) {
  const unit = width / 320;
  const glow = ctx.createRadialGradient(width * 0.5, height * 0.45, 0, width * 0.5, height * 0.5, Math.max(width, height) * 0.75);
  glow.addColorStop(0, '#142316');
  glow.addColorStop(1, '#070c08');
  ctx.fillStyle = glow;
  ctx.fillRect(0, 0, width, height);

  const pad = Math.max(12, width * 0.07);
  const fit = fitPitch(model.bounds, { x: pad, y: pad, w: width - pad * 2, h: height - pad * 2 });
  const { x0, x1, y0, y1 } = model.bounds;
  const midX = (x0 + x1) / 2;
  const midY = (y0 + y1) / 2;
  ctx.lineWidth = unit;
  ctx.strokeStyle = 'rgba(238, 238, 229, .16)';
  line(ctx, fit, [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]);
  ctx.stroke();
  line(ctx, fit, [[midX, y0], [midX, y1]]);
  ctx.stroke();
  line(ctx, fit, arc(midX, midY, 3, 0, Math.PI * 2, 64));
  ctx.stroke();
  line(ctx, fit, arc(x0, midY, 4.5, -Math.PI / 2, Math.PI / 2));
  ctx.stroke();
  line(ctx, fit, arc(x1, midY, 4.5, Math.PI / 2, Math.PI * 1.5));
  ctx.stroke();

  // contour rings, inside the pitch; the newest one fades in
  ctx.save();
  const [cx0, cy0] = fit.at(x0, y0);
  const [cx1, cy1] = fit.at(x1, y1);
  ctx.beginPath();
  ctx.rect(Math.min(cx0, cx1), Math.min(cy0, cy1), Math.abs(cx1 - cx0), Math.abs(cy1 - cy0));
  ctx.clip();
  for (let level = 0; level < Math.ceil(rings); level += 1) {
    const fade = Math.min(1, rings - level);
    ctx.strokeStyle = `rgba(203, 250, 115, ${((0.22 + 0.09 * level) * fade).toFixed(3)})`;
    ctx.lineWidth = (0.8 + 0.14 * level) * unit;
    ctx.beginPath();
    for (const [[ax, ay], [bx, by]] of model.contours[level]) {
      const [sx, sy] = fit.at(ax, ay);
      const [ex, ey] = fit.at(bx, by);
      ctx.moveTo(sx, sy);
      ctx.lineTo(ex, ey);
    }
    ctx.stroke();
  }
  ctx.restore();

  // the path from the replay, brightest of all
  ctx.save();
  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';
  ctx.shadowColor = 'rgba(203, 250, 115, .8)';
  ctx.shadowBlur = 7 * unit;
  ctx.strokeStyle = LIME;
  ctx.lineWidth = 1.7 * unit;
  line(ctx, fit, model.trail.map(({ x, y }) => [x, y]));
  ctx.stroke();
  ctx.restore();
  const end = model.trail.at(-1);
  const [ex, ey] = fit.at(end.x, end.y);
  ctx.fillStyle = LIME;
  ctx.beginPath();
  ctx.arc(ex, ey, 2.6 * unit, 0, Math.PI * 2);
  ctx.fill();
}

// Animate values with rAF, or set them at once without motion. A new animation on
// the same key replaces the old one, so a fast scroll never has two fighting.
function tweens(motion) {
  const running = new Map();
  return (key, from, to, duration, step) => {
    running.get(key)?.();
    if (!motion) {
      step(to);
      return;
    }
    let cancelled = false;
    running.set(key, () => {
      cancelled = true;
    });
    const start = performance.now();
    const frame = (now) => {
      if (cancelled) return;
      const u = Math.min(1, Math.max(0, (now - start) / duration));
      step(lerp(from, to, 1 - (1 - u) ** 3));
      if (u < 1) requestAnimationFrame(frame);
      else running.delete(key);
    };
    requestAnimationFrame(frame);
  };
}

// Desktop: the card leans towards the pointer and the foil catches the light.
function initTilt(card) {
  if (!window.matchMedia('(pointer: fine)').matches || window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
  let frame = null;
  let pointer = null;
  const apply = () => {
    frame = null;
    if (!pointer) return;
    const { u, v } = pointer;
    card.style.setProperty('--px', `${(u * 100).toFixed(1)}%`);
    card.style.setProperty('--py', `${(v * 100).toFixed(1)}%`);
    card.style.setProperty('--rx', `${((0.5 - v) * 9).toFixed(2)}deg`);
    card.style.setProperty('--ry', `${((u - 0.5) * 11).toFixed(2)}deg`);
  };
  card.addEventListener('pointermove', (event) => {
    const rect = card.getBoundingClientRect();
    pointer = { u: (event.clientX - rect.left) / rect.width, v: (event.clientY - rect.top) / rect.height };
    card.classList.add('is-tilting');
    if (frame === null) frame = requestAnimationFrame(apply);
  });
  card.addEventListener('pointerleave', () => {
    pointer = null;
    card.classList.remove('is-tilting');
    ['--px', '--py', '--rx', '--ry'].forEach((name) => card.style.removeProperty(name));
  });
}

// The downloadable card: the same design, drawn for a 840 x 1260 image.
function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

function fitText(ctx, text, maxWidth, size, weight, family) {
  let px = size;
  ctx.font = `${weight} ${px}px ${family}`;
  while (ctx.measureText(text).width > maxWidth && px > 12) {
    px -= 2;
    ctx.font = `${weight} ${px}px ${family}`;
  }
}

const FRAMES = [
  ['#56664b', '#2c3927'],
  ['#cbfa73', '#4b5f38'],
  ['#ecffc7', '#cbfa73', '#657d3d'],
  ['#cbfa73', '#a8f0ff', '#ffffff', '#cbfa73', '#657d3d'],
];

async function cardImage(model, stageIndex, disclosure) {
  await document.fonts.ready;
  const stage = CARD_STAGES[stageIndex];
  const out = document.createElement('canvas');
  out.width = 840;
  out.height = 1260;
  const ctx = out.getContext('2d');
  ctx.fillStyle = '#0b120d';
  ctx.fillRect(0, 0, out.width, out.height);

  const x = 40;
  const y = 40;
  const w = 760;
  const h = 1080;
  const frame = ctx.createLinearGradient(x, y, x + w, y + h);
  FRAMES[stageIndex].forEach((colour, index, all) => frame.addColorStop(index / (all.length - 1), colour));
  ctx.fillStyle = frame;
  roundRect(ctx, x, y, w, h, 34);
  ctx.fill();
  const face = ctx.createLinearGradient(x, y, x, y + h);
  face.addColorStop(0, '#1d2b1e');
  face.addColorStop(1, '#0e1610');
  ctx.fillStyle = face;
  roundRect(ctx, x + 3, y + 3, w - 6, h - 6, 31);
  ctx.fill();

  const left = x + 40;
  const right = x + w - 40;
  ctx.fillStyle = '#eeeee5';
  ctx.font = '700 34px "Space Grotesk", sans-serif';
  ctx.fillText('skillytics®', left, y + 70);
  ctx.textAlign = 'right';
  ctx.font = '500 17px "DM Mono", monospace';
  ctx.fillStyle = '#b9c7b0';
  ctx.fillText('PILOT EDITION · 2026', right, y + 66);
  ctx.textAlign = 'left';

  // the picture
  const art = { x: x + 24, y: y + 100, w: w - 48, h: 560 };
  const picture = document.createElement('canvas');
  picture.width = art.w;
  picture.height = art.h;
  drawArt(picture.getContext('2d'), art.w, art.h, model, stage.rings);
  ctx.save();
  roundRect(ctx, art.x, art.y, art.w, art.h, 18);
  ctx.clip();
  ctx.drawImage(picture, art.x, art.y);
  ctx.restore();
  ctx.save();
  ctx.font = '600 230px "Space Grotesk", sans-serif';
  ctx.lineWidth = 2.5;
  ctx.strokeStyle = 'rgba(203, 250, 115, .72)';
  ctx.strokeText('07', art.x + 22, art.y + 200);
  ctx.restore();
  ctx.font = '500 15px "DM Mono", monospace';
  ctx.fillStyle = 'rgba(238, 238, 229, .78)';
  ctx.fillText('REAL MOVEMENT · PILOT MATCH', art.x + 24, art.y + art.h - 24);
  if (stage.match === 20) {
    ctx.save();
    ctx.translate(art.x + art.w - 78, art.y + 78);
    ctx.rotate((-14 * Math.PI) / 180);
    ctx.beginPath();
    ctx.arc(0, 0, 54, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(7, 12, 8, .6)';
    ctx.fill();
    ctx.strokeStyle = 'rgba(203, 250, 115, .8)';
    ctx.lineWidth = 2;
    ctx.stroke();
    ctx.textAlign = 'center';
    ctx.fillStyle = LIME;
    ctx.font = '600 42px "Space Grotesk", sans-serif';
    ctx.fillText('20', 0, 8);
    ctx.font = '500 14px "DM Mono", monospace';
    ctx.fillText('MATCHES', 0, 30);
    ctx.restore();
  }

  ctx.font = '600 19px "DM Mono", monospace';
  ctx.fillStyle = LIME;
  ctx.fillText('ADITYA · NO. 7', left, y + 712);
  ctx.textAlign = 'right';
  ctx.font = '500 16px "DM Mono", monospace';
  ctx.fillStyle = '#b9c7b0';
  ctx.fillText('PLAYER ID / 0007', right, y + 712);
  ctx.textAlign = 'left';
  fitText(ctx, stage.title, right - left, 60, 600, '"Space Grotesk", sans-serif');
  ctx.fillStyle = stage.pending ? '#93a08c' : '#eeeee5';
  ctx.fillText(stage.title, left, y + 784);
  fitText(ctx, stage.line, right - left, 22, 500, 'Manrope, sans-serif');
  ctx.fillStyle = '#bac6af';
  ctx.fillText(stage.line, left, y + 826);

  ctx.strokeStyle = 'rgba(255, 255, 255, .14)';
  ctx.lineWidth = 1.5;
  [y + 858, y + 990].forEach((rule) => {
    ctx.beginPath();
    ctx.moveTo(left, rule);
    ctx.lineTo(right, rule);
    ctx.stroke();
  });
  [[stage.stats.matches, 'MATCHES'], [stage.stats.moments, 'MOMENTS KEPT'], [stage.stats.milestones, 'MILESTONES']].forEach(([value, label], index) => {
    const cx = left + index * ((right - left) / 3);
    ctx.fillStyle = LIME;
    ctx.font = '600 64px "Space Grotesk", sans-serif';
    ctx.fillText(two(value), cx, y + 940);
    ctx.fillStyle = '#c9d4c0';
    ctx.font = '500 15px "DM Mono", monospace';
    ctx.fillText(label, cx, y + 970);
  });
  CARD_STAGES.forEach((_, index) => {
    ctx.fillStyle = index <= stageIndex ? LIME : 'rgba(255, 255, 255, .14)';
    ctx.fillRect(left + index * 46, y + 1030, 38, 5);
  });
  ctx.fillStyle = '#c9d4c0';
  ctx.font = '500 15px "DM Mono", monospace';
  ctx.fillText('STILL BECOMING', left + 200, y + 1038);
  ctx.fillStyle = 'rgba(162, 181, 140, .9)';
  [0, 4, 10, 13, 20, 23, 29, 37, 41, 44, 51, 54, 62, 66, 71, 78, 81, 87].forEach((bar) => ctx.fillRect(right - 180 + bar * 1.8, y + 1018, 2.4, 30));

  ctx.fillStyle = '#93a08c';
  ctx.font = '500 20px Manrope, sans-serif';
  ctx.fillText(disclosure, x, out.height - 52);
  return new Promise((resolve) => out.toBlob(resolve, 'image/png'));
}

export function mountCard(section) {
  const card = section.querySelector('[data-card]');
  const canvas = section.querySelector('[data-card-canvas]');
  const matchOut = section.querySelectorAll('[data-card-match-out]');
  const labelOut = section.querySelector('[data-card-label]');
  const copyOut = section.querySelector('[data-card-copy]');
  const title = card.querySelector('[data-card-title]');
  const lineOut = card.querySelector('[data-card-line]');
  const stats = Object.fromEntries([...card.querySelectorAll('[data-stat]')].map((element) => [element.dataset.stat, element]));
  const status = section.querySelector('[data-save-status]');
  const saveButton = section.querySelector('[data-save-card]');
  const buttons = [...section.querySelectorAll('[data-card-match]')];
  const motion = !window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const tween = tweens(motion);
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  let model = null;
  let active = -1;
  let rings = 0;

  const render = () => {
    const rect = canvas.getBoundingClientRect();
    if (!model || !rect.width || !rect.height) return;
    canvas.width = Math.round(rect.width * dpr);
    canvas.height = Math.round(rect.height * dpr);
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    drawArt(ctx, rect.width, rect.height, model, rings);
  };
  new ResizeObserver(render).observe(canvas);
  initTilt(card);

  const scene = {
    el: section,
    setData(portrait, tracking) {
      const player = portrait.players.find(({ gid }) => gid === FOLLOW.gid);
      const track = tracksFrom(tracking).get(FOLLOW.gid);
      if (!player || !track) return;
      const { nx, ny, cell_m: cell } = portrait.meta.grid;
      model = {
        bounds: playBounds(tracking, 1.2),
        contours: heatContours(Uint8Array.from(atob(player.heat_b64), (character) => character.charCodeAt(0)), nx, ny, cell),
        trail: chaikin(track.points.filter(({ kf }) => kf >= FOLLOW.from && kf <= FOLLOW.to), 2),
      };
      rings = CARD_STAGES[Math.max(active, 0)].rings;
      render();
    },
    update(p) {
      const next = stageAt(p, CARD_STAGES.length);
      if (next === active) return;
      active = next;
      const stage = CARD_STAGES[active];
      card.dataset.stage = String(active);
      matchOut.forEach((output) => {
        output.textContent = two(stage.match);
      });
      labelOut.textContent = stage.label;
      copyOut.textContent = stage.copy;
      title.textContent = stage.title;
      title.classList.toggle('is-pending', stage.pending);
      lineOut.textContent = stage.line;
      buttons.forEach((button, index) => button.setAttribute('aria-pressed', String(index === active)));
      Object.entries(stats).forEach(([key, element]) => {
        tween(key, Number(element.textContent) || 0, stage.stats[key], 500, (value) => {
          element.textContent = two(value);
        });
      });
      tween('rings', rings, stage.rings, 700, (value) => {
        rings = value;
        render();
      });
    },
  };

  buttons.forEach((button, index) => button.addEventListener('click', () => goToStage(scene, index, CARD_STAGES.length)));
  saveButton.addEventListener('click', async () => {
    if (!model) return;
    saveButton.disabled = true;
    status.textContent = 'Preparing your card…';
    try {
      const stageIndex = Math.max(active, 0);
      const disclosure = section.querySelector('[data-card-disclosure]').textContent.trim();
      const blob = await cardImage(model, stageIndex, disclosure);
      if (!blob) throw new Error('Card image unavailable');
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      link.download = `skillytics-aditya-7-match-${two(CARD_STAGES[stageIndex].match)}.png`;
      document.body.append(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(url), 10000);
      status.textContent = 'Your card is ready. Check your downloads.';
    } catch {
      status.textContent = 'The card couldn’t be prepared. Please try again.';
    } finally {
      saveButton.disabled = false;
    }
  });

  return scene;
}
