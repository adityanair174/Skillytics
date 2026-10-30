// Moment 5, "Your card": a player card that fills in from Match 01 to Match 20.
// Its picture is real: the zones where the pilot player spent their time, from the
// heat grid in player_portrait.json. As you scroll, the zones fill in ring by ring,
// like a map being surveyed, until the spot where they spent most time is marked.
// The card only earns its name at Match 12. Numbers and stages are illustrative.

import { CONTOUR_LEVELS, heatContours, heatField, heatPeak } from './contours.js';
import { drawRelief, fieldInside, plateTops, reliefExtent, reliefLevels } from '../card-relief.js';
import { FOLLOW, fitPitch, playBounds } from './replay.js';
import { goToStage } from './scenes.js';
import { clamp, lerp, stageAt } from './timeline.js';

const PENDING = { title: 'Still finding out.', pending: true, line: 'One match in. Your card starts here.' };
const NAMED = { title: 'The box-to-box runner.', pending: false, line: 'From end to end, always finding the next piece of the game.' };
export const CARD_STAGES = [
  { match: 1, label: '01 / A starting point', copy: 'One match shows where you play.', ...PENDING, rings: 1, stats: { matches: 1, moments: 2, milestones: 0 } },
  { match: 5, label: '05 / A pattern appears', copy: 'The same zones keep lighting up.', ...PENDING, line: 'A pattern is starting to show.', rings: 3, stats: { matches: 5, moments: 7, milestones: 1 } },
  { match: 12, label: '12 / Your game gets a name', copy: 'Enough matches to say how you play. Not a name you pick. One you earn.', ...NAMED, rings: 5, stats: { matches: 12, moments: 18, milestones: 2 } },
  { match: 20, label: '20 / A story you can keep', copy: 'The card becomes a record of showing up.', ...NAMED, rings: CONTOUR_LEVELS.length, stats: { matches: 20, moments: 31, milestones: 4 } },
];

// How many zones show at scroll progress p: one at the start, all of them near the end.
export const ringsAt = (p) => 1 + (CONTOUR_LEVELS.length - 1) * clamp(p / 0.9);

const LIME = '#cbfa73';
const ZONE_FILL = 0.075;
const two = (value) => String(Math.round(value)).padStart(2, '0');

const rgb = (hex) => {
  const value = hex.replace('#', '');
  const full = value.length === 3 ? [...value].map((part) => part + part).join('') : value;
  return [0, 2, 4].map((offset) => Number.parseInt(full.slice(offset, offset + 2), 16));
};

// Hold each edition at the centre of its scroll range and blend to the next one
// between those centres. Text changes halfway through the same colour transition.
export function cardPaletteAt(stages, p) {
  if (!stages.length || stages.some(({ colors }) => !colors)) return null;
  const position = clamp(p) * stages.length - 0.5;
  const base = Math.floor(position);
  const from = clamp(base, 0, stages.length - 1);
  const to = clamp(base + 1, 0, stages.length - 1);
  const amount = clamp(position - base);
  return Object.fromEntries(Object.keys(stages[0].colors).map((key) => {
    const start = rgb(stages[from].colors[key]);
    const end = rgb(stages[to].colors[key]);
    const mixed = start.map((value, index) => Math.round(lerp(value, end[index], amount)));
    return [key, `rgb(${mixed.join(' ')})`];
  }));
}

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

function canvasOf(width, height, scale) {
  const canvas = document.createElement('canvas');
  canvas.width = Math.max(1, Math.round(width * scale));
  canvas.height = Math.max(1, Math.round(height * scale));
  const ctx = canvas.getContext('2d');
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
  return [canvas, ctx];
}

// One mask per zone: lime wherever the player spent at least that share of their time.
function zoneMasks(field, levels) {
  return levels.map((level) => {
    const canvas = document.createElement('canvas');
    canvas.width = field.nx;
    canvas.height = field.ny;
    const ctx = canvas.getContext('2d');
    const image = ctx.createImageData(field.nx, field.ny);
    field.values.forEach((value, index) => {
      if (value < level) return;
      image.data.set([203, 250, 115, 255], index * 4);
    });
    ctx.putImageData(image, 0, 0);
    return canvas;
  });
}

// The card's picture, drawn once per size so scrolling only stacks finished images:
// the night pitch, one layer per zone (a faint fill and its edge), and the busiest spot.
export function artLayers(model, width, height, scale = 1) {
  const unit = width / 320;
  const pad = Math.max(12, width * 0.07);
  const fit = fitPitch(model.bounds, { x: pad, y: pad, w: width - pad * 2, h: height - pad * 2 });
  const { x0, x1, y0, y1 } = model.bounds;
  const midX = (x0 + x1) / 2;
  const midY = (y0 + y1) / 2;
  const clipToPitch = (ctx) => {
    const [ax, ay] = fit.at(x0, y0);
    const [bx, by] = fit.at(x1, y1);
    ctx.beginPath();
    ctx.rect(Math.min(ax, bx), Math.min(ay, by), Math.abs(bx - ax), Math.abs(by - ay));
    ctx.clip();
  };

  const [base, b] = canvasOf(width, height, scale);
  const glow = b.createRadialGradient(width * 0.5, height * 0.45, 0, width * 0.5, height * 0.5, Math.max(width, height) * 0.75);
  glow.addColorStop(0, '#142316');
  glow.addColorStop(1, '#070c08');
  b.fillStyle = glow;
  b.fillRect(0, 0, width, height);
  b.lineWidth = unit;
  b.strokeStyle = 'rgba(238, 238, 229, .16)';
  for (const points of [
    [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]],
    [[midX, y0], [midX, y1]],
    arc(midX, midY, 3, 0, Math.PI * 2, 64),
    arc(x0, midY, 4.5, -Math.PI / 2, Math.PI / 2),
    arc(x1, midY, 4.5, Math.PI / 2, Math.PI * 1.5),
  ]) {
    line(b, fit, points);
    b.stroke();
  }

  // metres to card pixels as a canvas transform (fitPitch is a scale and a shift, or a quarter turn)
  const [ox, oy] = fit.at(0, 0);
  const [ax, ay] = fit.at(1, 0);
  const [cx, cy] = fit.at(0, 1);
  const zones = model.contours.map((segments, level) => {
    const [layer, ctx] = canvasOf(width, height, scale);
    ctx.save();
    clipToPitch(ctx);
    ctx.save();
    ctx.transform(ax - ox, ay - oy, cx - ox, cy - oy, ox, oy);
    ctx.globalAlpha = ZONE_FILL;
    // upsampled pixel (gx, gy) is centred on ((gx/2 + .5) cell, (gy/2 + .5) cell) metres
    ctx.drawImage(model.masks[level], model.cell / 4, model.cell / 4, (model.field.nx * model.cell) / 2, (model.field.ny * model.cell) / 2);
    ctx.restore();
    ctx.strokeStyle = `rgba(203, 250, 115, ${(0.3 + 0.09 * level).toFixed(3)})`;
    ctx.lineWidth = (0.8 + 0.14 * level) * unit;
    ctx.beginPath();
    for (const [[sx, sy], [ex, ey]] of segments) {
      const [px, py] = fit.at(sx, sy);
      const [qx, qy] = fit.at(ex, ey);
      ctx.moveTo(px, py);
      ctx.lineTo(qx, qy);
    }
    ctx.stroke();
    ctx.restore();
    return layer;
  });

  // where they spent most time, marked once the map is complete
  const [peak, k] = canvasOf(width, height, scale);
  const [px, py] = fit.at(model.peak[0], model.peak[1]);
  k.fillStyle = LIME;
  k.beginPath();
  k.arc(px, py, 2.8 * unit, 0, Math.PI * 2);
  k.fill();
  k.strokeStyle = 'rgba(203, 250, 115, .85)';
  k.lineWidth = unit;
  k.beginPath();
  k.arc(px, py, 8 * unit, 0, Math.PI * 2);
  k.stroke();
  k.font = `500 ${Math.max(8, 8.5 * unit).toFixed(1)}px "DM Mono", monospace`;
  const label = 'MOST TIME HERE';
  const room = k.measureText(label).width + 14 * unit;
  const right = px + room < width - pad;
  k.textAlign = right ? 'left' : 'right';
  k.fillStyle = 'rgba(238, 238, 229, .92)';
  k.fillText(label, right ? px + 13 * unit : px - 13 * unit, py + 3 * unit);
  return { base, zones, peak };
}

// Stack the layers: every zone up to `rings` (the newest fading in), then the busiest
// spot as the last one arrives.
export function drawArt(ctx, width, height, layers, rings) {
  ctx.clearRect(0, 0, width, height);
  ctx.drawImage(layers.base, 0, 0, width, height);
  layers.zones.forEach((zone, level) => {
    const alpha = clamp(rings - level);
    if (!alpha) return;
    ctx.globalAlpha = alpha;
    ctx.drawImage(zone, 0, 0, width, height);
  });
  const marked = clamp(rings - (layers.zones.length - 1));
  if (marked) {
    ctx.globalAlpha = marked;
    ctx.drawImage(layers.peak, 0, 0, width, height);
  }
  ctx.globalAlpha = 1;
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
  drawArt(picture.getContext('2d'), art.w, art.h, artLayers(model, art.w, art.h), stage.rings);
  ctx.save();
  roundRect(ctx, art.x, art.y, art.w, art.h, 18);
  ctx.clip();
  ctx.drawImage(picture, art.x, art.y);
  ctx.restore();
  ctx.save();
  ctx.font = '600 260px "Space Grotesk", sans-serif';
  ctx.lineWidth = 2.5;
  ctx.strokeStyle = 'rgba(203, 250, 115, .72)';
  ctx.strokeText('7', art.x + 26, art.y + 220);
  ctx.restore();
  ctx.font = '500 15px "DM Mono", monospace';
  ctx.fillStyle = 'rgba(238, 238, 229, .78)';
  ctx.fillText('REAL ZONES · PILOT MATCH', art.x + 24, art.y + art.h - 24);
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

// relief: draw the zones as a contour model that grows a plate at a time (card-relief.js)
// instead of the flat map.
export function mountCard(section, stages = CARD_STAGES, { relief = false } = {}) {
  const card = section.querySelector('[data-card]');
  const canvas = section.querySelector('[data-card-canvas]');
  const matchOut = section.querySelectorAll('[data-card-match-out]');
  const tierOut = section.querySelectorAll('[data-card-tier]');
  const labelOut = section.querySelector('[data-card-label]');
  const copyOut = section.querySelector('[data-card-copy]');
  const title = card.querySelector('[data-card-title]');
  const lineOut = card.querySelector('[data-card-line]');
  const stats = Object.fromEntries([...card.querySelectorAll('[data-stat]')].map((element) => [element.dataset.stat, element]));
  const status = section.querySelector('[data-save-status]');
  const saveButton = section.querySelector('[data-save-card]');
  const buttons = [...section.querySelectorAll('[data-card-match]')];
  const tierSteps = [...section.querySelectorAll('[data-card-tier-step]')];
  const motion = !window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const tween = tweens(motion);
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const ctx = canvas.getContext('2d');
  let model = null;
  let active = -1;
  let rings = 1;
  let size = { width: 0, height: 0 };
  let layers = null;
  let model3d = null;
  let progress = 0;
  let pointer = 0;

  const draw = () => {
    if (model3d) drawRelief(ctx, size.width, size.height, model3d, rings, { p: progress, pointer });
    else if (layers) drawArt(ctx, size.width, size.height, layers, rings);
  };
  // layers are drawn once per size; scrolling only stacks them
  const rebuild = () => {
    if (!model || !size.width || !size.height) return;
    canvas.width = Math.round(size.width * dpr);
    canvas.height = Math.round(size.height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    if (!model3d) layers = artLayers(model, size.width, size.height, dpr);
    draw();
  };
  new ResizeObserver(([entry]) => {
    size = { width: entry.contentRect.width, height: entry.contentRect.height };
    rebuild();
  }).observe(canvas);
  initTilt(card);

  const scene = {
    el: section,
    setData(portrait, tracking) {
      const player = portrait.players.find(({ gid }) => gid === FOLLOW.gid);
      if (!player) return;
      const { nx, ny, cell_m: cell } = portrait.meta.grid;
      const bytes = Uint8Array.from(atob(player.heat_b64), (character) => character.charCodeAt(0));
      const field = heatField(bytes, nx, ny);
      model = {
        bounds: playBounds(tracking, 1.2),
        cell,
        field,
        contours: heatContours(bytes, nx, ny, cell, CONTOUR_LEVELS, field),
        masks: zoneMasks(field, CONTOUR_LEVELS),
        peak: heatPeak(bytes, nx, cell),
      };
      if (relief) {
        const inside = fieldInside(field, cell, model.bounds);
        model3d = {
          bounds: model.bounds,
          peak: model.peak,
          cell,
          field: inside,
          levels: reliefLevels(inside, cell),
          tops: plateTops(inside),
          extent: reliefExtent(model.bounds, model.peak),
        };
      }
      rebuild();
    },
    update(p) {
      section.style.setProperty('--card-progress', clamp(p).toFixed(4));
      const palette = cardPaletteAt(stages, p);
      if (palette) Object.entries(palette).forEach(([property, value]) => {
        section.style.setProperty(property, value);
        card.style.setProperty(property, value);
      });
      // the zones fill in with the scroll itself (the model also turns with it)
      const next = ringsAt(p);
      progress = clamp(p);
      if (next !== rings || model3d) {
        rings = next;
        draw();
      }
      const stageNow = stageAt(p, stages.length);
      if (stageNow === active) return;
      active = stageNow;
      const stage = stages[active];
      card.dataset.stage = String(active);
      matchOut.forEach((output) => {
        output.textContent = stage.matchLabel ?? two(stage.match);
      });
      tierOut.forEach((output) => {
        output.textContent = stage.tier ?? '';
      });
      labelOut.textContent = stage.label;
      copyOut.textContent = stage.copy;
      title.textContent = stage.title;
      title.classList.toggle('is-pending', stage.pending);
      lineOut.textContent = stage.line;
      buttons.forEach((button, index) => button.setAttribute('aria-pressed', String(index === active)));
      tierSteps.forEach((step, index) => {
        step.classList.toggle('is-active', index === active);
        if (index === active) step.setAttribute('aria-current', 'step');
        else step.removeAttribute('aria-current');
      });
      if (motion && active > 0) {
        labelOut.parentElement?.animate?.([
          { opacity: 0.35, transform: 'translateY(7px)' },
          { opacity: 1, transform: 'translateY(0)' },
        ], { duration: 420, easing: 'cubic-bezier(.2,.75,.25,1)' });
      }
      Object.entries(stats).forEach(([key, element]) => {
        tween(key, Number.parseInt(element.textContent, 10) || 0, stage.stats[key], 500, (value) => {
          const atTarget = Math.round(value) === stage.stats[key];
          element.textContent = key === 'matches' && atTarget && stage.matchLabel ? stage.matchLabel : two(value);
        });
      });
    },
  };

  // Desktop: the model inside turns a little with the pointer, as the card leans.
  if (relief && window.matchMedia('(pointer: fine)').matches && motion) {
    let frame = null;
    const turn = (value) => {
      pointer = value;
      if (frame === null) frame = requestAnimationFrame(() => {
        frame = null;
        draw();
      });
    };
    card.addEventListener('pointermove', (event) => {
      const rect = card.getBoundingClientRect();
      turn(clamp((event.clientX - rect.left) / rect.width) - 0.5);
    });
    card.addEventListener('pointerleave', () => turn(0));
  }

  buttons.forEach((button, index) => button.addEventListener('click', () => goToStage(scene, index, stages.length)));
  saveButton?.addEventListener('click', async () => {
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
