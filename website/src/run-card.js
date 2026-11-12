// The card a visitor leaves with: drawn on one 2D canvas at share size (1080 x 1350), so
// what they see is exactly the image they save. It follows the site's player card: frame,
// art window with the contour map of the run they picked, name, a line about the run, three
// numbers. It says plainly whose run it is: a real one from a pilot match.

import { CONTOUR_LEVELS, contourSegments, upsample } from './modules/contours.js';
import { cardName } from './run-model.js';

export const CARD_W = 1080;
export const CARD_H = 1350;

const LIME = '#cbfa73';
const PAPER = '#eeeee5';
const DISPLAY = '"Space Grotesk", "Helvetica Neue", Arial, sans-serif';
const BODY = '"Manrope", "Helvetica Neue", Arial, sans-serif';
const MONO = '"DM Mono", monospace';

function rounded(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

function spaced(ctx, text, x, y, spacing, align = 'left') {
  // letter-spacing by hand: canvas letterSpacing is not everywhere yet
  const widths = [...text].map((ch) => ctx.measureText(ch).width + spacing);
  const total = widths.reduce((a, b) => a + b, 0) - spacing;
  let at = align === 'right' ? x - total : align === 'center' ? x - total / 2 : x;
  ctx.textAlign = 'left';
  [...text].forEach((ch, i) => {
    ctx.fillText(ch, at, y);
    at += widths[i];
  });
}

// The heat as a picture the size of its grid: lime where the run was, white at its core.
function heatImage(heat) {
  const canvas = document.createElement('canvas');
  canvas.width = heat.nx;
  canvas.height = heat.ny;
  const ctx = canvas.getContext('2d');
  const image = ctx.createImageData(heat.nx, heat.ny);
  for (let i = 0; i < heat.values.length; i += 1) {
    const v = heat.values[i];
    const core = Math.max(0, (v - 0.72) / 0.28);
    image.data[i * 4] = 203 + 52 * core;
    image.data[i * 4 + 1] = 250 + 5 * core;
    image.data[i * 4 + 2] = 115 + 120 * core;
    image.data[i * 4 + 3] = Math.round(255 * Math.min(1, v * v * 0.9 + v * 0.12));
  }
  ctx.putImageData(image, 0, 0);
  return canvas;
}

function drawArt(ctx, box, { field, heat, samples, number }) {
  ctx.save();
  rounded(ctx, box.x, box.y, box.w, box.h, 30);
  ctx.clip();
  const back = ctx.createLinearGradient(0, box.y, 0, box.y + box.h);
  back.addColorStop(0, '#0a120b');
  back.addColorStop(1, '#040604');
  ctx.fillStyle = back;
  ctx.fillRect(box.x, box.y, box.w, box.h);

  // the pitch, attack to the right
  const pad = 40;
  const scale = Math.min((box.w - pad * 2) / field.length_m, (box.h - pad * 2) / field.width_m);
  const ox = box.x + (box.w - field.length_m * scale) / 2;
  const oy = box.y + (box.h - field.width_m * scale) / 2 + 10;
  const at = (x, y) => [ox + x * scale, oy + y * scale];
  const [x0, y0] = at(0, 0);
  const pw = field.length_m * scale;
  const ph = field.width_m * scale;

  // mown stripes, then the big number behind everything
  for (let i = 0; i < 10; i += 2) {
    ctx.fillStyle = 'rgba(203, 250, 115, 0.025)';
    ctx.fillRect(x0 + (pw / 10) * i, y0, pw / 10, ph);
  }
  ctx.font = `600 300px ${DISPLAY}`;
  ctx.lineWidth = 3;
  ctx.strokeStyle = 'rgba(203, 250, 115, 0.34)';
  ctx.textAlign = 'left';
  ctx.strokeText(String(number), box.x + 34, box.y + 262);

  ctx.strokeStyle = 'rgba(238, 238, 229, 0.26)';
  ctx.lineWidth = 2;
  ctx.strokeRect(x0, y0, pw, ph);
  ctx.beginPath();
  ctx.moveTo(x0 + pw / 2, y0);
  ctx.lineTo(x0 + pw / 2, y0 + ph);
  ctx.moveTo(x0 + pw / 2 + 3 * scale, y0 + ph / 2);
  ctx.arc(x0 + pw / 2, y0 + ph / 2, 3 * scale, 0, Math.PI * 2);
  ctx.stroke();
  for (const end of [0, 1]) {
    ctx.beginPath();
    ctx.arc(x0 + end * pw, y0 + ph / 2, 6 * scale, end ? Math.PI / 2 : -Math.PI / 2, end ? (Math.PI * 3) / 2 : Math.PI / 2);
    ctx.stroke();
  }

  // where the run was: a glow, then contour rings
  ctx.save();
  ctx.beginPath();
  ctx.rect(x0, y0, pw, ph);
  ctx.clip();
  ctx.globalCompositeOperation = 'lighter';
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.globalAlpha = 0.8;
  ctx.drawImage(heatImage(heat), x0, y0, pw, ph);
  ctx.globalAlpha = 1;
  const fine = upsample(heat.values, heat.nx, heat.ny);
  const toPx = ([gx, gy]) => at((gx / 2 + 0.5) * heat.cell, (gy / 2 + 0.5) * heat.cell);
  CONTOUR_LEVELS.forEach((level, index) => {
    ctx.strokeStyle = `rgba(203, 250, 115, ${0.3 + index * 0.08})`;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    for (const [p, q] of contourSegments(fine.values, fine.nx, fine.ny, level)) {
      const [ax, ay] = toPx(p);
      const [bx, by] = toPx(q);
      ctx.moveTo(ax, ay);
      ctx.lineTo(bx, by);
    }
    ctx.stroke();
  });
  ctx.restore();

  // the run itself, start to finish
  ctx.strokeStyle = 'rgba(238, 238, 229, 0.9)';
  ctx.lineWidth = 2.4;
  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';
  ctx.beginPath();
  samples.forEach((sample, i) => {
    const [px, py] = at(sample.x, sample.y);
    if (i === 0 || samples[i - 1].stroke !== sample.stroke) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  });
  ctx.stroke();
  if (samples.length) {
    const [sx, sy] = at(samples[0].x, samples[0].y);
    const last = samples[samples.length - 1];
    const [ex, ey] = at(last.x, last.y);
    ctx.strokeStyle = PAPER;
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    ctx.arc(sx, sy, 9, 0, Math.PI * 2);
    ctx.stroke();
    ctx.fillStyle = 'rgba(203, 250, 115, 0.25)';
    ctx.beginPath();
    ctx.arc(ex, ey, 26, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = LIME;
    ctx.beginPath();
    ctx.arc(ex, ey, 11, 0, Math.PI * 2);
    ctx.fill();
  }

  ctx.font = `500 21px ${MONO}`;
  ctx.fillStyle = 'rgba(238, 238, 229, 0.7)';
  spaced(ctx, 'A REAL RUN · PILOT MATCH', box.x + 34, box.y + box.h - 30, 3.2);
  ctx.restore();
}

// Draw the whole card. `run` = { field, heat, samples, stats }.
export function drawCard(canvas, run, { name = '', number = 7 } = {}) {
  canvas.width = CARD_W;
  canvas.height = CARD_H;
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, CARD_W, CARD_H);

  // frame and face
  const frame = ctx.createLinearGradient(0, 0, CARD_W, CARD_H);
  frame.addColorStop(0, '#ecffc7');
  frame.addColorStop(0.3, LIME);
  frame.addColorStop(0.72, '#566b34');
  frame.addColorStop(1, LIME);
  rounded(ctx, 0, 0, CARD_W, CARD_H, 58);
  ctx.fillStyle = frame;
  ctx.fill();
  rounded(ctx, 7, 7, CARD_W - 14, CARD_H - 14, 52);
  const face = ctx.createLinearGradient(0, 0, CARD_W * 0.5, CARD_H);
  face.addColorStop(0, '#263a1e');
  face.addColorStop(0.7, '#0a1009');
  ctx.fillStyle = face;
  ctx.fill();
  ctx.save();
  rounded(ctx, 7, 7, CARD_W - 14, CARD_H - 14, 52);
  ctx.clip();
  const glow = ctx.createRadialGradient(CARD_W * 0.8, 120, 0, CARD_W * 0.8, 120, 620);
  glow.addColorStop(0, 'rgba(154, 195, 97, 0.5)');
  glow.addColorStop(1, 'rgba(154, 195, 97, 0)');
  ctx.fillStyle = glow;
  ctx.fillRect(0, 0, CARD_W, CARD_H);
  ctx.restore();

  ctx.textBaseline = 'alphabetic';
  ctx.fillStyle = PAPER;
  ctx.font = `600 46px ${DISPLAY}`;
  ctx.textAlign = 'left';
  ctx.fillText('skillytics®', 62, 104);
  ctx.font = `500 22px ${MONO}`;
  ctx.fillStyle = 'rgba(203, 250, 115, 0.9)';
  spaced(ctx, 'FIRST CARD · 2026', CARD_W - 62, 98, 3.4, 'right');

  drawArt(ctx, { x: 54, y: 140, w: CARD_W - 108, h: 640 }, { ...run, number });

  ctx.font = `500 25px ${MONO}`;
  ctx.fillStyle = LIME;
  spaced(ctx, `${cardName(name)} · NO. ${number}`, 62, 842, 4);
  ctx.fillStyle = 'rgba(238, 238, 229, 0.6)';
  spaced(ctx, 'SKILLYTICS.PRO', CARD_W - 62, 842, 3.4, 'right');

  ctx.fillStyle = PAPER;
  ctx.font = `600 74px ${DISPLAY}`;
  ctx.textAlign = 'left';
  ctx.fillText(run.stats.style.title, 58, 940);
  ctx.font = `500 30px ${BODY}`;
  ctx.fillStyle = 'rgba(238, 238, 229, 0.72)';
  ctx.fillText(run.stats.style.line, 62, 992);

  ctx.strokeStyle = 'rgba(238, 238, 229, 0.18)';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(62, 1040);
  ctx.lineTo(CARD_W - 62, 1040);
  ctx.stroke();

  const stats = [
    [String(run.stats.metres), 'METRES RUN'],
    [`${run.stats.space}%`, 'IN OPEN SPACE'],
    [`${run.stats.zones}/9`, 'ZONES FOUND'],
  ];
  stats.forEach(([value, label], i) => {
    const x = 62 + i * 326;
    if (i) {
      ctx.beginPath();
      ctx.moveTo(x - 30, 1068);
      ctx.lineTo(x - 30, 1196);
      ctx.stroke();
    }
    ctx.fillStyle = '#dff5b2';
    ctx.font = `500 88px ${DISPLAY}`;
    ctx.textAlign = 'left';
    ctx.fillText(value, x, 1150);
    ctx.font = `500 21px ${MONO}`;
    ctx.fillStyle = 'rgba(238, 238, 229, 0.66)';
    spaced(ctx, label, x, 1194, 3);
  });

  // foot: one pip lit of four, and where the real ones come from
  for (let i = 0; i < 4; i += 1) {
    ctx.fillStyle = i === 0 ? LIME : 'rgba(238, 238, 229, 0.22)';
    ctx.fillRect(62 + i * 50, 1272, 38, 6);
  }
  ctx.font = `500 21px ${MONO}`;
  ctx.fillStyle = 'rgba(238, 238, 229, 0.66)';
  spaced(ctx, 'YOUR OWN STARTS AT YOUR NEXT MATCH', 282, 1282, 2.6);
  return canvas;
}

// The fonts the card is set in, loaded before it is drawn so the saved image matches.
export function cardFontsReady() {
  if (!document.fonts?.load) return Promise.resolve();
  return Promise.allSettled([
    document.fonts.load(`600 74px ${DISPLAY}`),
    document.fonts.load(`500 88px ${DISPLAY}`),
    document.fonts.load(`500 30px ${BODY}`),
    document.fonts.load(`500 22px ${MONO}`),
  ]);
}
