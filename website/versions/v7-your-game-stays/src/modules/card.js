import { FOLLOW, chaikin, tracksFrom } from './replay.js';
import { goToStage } from './scenes.js';
import { stageAt } from './timeline.js';

// The card earns its name: until Match 12 it says so.
const PENDING = { title: 'Still finding out.', pending: true };
const NAMED = { title: 'The box-to-box runner.', pending: false };
export const CARD_STAGES = [
  { match: 1, label: '01 / A starting point', copy: 'One game gives the movement somewhere to live.', trailProgress: 0.28, ...PENDING, line: 'One match in. Your card starts here.' },
  { match: 5, label: '05 / A pattern appears', copy: 'The same spaces begin to feel like part of your game.', trailProgress: 0.5, ...PENDING, line: 'A pattern is starting to show.' },
  { match: 12, label: '12 / Your game gets a name', copy: 'Enough matches to say how you play. Not a name you pick. One you earn.', trailProgress: 0.74, ...NAMED, line: 'From end to end, always finding the next piece of the game.' },
  { match: 20, label: '20 / A story you can keep', copy: 'The card becomes a record of showing up.', trailProgress: 1, ...NAMED, line: 'From end to end, always finding the next piece of the game.' },
];

function decodeHeat(player, nx, ny) {
  const bytes = Uint8Array.from(atob(player.heat_b64), (character) => character.charCodeAt(0));
  const canvas = document.createElement('canvas');
  canvas.width = nx;
  canvas.height = ny;
  const ctx = canvas.getContext('2d');
  const image = ctx.createImageData(nx, ny);
  for (let index = 0; index < nx * ny; index += 1) {
    const strength = Math.pow(bytes[index] / 255, 0.82);
    const offset = index * 4;
    image.data[offset] = 203;
    image.data[offset + 1] = 250;
    image.data[offset + 2] = 115;
    image.data[offset + 3] = Math.round(220 * strength);
  }
  ctx.putImageData(image, 0, 0);
  return canvas;
}

function drawPitchArt(canvas, model, stage, scale = 1) {
  if (!model) return;
  const ctx = canvas.getContext('2d');
  const width = canvas.width / scale;
  const height = canvas.height / scale;
  const { length, pitchWidth } = model;
  const pad = Math.max(18, width * 0.04);
  const fit = Math.min((width - pad * 2) / length, (height - pad * 2) / pitchWidth);
  const ox = (width - length * fit) / 2;
  const oy = (height - pitchWidth * fit) / 2;
  const x = (metres) => ox + metres * fit;
  const y = (metres) => oy + metres * fit;
  const progress = CARD_STAGES[stage].trailProgress;

  ctx.setTransform(scale, 0, 0, scale, 0, 0);
  ctx.clearRect(0, 0, width, height);
  const wash = ctx.createLinearGradient(0, 0, width, height);
  wash.addColorStop(0, '#0d1710');
  wash.addColorStop(1, '#1b2d1d');
  ctx.fillStyle = wash;
  ctx.fillRect(0, 0, width, height);

  ctx.save();
  ctx.beginPath();
  ctx.rect(x(0), y(0), length * fit, pitchWidth * fit);
  ctx.clip();
  ctx.filter = `blur(${Math.max(5, width / 64)}px)`;
  ctx.globalAlpha = 0.26 + stage * 0.19;
  ctx.drawImage(model.heat, x(0), y(0), length * fit, pitchWidth * fit);
  ctx.restore();

  ctx.strokeStyle = 'rgba(238,238,229,.24)';
  ctx.lineWidth = 1.1;
  ctx.strokeRect(x(0), y(0), length * fit, pitchWidth * fit);
  ctx.beginPath();
  ctx.moveTo(x(length / 2), y(0));
  ctx.lineTo(x(length / 2), y(pitchWidth));
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(x(length / 2), y(pitchWidth / 2), 3.4 * fit, 0, Math.PI * 2);
  ctx.stroke();

  const shown = model.trail.slice(0, Math.max(2, Math.round(model.trail.length * progress)));
  ctx.save();
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.strokeStyle = '#cbfa73';
  ctx.shadowColor = 'rgba(203,250,115,.75)';
  ctx.shadowBlur = 12;
  ctx.lineWidth = Math.max(2, width / 210);
  ctx.beginPath();
  shown.forEach((point, index) => {
    if (index === 0) ctx.moveTo(x(point.x), y(point.y));
    else ctx.lineTo(x(point.x), y(point.y));
  });
  ctx.stroke();
  ctx.restore();
}

export function mountCard(section) {
  const canvas = section.querySelector('[data-card-canvas]');
  const matchOut = section.querySelectorAll('[data-card-match-out]');
  const labelOut = section.querySelector('[data-card-label]');
  const copyOut = section.querySelector('[data-card-copy]');
  const status = section.querySelector('[data-save-status]');
  const buttons = [...section.querySelectorAll('[data-card-match]')];
  const progress = [...section.querySelectorAll('.v7-card__progress i')];
  const title = section.querySelector('.v7-card__body h3');
  const line = section.querySelector('.v7-card__body > p');
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  let model = null;
  let active = -1;

  const render = () => {
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    canvas.width = Math.round(rect.width * dpr);
    canvas.height = Math.round(rect.height * dpr);
    drawPitchArt(canvas, model, Math.max(active, 0), dpr);
  };
  new ResizeObserver(render).observe(canvas);

  const scene = {
    el: section,
    setData(portrait, tracking) {
      const player = portrait.players.find(({ gid }) => gid === FOLLOW.gid);
      const track = tracksFrom(tracking).get(FOLLOW.gid);
      if (!player || !track) return;
      model = {
        heat: decodeHeat(player, portrait.meta.grid.nx, portrait.meta.grid.ny),
        length: portrait.meta.field.length_m,
        pitchWidth: portrait.meta.field.width_m,
        trail: chaikin(track.points.filter(({ kf }) => kf >= FOLLOW.from && kf <= FOLLOW.to), 2),
      };
      render();
    },
    update(p) {
      const next = stageAt(p, CARD_STAGES.length);
      if (next === active) return;
      active = next;
      const stage = CARD_STAGES[active];
      matchOut.forEach((output) => { output.textContent = String(stage.match).padStart(2, '0'); });
      labelOut.textContent = stage.label;
      copyOut.textContent = stage.copy;
      title.textContent = stage.title;
      title.classList.toggle('is-pending', stage.pending);
      line.textContent = stage.line;
      buttons.forEach((button, index) => button.setAttribute('aria-pressed', String(index === active)));
      progress.forEach((marker, index) => marker.classList.toggle('is-filled', index <= active));
      section.style.setProperty('--card-stage', String(active));
      render();
    },
  };

  buttons.forEach((button, index) => button.addEventListener('click', () => goToStage(scene, index, CARD_STAGES.length)));
  section.querySelector('[data-save-card]').addEventListener('click', async () => {
    if (!model) return;
    status.textContent = 'Preparing your card…';
    const output = document.createElement('canvas');
    output.width = 1200;
    output.height = 1500;
    const ctx = output.getContext('2d');
    ctx.fillStyle = '#18231b';
    ctx.fillRect(0, 0, output.width, output.height);
    const art = document.createElement('canvas');
    art.width = 1080;
    art.height = 790;
    drawPitchArt(art, model, Math.max(active, 0));
    ctx.drawImage(art, 60, 130);
    ctx.fillStyle = '#eeeee5';
    ctx.font = '700 48px Space Grotesk, sans-serif';
    ctx.fillText('skillytics®', 60, 82);
    ctx.font = '500 24px DM Mono, monospace';
    ctx.fillStyle = '#cbfa73';
    const name = section.querySelector('.card-name').textContent.trim();
    const archetype = section.querySelector('.v7-card__body h3').textContent.trim();
    const statusCopy = section.querySelector('.v7-card__footer span').textContent.trim();
    const disclosure = section.querySelector('.v7-card__caption > span').textContent.trim();
    const match = CARD_STAGES[Math.max(active, 0)].match;
    ctx.fillText(name.toUpperCase(), 60, 990);
    ctx.fillStyle = '#eeeee5';
    ctx.font = '600 76px Space Grotesk, sans-serif';
    ctx.fillText(archetype, 60, 1085);
    ctx.font = '500 30px DM Mono, monospace';
    ctx.fillStyle = '#b8c5b1';
    ctx.fillText(`MATCH ${String(match).padStart(2, '0')} · ${statusCopy}`, 60, 1180);
    ctx.font = '400 24px Manrope, sans-serif';
    ctx.fillText(disclosure, 60, 1325);
    const blob = await new Promise((resolve) => output.toBlob(resolve, 'image/png'));
    if (!blob) {
      status.textContent = 'The card could not be prepared. Please try again.';
      return;
    }
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `skillytics-aditya-7-match-${String(match).padStart(2, '0')}.png`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 10000);
    status.textContent = 'Your card is ready. Check your downloads.';
  });

  return scene;
}
