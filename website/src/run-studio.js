// "Pick a player": the visitor's first card, from a real run.
//
// A full-screen pitch with the real pilot match playing on it. The visitor taps any
// player; the match replays with that player's real run lighting the turf (heat that
// settles into contour rings, the open ground around them shown as they go). Then the run
// becomes a card with the visitor's name on it, which they can save or share.
//
// The card says what it is: a real run from a pilot match, not the visitor's own.

import { positionAt, tracksFrom } from './modules/replay.js';
import { nearestPlayer, pathPieces } from './find-model.js';
import { mountGlow } from './find-glow.js';
import { CARD_H, CARD_W, cardFontsReady, drawCard } from './run-card.js';
import { MIN_RUN_M, runDistance, runFit, runHeat, runStats } from './run-model.js';
import { mountSurface } from './shader-surface.js';
import { FOIL } from './surfaces.js';

const LIME = '203, 250, 115';
const PAPER = '238, 238, 229';
// the match loops between these keyframes while the visitor chooses
const START_KF = 20;
// how long a picked player's run takes to play back, in seconds
const PLAYBACK_S = 4.6;
// a player needs this many tracked keyframes to be worth a card
const MIN_TRACK = 45;

const TEMPLATE = `
  <button class="run__close" type="button" data-run-close aria-label="Close">×</button>
  <div class="run__draw" data-run-draw>
    <header class="run__head">
      <p class="run__eyebrow">Your first card</p>
      <h2 class="run__title" id="run-title">Pick a player.</h2>
      <p class="run__sub" data-run-sub>This is a real match. Tap anyone and watch their run.</p>
    </header>
    <div class="run__stage" data-run-stage>
      <canvas class="run__pitch" data-run-pitch aria-label="A football pitch with the players of a real match moving on it. Choose a player to see their run."></canvas>
      <canvas class="run__glow" data-run-glow aria-hidden="true"></canvas>
    </div>
    <div class="run__meter" aria-hidden="true"><span>Their run</span><div class="run__bar"><i data-run-bar></i></div><span data-run-metres>0 m</span></div>
    <div class="run__actions">
      <button class="run__ghost" type="button" data-run-again>Pick someone else</button>
      <button class="run__go" type="button" data-run-make disabled>Make my card</button>
    </div>
  </div>
  <div class="run__reveal" data-run-reveal hidden>
    <div class="run__card" data-run-card>
      <canvas class="run__card-canvas" data-run-card-canvas role="img" aria-label="Your first card: the run of the player you picked, as a heat map, with your name."></canvas>
      <canvas class="run__foil" data-run-foil aria-hidden="true"></canvas>
    </div>
    <div class="run__panel">
      <p class="run__eyebrow">Your first card</p>
      <label class="run__name">Name on the card<input type="text" data-run-name maxlength="14" autocomplete="given-name" placeholder="Your name" enterkeyhint="done" /></label>
      <div class="run__buttons">
        <button class="run__go" type="button" data-run-save>Save my card</button>
        <button class="run__ghost" type="button" data-run-redo>Pick again</button>
      </div>
      <button class="run__join" type="button" data-run-join>Get the real one: join the early pilot</button>
      <p class="run__truth">This is a real player’s run from a pilot match, with your name on it. Your own card is built from your tracked matches.</p>
      <p class="run__status" data-run-status role="status"></p>
    </div>
  </div>`;

export function mountRunStudio() {
  if (!HTMLDialogElement.prototype.showModal) return null;
  const dialog = document.createElement('dialog');
  dialog.className = 'run';
  dialog.setAttribute('aria-labelledby', 'run-title');
  dialog.innerHTML = TEMPLATE;
  document.body.append(dialog);
  const $ = (name) => dialog.querySelector(`[data-run-${name}]`);
  const stage = $('stage');
  const pitch = $('pitch');
  const ctx = pitch.getContext('2d');
  const glow = mountGlow($('glow'));
  const bar = $('bar');
  const metresOut = $('metres');
  const makeButton = $('make');
  const sub = $('sub');
  const cardCanvas = $('card-canvas');
  const cardBox = $('card');
  const nameInput = $('name');
  const status = $('status');

  let field = { length_m: 37.25, width_m: 27.75 };
  let tracks = [];
  let kfHz = 3;
  let lastKf = 0;
  let fit = null;
  let size = { w: 0, h: 0 };
  let chosen = null; // the picked track
  let samples = [];
  let heatPoints = [];
  let shown = 0; // how many samples of the run have played
  let played = 0; // seconds of playback
  let matchKf = START_KF;
  let hovered = null;
  let dots = [];
  let raf = null;
  let last = 0;
  let run = null;
  let number = 7;
  let foil = null;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const coarse = window.matchMedia('(pointer: coarse)').matches;

  const othersAt = (kf, except) => tracks
    .filter((track) => track !== except)
    .map((track) => positionAt(track, kf))
    .filter(Boolean)
    .map(({ x, y }) => [x, y]);
  const clearAt = ([x, y], people) => people.reduce((best, [ox, oy]) => Math.min(best, Math.hypot(ox - x, oy - y)), 99);

  // A picked player's whole run in the clip, smoothed, as samples the card can add up:
  // how long each lasted and how far the nearest other player was at that moment.
  function samplesOf(track) {
    const out = [];
    pathPieces(track).forEach((piece, stroke) => {
      piece.forEach((point, i) => {
        const dt = i ? (point.kf - piece[i - 1].kf) / kfHz : 0;
        out.push({ kf: out.length + 1, at: point.kf, x: point.x, y: point.y, dt, clear: clearAt([point.x, point.y], othersAt(point.kf, track)), stroke });
      });
    });
    return out;
  }

  function resize() {
    const rect = stage.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    size = { w: rect.width, h: rect.height };
    pitch.width = Math.round(rect.width * dpr);
    pitch.height = Math.round(rect.height * dpr);
    fit = runFit(field, { x: 0, y: 0, w: rect.width, h: rect.height });
    draw();
  }

  function reset() {
    chosen = null;
    samples = [];
    shown = 0;
    played = 0;
    run = null;
    hovered = null;
    makeButton.disabled = true;
    sub.textContent = 'This is a real match. Tap anyone and watch their run.';
    bar.style.transform = 'scaleX(0)';
    metresOut.textContent = '0 m';
    dialog.classList.remove('is-picked');
    draw();
  }

  function pick(track) {
    chosen = track;
    samples = samplesOf(track);
    // the smoothed path has about eight points per tracked keyframe: the turf is heated
    // once per keyframe, as in the match story, or it burns out to white
    heatPoints = samples.filter((_, i) => i % 8 === 0);
    shown = 0;
    played = 0;
    run = null;
    dialog.classList.add('is-picked');
    sub.textContent = 'Their real run, from the match.';
    makeButton.disabled = runDistance(samples) < MIN_RUN_M;
  }

  function draw() {
    if (!fit) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, size.w, size.h);
    const p = (x, y) => fit.at(x, y);
    const L = field.length_m;
    const W = field.width_m;

    // turf and chalk
    const [ax, ay] = p(0, 0);
    const [bx, by] = p(L, W);
    const x0 = Math.min(ax, bx);
    const y0 = Math.min(ay, by);
    const w = Math.abs(bx - ax);
    const h = Math.abs(by - ay);
    ctx.fillStyle = '#0a110b';
    ctx.fillRect(x0, y0, w, h);
    for (let i = 0; i < 10; i += 2) {
      const [sx, sy] = p((L / 10) * i, 0);
      const [ex, ey] = p((L / 10) * (i + 1), W);
      ctx.fillStyle = 'rgba(203, 250, 115, 0.028)';
      ctx.fillRect(Math.min(sx, ex), Math.min(sy, ey), Math.abs(ex - sx), Math.abs(ey - sy));
    }
    ctx.strokeStyle = `rgba(${PAPER}, 0.28)`;
    ctx.lineWidth = 1.2;
    ctx.strokeRect(x0, y0, w, h);
    ctx.beginPath();
    ctx.moveTo(...p(L / 2, 0));
    ctx.lineTo(...p(L / 2, W));
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(...p(L / 2, W / 2), 3 * fit.scale, 0, Math.PI * 2);
    ctx.stroke();
    ctx.save();
    ctx.beginPath();
    ctx.rect(x0, y0, w, h);
    ctx.clip();
    for (const end of [0, L]) {
      ctx.beginPath();
      ctx.arc(...p(end, W / 2), 6 * fit.scale, 0, Math.PI * 2);
      ctx.stroke();
    }
    ctx.restore();

    // everyone in the match; while choosing, each one invites a tap
    const radius = Math.max(3.6, Math.min(6, fit.scale * 0.32));
    const now = performance.now();
    dots = [];
    for (const track of tracks) {
      if (track === chosen) continue;
      const at = positionAt(track, matchKf);
      if (!at) continue;
      const [sx, sy] = p(at.x, at.y);
      const pickable = !chosen && track.points.length >= MIN_TRACK;
      const dim = chosen ? 0.4 : pickable ? 1 : 0.45;
      if (pickable) {
        dots.push({ gid: track.gid, x: sx, y: sy });
        const phase = ((now / 1500) + ((track.gid * 0.37) % 1)) % 1;
        ctx.strokeStyle = `rgba(${LIME}, ${(1 - phase) * 0.55})`;
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.arc(sx, sy, radius + 5 + phase * 15, 0, Math.PI * 2);
        ctx.stroke();
        if (track.gid === hovered) {
          ctx.strokeStyle = `rgb(${LIME})`;
          ctx.beginPath();
          ctx.arc(sx, sy, radius + 8, 0, Math.PI * 2);
          ctx.stroke();
        }
      }
      ctx.fillStyle = `rgba(${PAPER}, ${0.16 * dim})`;
      ctx.beginPath();
      ctx.arc(sx, sy, radius * 2.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = `rgba(${PAPER}, ${0.85 * dim})`;
      ctx.beginPath();
      ctx.arc(sx, sy, radius, 0, Math.PI * 2);
      ctx.fill();
    }

    // the picked player's run so far
    const head = chosen && samples.length ? samples[Math.max(0, Math.min(samples.length - 1, shown - 1))] : null;
    if (head) {
      ctx.strokeStyle = glow ? `rgba(${PAPER}, 0.9)` : `rgba(${LIME}, 0.95)`;
      ctx.lineWidth = glow ? 1.6 : 3;
      ctx.lineJoin = 'round';
      ctx.lineCap = 'round';
      ctx.beginPath();
      for (let i = 0; i < shown; i += 1) {
        const [sx, sy] = p(samples[i].x, samples[i].y);
        if (i === 0 || samples[i - 1].stroke !== samples[i].stroke) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      }
      ctx.stroke();
      const [hx, hy] = p(head.x, head.y);
      ctx.fillStyle = `rgb(${LIME})`;
      ctx.beginPath();
      ctx.arc(hx, hy, radius * 1.4, 0, Math.PI * 2);
      ctx.fill();
    }

    if (glow) {
      const a = p(0, 0);
      const b = p(1, 0);
      const c = p(0, 1);
      glow.frame({
        active: true,
        a,
        bx: [b[0] - a[0], b[1] - a[1]],
        cy: [c[0] - a[0], c[1] - a[1]],
        bounds: { x0: 0, y0: 0, x1: L, y1: W },
        heat: head ? { id: `pick-${chosen.gid}`, points: heatPoints, upTo: shown, amount: 1 } : null,
        head: head ? [head.x, head.y, 1] : [0, 0, 0],
        others: othersAt(matchKf, chosen),
        spaces: chosen ? 0.6 : 0.22,
      });
    }
  }

  function tick(now) {
    raf = requestAnimationFrame(tick);
    const dt = Math.min(0.05, Math.max(0, (now - last) / 1000));
    last = now;
    if (!chosen) {
      // the match plays on, looping, while the visitor chooses: slowly, so a moving
      // player is still easy to tap
      matchKf += dt * kfHz * 0.35;
      if (matchKf > lastKf - 4) matchKf = START_KF;
    } else if (shown < samples.length) {
      played += dt;
      const u = Math.min(1, played / PLAYBACK_S);
      shown = Math.max(1, Math.round(samples.length * (u * u * (3 - 2 * u))));
      matchKf = samples[shown - 1].at;
      bar.style.transform = `scaleX(${(shown / samples.length).toFixed(3)})`;
      metresOut.textContent = `${Math.round(runDistance(samples.slice(0, shown)))} m`;
      if (shown >= samples.length) {
        sub.textContent = 'That run is now a card.';
        setTimeout(() => { if (chosen && !run && dialog.open) reveal(); }, 700);
      }
    }
    draw();
  }

  const local = (event) => {
    const rect = pitch.getBoundingClientRect();
    return [event.clientX - rect.left, event.clientY - rect.top];
  };
  const trackUnder = (event) => {
    const gid = nearestPlayer(dots, ...local(event), coarse ? 38 : 28);
    return gid === null ? null : tracks.find((track) => track.gid === gid);
  };
  pitch.addEventListener('pointermove', (event) => {
    if (chosen || event.pointerType === 'touch') return;
    hovered = trackUnder(event)?.gid ?? null;
    pitch.style.cursor = hovered === null ? 'default' : 'pointer';
  });
  pitch.addEventListener('pointerdown', (event) => {
    if (chosen || !fit) return;
    const track = trackUnder(event);
    if (track) pick(track);
  });

  async function reveal() {
    if (!chosen || runDistance(samples) < MIN_RUN_M) return;
    run = { field, samples, heat: runHeat(samples, field), stats: runStats(samples, field) };
    number = 2 + Math.floor(Math.random() * 20);
    await cardFontsReady();
    drawCard(cardCanvas, run, { name: nameInput.value, number });
    $('draw').hidden = true;
    $('reveal').hidden = false;
    dialog.classList.add('is-revealed');
    status.textContent = '';
    if (!foil) foil = mountCardFoil();
  }

  // The same band of light as the site's card. It follows the pointer, the tilt of the
  // phone where the browser reports it, or sways on its own.
  function mountCardFoil() {
    const tilt = [0, 0];
    let device = null;
    window.addEventListener('deviceorientation', (event) => {
      if (event.gamma === null || event.beta === null) return;
      device = [Math.max(-1, Math.min(1, event.gamma / 28)), Math.max(-1, Math.min(1, (event.beta - 45) / 28))];
    }, { passive: true });
    return mountSurface($('foil'), FOIL, {
      max: 2,
      liteMax: 1.5,
      liteFps: 60,
      pointerTarget: cardBox,
      uniforms: (state) => {
        const on = state.pointerOn;
        const idle = device || [Math.sin(state.time * 0.7) * 0.75, Math.cos(state.time * 0.5) * 0.3];
        const wantX = idle[0] * (1 - on) + (state.pointer[0] * 2 - 1) * on;
        const wantY = idle[1] * (1 - on) + (state.pointer[1] * 2 - 1) * on;
        tilt[0] += (wantX - tilt[0]) * 0.1;
        tilt[1] += (wantY - tilt[1]) * 0.1;
        if (!state.reduced) {
          cardBox.style.setProperty('--tilt-x', `${(tilt[0] * 9).toFixed(2)}deg`);
          cardBox.style.setProperty('--tilt-y', `${(-tilt[1] * 7).toFixed(2)}deg`);
        }
        return { uTilt: tilt, uFoil: 1, uTint: [0.8, 0.98, 0.45] };
      },
    });
  }

  nameInput.addEventListener('input', () => {
    if (run) drawCard(cardCanvas, run, { name: nameInput.value, number });
  });
  nameInput.addEventListener('keydown', (event) => {
    if (event.key === 'Enter') nameInput.blur();
  });

  async function save() {
    if (!run) return;
    const blob = await new Promise((resolve) => cardCanvas.toBlob(resolve, 'image/png'));
    if (!blob) {
      status.textContent = 'Your browser could not make the image. A screenshot works too.';
      return;
    }
    const file = new File([blob], 'skillytics-first-card.png', { type: 'image/png' });
    // phones get the share sheet (save to photos, send to the group chat); desktops a download
    if (window.matchMedia('(pointer: coarse)').matches && navigator.canShare?.({ files: [file] })) {
      try {
        await navigator.share({ files: [file], title: 'My first Skillytics card', text: 'My first card on skillytics.pro' });
        status.textContent = 'Shared.';
        return;
      } catch (error) {
        if (error?.name === 'AbortError') return;
      }
    }
    const link = document.createElement('a');
    link.href = URL.createObjectURL(blob);
    link.download = file.name;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 4000);
    status.textContent = 'Saved to your downloads.';
  }

  function backToDrawing() {
    $('reveal').hidden = true;
    $('draw').hidden = false;
    dialog.classList.remove('is-revealed');
    reset();
    resize();
  }

  $('again').addEventListener('click', reset);
  makeButton.addEventListener('click', reveal);
  $('save').addEventListener('click', save);
  $('redo').addEventListener('click', backToDrawing);
  $('close').addEventListener('click', () => dialog.close());
  $('join').addEventListener('click', () => {
    dialog.close();
    document.querySelector('[data-open-access]')?.click();
  });
  dialog.addEventListener('close', () => {
    if (raf) cancelAnimationFrame(raf);
    raf = null;
    document.documentElement.classList.remove('run-open');
  });
  new ResizeObserver(resize).observe(stage);

  function open() {
    if (dialog.open) return;
    backToDrawing();
    dialog.showModal();
    document.documentElement.classList.add('run-open');
    resize();
    last = performance.now();
    raf = requestAnimationFrame(tick);
  }

  return {
    open,
    setData(tracking) {
      if (!tracking?.meta?.field) return;
      field = tracking.meta.field;
      kfHz = tracking.meta.kf_hz || 3;
      lastKf = tracking.players.length - 1;
      tracks = [...tracksFrom(tracking).values()];
      resize();
    },
    // a card for a finished run, for tests and previews: { width, height }
    cardSize: { width: CARD_W, height: CARD_H },
  };
}

// The ways in: a button under the hero's call to action and one beside the site's card.
export function addRunEntries(studio) {
  if (!studio) return;
  const make = (className, label) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = className;
    button.innerHTML = `<i aria-hidden="true"></i><span>${label}</span>`;
    button.addEventListener('click', () => studio.open());
    return button;
  };
  document.querySelector('.hero-cta')?.append(make('run-entry', 'Pick a player. Get your card.'));
  document.querySelector('.card-v8__copy')?.append(make('run-entry run-entry--paper', 'Make your first card now'));
}
