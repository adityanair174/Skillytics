// Moment 2, "Find yourself in the game": one pitch that changes as you scroll.
// 01 Play: a real pilot match, players as dots. 02 Open Skillytics: the match is ready.
// 03 Find yourself: the match holds and you tap yourself (or follow an example).
// 04 See your game: everyone else steps back and your path draws itself. 05 One thing
// to try and 06 See it show up: an illustration over the dimmed pitch.

import { applyBeats } from '../../../src/modules/scenes.js';
import { clock, fitPitch, pathUntil, playBounds, positionAt, tracksFrom } from '../../../src/modules/replay.js';
import { lerp, ramp } from '../../../src/modules/timeline.js';
import { AUTO_PICK_AT, STEPS, SUGGESTED, findFrame, freezeFrame, nearestPlayer, pathPieces } from './find-model.js';

const LIME = [203, 250, 115];
const PAPER = [238, 238, 229];
const RIVAL = [124, 138, 118];
const KEEPER = [176, 186, 170];
const TAIL_STEPS = 5;

const rgba = ([r, g, b], a) => `rgba(${r},${g},${b},${a.toFixed(3)})`;

// overlay paths carry pathLength="1": a dash of 1 offset by 1 - u draws u of the line
const draw = (path, u) => {
  path.style.strokeDasharray = '1';
  path.style.strokeDashoffset = String(1 - u);
  path.style.visibility = u > 0 ? 'visible' : 'hidden';
};
const pointOn = (path, u) => path.getPointAtLength(path.getTotalLength() * u);
const moveTo = (circle, { x, y }) => {
  circle.setAttribute('cx', x.toFixed(2));
  circle.setAttribute('cy', y.toFixed(2));
};

export function mountFind(section) {
  const canvas = section.querySelector('[data-find-canvas]');
  const ctx = canvas.getContext('2d');
  const beats = section.querySelectorAll('[data-beat]');
  const clockOut = section.querySelector('[data-find-clock]');
  const proof = section.querySelector('[data-find-proof]');
  const status = section.querySelector('[data-find-status]');
  const svg = section.querySelector('[data-find-overlay] svg');
  const part = (name) => svg.querySelector(`[data-${name}]`);
  const overlay = {
    space: part('space'),
    ghost: part('ghost'),
    ghostMask: part('ghost-mask'),
    tryTag: part('try-tag'),
    pass: part('pass'),
    run: part('run'),
    back: part('return'),
    ball: part('ball'),
    you: part('you'),
    there: part('there'),
  };
  const coarse = window.matchMedia('(pointer: coarse)').matches;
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
  let illustrated = null;
  const pieces = new Map();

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

  // On desktop the copy sits beside the canvas, so the pitch can use the full height.
  // On phones the words remain below the pitch and keep their existing breathing room.
  function stage() {
    const phone = size.width < 680;
    const side = phone ? 16 : Math.max(48, size.width * 0.07);
    const top = phone ? 104 : 88;
    const bottom = phone ? 236 : 72;
    return { x: side, y: top, w: size.width - side * 2, h: Math.max(80, size.height - top - bottom) };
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
  function drawPath(fit, kfNow) {
    const drawn = piecesOf(chosen)
      .filter((piece) => piece[0].kf <= kfNow)
      .map((piece) => pathUntil(piece, kfNow).map(({ x, y }) => [x, y]))
      .filter((piece) => piece.length > 1);
    ctx.save();
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    for (const [style, width] of [[rgba(LIME, 0.16), 8], [rgba(LIME, 0.92), 2.2]]) {
      ctx.strokeStyle = style;
      ctx.lineWidth = width;
      for (const piece of drawn) {
        line(piece, fit);
        ctx.stroke();
      }
    }
    ctx.restore();
  }

  function drawOverlay(f) {
    section.style.setProperty('--overlay', f.overlay.toFixed(3));
    if (f.overlay <= 0) return;
    overlay.space.style.opacity = String(f.space);
    draw(overlay.ghostMask, f.ghost);
    overlay.ghost.style.opacity = String(f.ghostFade);
    overlay.tryTag.style.opacity = String(f.tryTag);
    draw(overlay.pass, f.pass);
    draw(overlay.run, f.run);
    draw(overlay.back, f.back);
    moveTo(overlay.you, pointOn(overlay.run, f.run));
    moveTo(overlay.ball, f.back > 0 ? pointOn(overlay.back, f.back) : pointOn(overlay.pass, f.pass));
    overlay.there.style.opacity = String(f.there);
  }

  function render() {
    if (!model || !size.width) return;
    const f = findFrame(progress, model.window);
    section.style.setProperty('--pitch-reveal', f.pitchReveal.toFixed(3));
    section.style.setProperty('--pitch-opacity', (f.pitchReveal * (1 - f.overlay * 0.72)).toFixed(3));
    section.style.setProperty('--pitch-shift', `${((1 - f.pitchReveal) * 18).toFixed(2)}vw`);
    if (!pickedByYou && progress < STEPS[2]) {
      chosen = null;
      status.textContent = '';
    }
    else if (chosen === null && progress >= AUTO_PICK_AT) chosen = SUGGESTED;
    applyBeats(beats, progress);
    drawOverlay(f);
    if (illustrated !== f.illustrated) {
      illustrated = f.illustrated;
      proof.textContent = illustrated ? 'Illustrative example. In the pilot, it comes from your own match.' : 'Real tracking from a pilot match';
    }

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, size.width, size.height);
    const fit = fitPitch(model.bounds, stage());
    const radius = Math.max(3.2, Math.min(5.5, fit.scale * 0.3));
    drawPitch(fit, f.lines);

    const chosenTrack = chosen === null ? null : model.byGid.get(chosen);
    const first = chosenTrack ? chosenTrack.points[0].kf : 0;
    const last = chosenTrack ? chosenTrack.points.at(-1).kf : 0;
    const kfPath = lerp(first, last, f.path);
    if (clockOut) clockOut.textContent = clock((f.path > 0 ? kfPath : f.kf) / model.kfHz);

    dots = [];
    for (const track of model.tracks) {
      if (track.gid === chosen) continue;
      const now = positionAt(track, f.kf);
      if (!now) continue;
      const alpha = f.crowd * f.others;
      if (alpha <= 0.01) continue;
      const colour = track.team === 2 ? KEEPER : track.team === model.homeTeam ? PAPER : RIVAL;
      const [x, y] = fit.at(now.x, now.y);
      let previous = [x, y];
      for (let step = 1; step <= TAIL_STEPS; step += 1) {
        const back = positionAt(track, f.kf - step * 0.5);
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
      if (f.hint > 0) ring(x, y, radius + 7, track.gid === hovered ? LIME : PAPER, (track.gid === hovered ? 0.9 : 0.4) * f.hint * alpha);
      dot(x, y, radius, colour, 0.9 * alpha);
      if (track.gid === hovered && chosen === null) drawTag(x, y, radius, 'THIS PLAYER?', f.hint * alpha);
      if (alpha > 0.3) dots.push({ gid: track.gid, x, y });
    }

    if (chosenTrack) {
      if (f.path > 0) drawPath(fit, kfPath);
      const at = f.path > 0 ? kfPath : f.kf;
      const head = positionAt(chosenTrack, at, 30) ?? chosenTrack.points.at(-1);
      const [x, y] = fit.at(head.x, head.y);
      dots.push({ gid: chosen, x, y });
      if (f.hint > 0) ring(x, y, radius + 7, LIME, 0.9 * f.hint);
      dot(x, y, radius * 1.4, LIME, f.crowd, 1);
      // A visitor's choice is theirs. An automatic or requested continuation stays
      // explicitly labelled as an example, because Skillytics does not identify them.
      const tag = pickedByYou ? 1 - ramp(progress, 0.71, 0.74) : f.tag;
      if (tag > 0) {
        const label = pickedByYou ? 'THAT’S ME' : 'EXAMPLE PLAYER';
        drawTag(x, y, radius, label, tag);
      }
    }
  }

  const scene = {
    el: section,
    setData(tracking) {
      const tracks = tracksFrom(tracking);
      const suggested = tracks.get(SUGGESTED);
      if (!suggested) return;
      const freeze = freezeFrame(tracking.players, 45, 140);
      model = {
        tracks: [...tracks.values()],
        byGid: tracks,
        homeTeam: suggested.team,
        bounds: playBounds(tracking, 1.2),
        kfHz: tracking.meta.kf_hz,
        window: { start: 1, freeze },
      };
      resize();
    },
    update(p) {
      progress = p;
      render();
    },
  };

  function resize() {
    const rect = canvas.getBoundingClientRect();
    size = { width: rect.width, height: rect.height };
    if (!size.width || !size.height) return;
    canvas.width = Math.round(size.width * dpr);
    canvas.height = Math.round(size.height * dpr);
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
