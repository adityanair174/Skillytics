// The match story: one pitch that changes as you scroll.
// 01 Play: a real pilot match, players as dots. 02 Open Skillytics: the match is ready.
// 03 Choose a player: the match holds and you pick a dot (or follow an example).
// 04 Your movement: everyone else steps back and the selected player's path draws.
// 05 One thing to try and 06 Watch it happen: an illustrated run, pass and return
// ball drawn on the same pitch, carrying on from where the real path ended.

import { applyBeats } from './modules/scenes.js';
import { clock, fitPitch, pathUntil, playBounds, positionAt, tracksFrom } from './modules/replay.js';
import { lerp, ramp } from './modules/timeline.js';
import { AUTO_PICK_AT, STEPS, SUGGESTED, findFrame, freezeFrame, lessonGeometry, nearestPlayer, partOf, pathPieces } from './find-model.js';

const LIME = [203, 250, 115];
const PAPER = [238, 238, 229];
const RIVAL = [124, 138, 118];
const KEEPER = [176, 186, 170];
const TAIL_STEPS = 5;

const rgba = ([r, g, b], a) => `rgba(${r},${g},${b},${a.toFixed(3)})`;


export function mountFind(section) {
  const canvas = section.querySelector('[data-find-canvas]');
  const ctx = canvas.getContext('2d');
  const beats = section.querySelectorAll('[data-beat]');
  const clockOut = section.querySelector('[data-find-clock]');
  const proof = section.querySelector('[data-find-proof]');
  const status = section.querySelector('[data-find-status]');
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
  function drawPath(fit, kfNow, alpha = 1) {
    const drawn = piecesOf(chosen)
      .filter((piece) => piece[0].kf <= kfNow)
      .map((piece) => pathUntil(piece, kfNow).map(({ x, y }) => [x, y]))
      .filter((piece) => piece.length > 1);
    ctx.save();
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    for (const [style, width] of [[rgba(LIME, 0.16 * alpha), 8], [rgba(LIME, 0.92 * alpha), 2.2]]) {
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

  function drawLesson(fit, f, radius, lesson) {
    const shown = f.overlay;
    const at = ([x, y]) => fit.at(x, y);
    ctx.save();
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    // the space you could run into
    if (f.space > 0) {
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
    // a teammate and three defenders
    for (const rival of lesson.rivals) dot(...at(rival), radius, RIVAL, 0.9 * shown);
    dot(...at(lesson.mate), radius, PAPER, 0.95 * shown);
    // the run to try, drawn as a dashed arrow
    const ghostAlpha = 0.85 * f.ghostFade;
    if (f.ghost > 0 && ghostAlpha > 0) {
      const part = partOf(lesson.ghost, f.ghost);
      ctx.setLineDash([7, 7]);
      ctx.strokeStyle = rgba(LIME, ghostAlpha);
      ctx.lineWidth = 2;
      polyline(part, fit);
      ctx.stroke();
      ctx.setLineDash([]);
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
      for (const [style, width] of [[rgba(LIME, 0.18), 9], [rgba(LIME, 0.95), 2.8]]) {
        ctx.strokeStyle = style;
        ctx.lineWidth = width;
        polyline(run, fit);
        ctx.stroke();
      }
    }
    const you = run.length ? run.at(-1) : lesson.you;
    const ball = f.back > 0 ? partOf(lesson.back, f.back).at(-1) : f.pass > 0 ? partOf(lesson.pass, f.pass).at(-1) : lesson.you;
    const [yx, yy] = at(you);
    dot(yx, yy, radius * 1.4, LIME, shown, 1);
    if (f.there > 0) ring(yx, yy, radius * 3.2, LIME, 0.8 * f.there);
    const [bx, by] = at(ball);
    ctx.fillStyle = rgba([255, 255, 255], shown);
    ctx.strokeStyle = rgba([11, 19, 13], shown);
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.arc(bx + radius * 0.7, by - radius * 0.7, radius * 0.6, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    if (f.there > 0) label('Ball back.', at(lesson.there), `600 ${Math.round(Math.max(20, Math.min(46, fit.scale * 1.1)))}px "Space Grotesk", sans-serif`, rgba(LIME, f.there));
    ctx.restore();
  }

  function render() {
    if (!model || !size.width) return;
    const f = findFrame(progress, model.window);
    section.style.setProperty('--pitch-reveal', f.pitchReveal.toFixed(3));
    section.style.setProperty('--pitch-opacity', f.pitchReveal.toFixed(3));
    section.style.setProperty('--pitch-shift', `${((1 - f.pitchReveal) * 18).toFixed(2)}vw`);
    if (!pickedByYou && progress < STEPS[2]) {
      chosen = null;
      status.textContent = '';
    }
    else if (chosen === null && progress >= AUTO_PICK_AT) chosen = SUGGESTED;
    applyBeats(beats, progress);
    if (illustrated !== f.illustrated) {
      illustrated = f.illustrated;
      proof.textContent = illustrated ? 'Illustrated example: pass, move, receive.' : 'Real tracking from a pilot match';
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
      if (f.overlay > 0) drawLesson(fit, f, radius, lessonFor(chosen));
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
