// Moment 4, "The next game": three small night pitches. Each plays its moment when
// it comes into view, one after another: you pass and stay; the run to try next
// time; then the pass, the run, the ball back and "There." Without motion, each
// simply shows its last frame, which is how the markup is drawn.

const clamp01 = (u) => Math.min(1, Math.max(0, u));
const easeOut = (u) => 1 - (1 - clamp01(u)) ** 3;

const pointOn = (path, u) => path.getPointAtLength(path.getTotalLength() * u);
const moveTo = (circle, point) => {
  circle.setAttribute('cx', point.x.toFixed(2));
  circle.setAttribute('cy', point.y.toFixed(2));
};
// Paths carry pathLength="1", so a dash of 1 offset by 1 - u draws u of the line.
// Hidden at 0: a round line cap would still paint a dot where the line ends.
const draw = (path, u) => {
  path.style.strokeDasharray = '1';
  path.style.strokeDashoffset = String(1 - u);
  path.style.visibility = u > 0 ? 'visible' : 'hidden';
};
const fade = (element, u) => {
  element.style.opacity = String(u);
};

// A moment is a reset (its first frame) and beats: from `at` ms, for `duration` ms.
const beat = (at, duration, step) => ({ at, duration, step });

function momentFor(kind, svg) {
  const $ = (selector) => svg.querySelector(selector);
  if (kind === 'see') {
    const pass = $('[data-pass]');
    const ball = $('[data-ball]');
    const stay = $('[data-stay]');
    const space = $('[data-space]');
    return {
      reset() {
        draw(pass, 0);
        moveTo(ball, pointOn(pass, 0));
        fade(stay, 0);
        fade(space, 0);
      },
      beats: [
        beat(0, 700, (u) => {
          draw(pass, u);
          moveTo(ball, pointOn(pass, u));
        }),
        beat(900, 400, (u) => fade(stay, u)),
        beat(1350, 500, (u) => fade(space, u)),
      ],
    };
  }
  if (kind === 'try') {
    const space = $('[data-space]');
    const ghost = $('[data-ghost-mask]');
    const tag = $('[data-tag]');
    return {
      reset() {
        fade(space, 0);
        draw(ghost, 0);
        fade(tag, 0);
      },
      beats: [beat(0, 400, (u) => fade(space, u)), beat(300, 1000, (u) => draw(ghost, u)), beat(1300, 400, (u) => fade(tag, u))],
    };
  }
  const pass = $('[data-pass]');
  const run = $('[data-run]');
  const back = $('[data-return]');
  const ball = $('[data-ball]');
  const you = $('[data-you]');
  const there = $('[data-there]');
  return {
    reset() {
      draw(pass, 0);
      draw(run, 0);
      draw(back, 0);
      moveTo(ball, pointOn(pass, 0));
      moveTo(you, pointOn(run, 0));
      fade(there, 0);
    },
    beats: [
      beat(0, 600, (u) => {
        draw(pass, u);
        moveTo(ball, pointOn(pass, u));
      }),
      beat(350, 1250, (u) => {
        draw(run, u);
        moveTo(you, pointOn(run, u));
      }),
      beat(1450, 600, (u) => {
        draw(back, u);
        moveTo(ball, pointOn(back, u));
      }),
      beat(2100, 350, (u) => fade(there, u)),
    ],
  };
}

// Play a moment's beats. Only beats that have started are drawn, so a later beat
// (the ball coming back) takes over from an earlier one (the pass).
function play(moment, token) {
  return new Promise((resolve) => {
    const end = Math.max(...moment.beats.map(({ at, duration }) => at + duration));
    const start = performance.now();
    const frame = (now) => {
      if (token.cancelled) return resolve();
      const elapsed = Math.max(0, now - start);
      for (const { at, duration, step } of moment.beats) {
        if (elapsed >= at) step(easeOut((elapsed - at) / duration));
      }
      if (elapsed < end) requestAnimationFrame(frame);
      else resolve();
    };
    requestAnimationFrame(frame);
  });
}

export function initNextStep(section, { motion }) {
  const moments = [...section.querySelectorAll('[data-mini]')].map((item) => ({
    item,
    moment: momentFor(item.dataset.mini, item.querySelector('svg')),
  }));
  if (!motion || !('IntersectionObserver' in window)) return;

  moments.forEach(({ moment }) => moment.reset());
  let queue = [];
  let token = { cancelled: false };
  let playing = false;
  const begun = new Set();
  const next = async () => {
    if (playing || !queue.length) return;
    playing = true;
    const current = token;
    const entry = queue.shift();
    begun.add(entry);
    await play(entry.moment, current);
    if (current !== token) return; // "Play it again" took over
    playing = false;
    next();
  };

  // one after another: on a wide screen all three arrive together and play in turn
  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        observer.unobserve(entry.target);
        queue.push(moments.find(({ item }) => item === entry.target));
        next();
      });
    },
    { threshold: 0.6 },
  );
  moments.forEach(({ item }) => observer.observe(item));

  const replay = section.querySelector('[data-replay-steps]');
  replay.hidden = false;
  replay.addEventListener('click', () => {
    token.cancelled = true;
    token = { cancelled: false };
    playing = false;
    // replay what's mostly on screen (on a phone, the one you're looking at)
    const onScreen = moments.filter(({ item }) => {
      const rect = item.getBoundingClientRect();
      const shown = Math.min(rect.bottom, window.innerHeight) - Math.max(rect.top, 0);
      return shown >= rect.height * 0.5;
    });
    const replaying = onScreen.length ? onScreen : [...moments];
    // anything stopped or still waiting that isn't replayed jumps to its last frame
    new Set([...begun, ...queue]).forEach((entry) => {
      if (!replaying.includes(entry)) entry.moment.beats.forEach(({ step }) => step(1));
    });
    queue = replaying;
    queue.forEach(({ item, moment }) => {
      observer.unobserve(item);
      moment.reset();
    });
    next();
  });
}
