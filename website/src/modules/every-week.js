// Moment 2, "Every week": the lines of an ordinary game appear, then fade away
// with a faint frame of a real match behind them, and leave one sentence.

import { playBounds } from './replay.js';
import { applyBeats } from './scenes.js';
import { ramp } from './timeline.js';

const NS = 'http://www.w3.org/2000/svg';

function svgElement(name, attributes) {
  const element = document.createElementNS(NS, name);
  Object.entries(attributes).forEach(([key, value]) => element.setAttribute(key, String(value)));
  return element;
}

// The frame with the most players on it: the fullest picture of the game.
function busiestFrame(data) {
  return data.players.reduce((best, frame) => (frame.length > best.length ? frame : best), []);
}

export function mountEveryWeek(section) {
  const beats = section.querySelectorAll('[data-beat]');
  const svg = section.querySelector('[data-ghost-pitch]');
  let dots = [];
  let lines = null;

  const scene = {
    el: section,
    p: 0,
    setData(data) {
      const b = playBounds(data, 1.2);
      const length = b.x1 - b.x0;
      const width = b.y1 - b.y0;
      svg.setAttribute('viewBox', `${b.x0} ${b.y0} ${length} ${width}`);
      lines = svgElement('g', { class: 'ghost-pitch__lines' });
      const midX = b.x0 + length / 2;
      lines.append(
        svgElement('rect', { x: b.x0 + 0.5, y: b.y0 + 0.5, width: length - 1, height: width - 1, rx: 0.4 }),
        svgElement('line', { x1: midX, y1: b.y0 + 0.5, x2: midX, y2: b.y1 - 0.5 }),
        svgElement('circle', { cx: midX, cy: b.y0 + width / 2, r: 3 }),
      );
      svg.append(lines);
      dots = busiestFrame(data).map(([, team, x, y], index) => {
        const dot = svgElement('circle', { cx: x, cy: y, r: 0.34, class: `ghost-pitch__dot ghost-pitch__dot--${team}` });
        // players drift away one by one, not all at once
        dot.dataset.delay = String((((index * 7) % 12) / 12) * 0.07);
        svg.append(dot);
        return dot;
      });
      scene.update(scene.p);
    },
    update(p) {
      scene.p = p;
      applyBeats(beats, p);
      dots.forEach((dot) => {
        const delay = Number(dot.dataset.delay);
        dot.style.opacity = String(1 - ramp(p, 0.58 + delay, 0.67 + delay));
      });
      if (lines) lines.style.opacity = String(1 - ramp(p, 0.6, 0.72));
    },
  };
  return scene;
}
