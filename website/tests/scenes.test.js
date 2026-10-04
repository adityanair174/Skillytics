import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

import { goToStage } from '../src/modules/scenes.js';

const read = (path) => readFileSync(new URL(path, import.meta.url), 'utf8');

test('a stage button scrolls a scroll-driven scene there, and sets still or view-mode scenes directly', () => {
  let live = true;
  const scrolls = [];
  const updates = [];
  globalThis.document = { documentElement: { classList: { contains: () => live } } };
  globalThis.window = { scrollY: 1000, innerHeight: 800, scrollTo: (options) => scrolls.push(options) };
  const scene = { el: { offsetHeight: 4000, getBoundingClientRect: () => ({ top: 200 }) }, update: (p) => updates.push(p) };

  // setting the stage directly would undo itself on the next scroll
  goToStage(scene, 3, 4);
  assert.deepEqual(scrolls, [{ top: 1200 + 3200 * 0.875, behavior: 'smooth' }]);
  assert.deepEqual(updates, []);

  live = false;
  goToStage(scene, 0, 4);
  assert.deepEqual(updates, [0.125]);

  live = true;
  scene.mode = 'view';
  goToStage(scene, 1, 4);
  assert.deepEqual(updates, [0.125, 0.375]);
  assert.equal(scrolls.length, 1);
  delete globalThis.document;
  delete globalThis.window;
});

test('on phones, the story stays vertical and its labels remain readable', () => {
  const css = read('../src/styles/v8.css');
  const phone = css.slice(css.indexOf('@media (max-width: 680px) {'));
  assert.match(phone, /\.find__steps small\s*{\s*font-size:\s*14px/);
  assert.match(phone, /\.find__proof\s*{[^}]*text-align:\s*left/s);
  assert.match(css, /\.find__pick\s*{[^}]*pointer-events:\s*auto/s);
  const sizes = [...css.matchAll(/font(?:-size)?:\s*(?:\d{3}\s+)?([\d.]+)px/g)].map((match) => Number(match[1]));
  sizes.forEach((px) => assert.ok(px >= 8, `found ${px}px`));
});

test('the step buttons stay buttons for screen readers', () => {
  assert.doesNotMatch(read('../index.html'), /role="listitem"/);
});
