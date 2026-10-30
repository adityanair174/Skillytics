import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

import { goToStage } from '../src/modules/scenes.js';

const read = (path) => readFileSync(new URL(path, import.meta.url), 'utf8');

test('a stage button scrolls a scroll-driven scene there, and sets a still one directly', () => {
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
  delete globalThis.document;
  delete globalThis.window;
});

test('on phones, honesty labels stay readable and buttons stay tappable', () => {
  const all = read('../src/styles/main.css');
  const css = all.slice(all.indexOf('Home page (V7)'));
  const phone = css.slice(css.indexOf('@media (max-width: 680px) {'));
  const rule = (selector) => {
    const start = phone.indexOf(`  ${selector} {`);
    assert.ok(start >= 0, `no phone rule for ${selector}`);
    return phone.slice(start, phone.indexOf('}', start));
  };
  for (const selector of ['.truth-label', '.pc-caption', '.match-ending p']) {
    const size = Number(rule(selector).match(/font-size:\s*(\d+)px/)[1]);
    assert.ok(size >= 12, `${selector} is ${size}px on phones`);
  }
  for (const selector of ['.card-stage-buttons button', '.pc-caption .text-link']) {
    const height = Number(rule(selector).match(/min-height:\s*(\d+)px/)[1]);
    assert.ok(height >= 44, `${selector} is ${height}px tall on phones`);
  }
  const sizes = [...css.matchAll(/font(?:-size)?:\s*(?:\d{3}\s+)?([\d.]+)px/g)].map((match) => Number(match[1]));
  sizes.forEach((px) => assert.ok(px >= 8, `found ${px}px`));
});

test('the step buttons stay buttons for screen readers', () => {
  assert.doesNotMatch(read('../index.html'), /role="listitem"/);
});
