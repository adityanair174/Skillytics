import assert from 'node:assert/strict';
import test from 'node:test';
import { initKicks } from '../src/modules/microinteractions.js';

test('kicks support keyboard activation and modal feedback, clean up, and stop when reduced motion is enabled', async () => {
  const previous = { window: globalThis.window, document: globalThis.document, Element: globalThis.Element };
  const nodes = [];
  const animations = [];
  let clicked;
  let motionChanged;
  let preventCalls = 0;
  const reduced = { matches: false, addEventListener: (_key, fn) => { motionChanged = fn; } };
  const modal = { append: (...elements) => nodes.push(...elements) };
  const body = { append() { throw new Error('Modal feedback must appear in the top layer.'); } };
  const control = {
    getBoundingClientRect: () => ({ left: 100, top: 200, width: 100, height: 40 }),
    closest: (selector) => selector === 'dialog[open]' ? modal : null,
  };
  globalThis.Element = { prototype: { animate() {} } };
  globalThis.window = { matchMedia: () => reduced, innerWidth: 390, innerHeight: 844 };
  globalThis.document = {
    body,
    querySelector: () => modal,
    addEventListener: (_key, fn) => { clicked = fn; },
    createElement: () => {
      let finish;
      const node = { style: {}, setAttribute() {}, remove() { node.removed = true; }, animate(frames, options) {
        const animation = { frames, options, finished: new Promise((resolve) => { finish = resolve; }), cancel() { animation.cancelled = true; }, finish: () => finish() };
        animations.push(animation);
        return animation;
      } };
      return node;
    },
  };
  const event = { target: { closest: () => control }, detail: 0, preventDefault() { preventCalls++; } };
  try {
    initKicks();
    clicked(event);
    assert.equal(nodes[0].style.left, '138.5px', 'keyboard kick starts at the control centre');
    assert.equal(nodes[0].style.top, '208.5px');
    assert.equal(preventCalls, 0, 'activation never delays the actual action');
    animations[0].finish();
    await Promise.resolve();
    assert.ok(nodes.every((node) => node.removed));
    for (let i = 0; i < 5; i++) clicked(event);
    assert.equal(nodes.filter((node) => !node.removed && node.className === 'football-kick').length, 2);
    reduced.matches = true;
    motionChanged();
    assert.ok(nodes.every((node) => node.removed));
    const count = nodes.length;
    clicked(event);
    assert.equal(nodes.length, count, 'reduced motion creates no decorative animation');
  } finally { Object.assign(globalThis, previous); }
});
