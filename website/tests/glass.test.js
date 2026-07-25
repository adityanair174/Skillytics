import assert from 'node:assert/strict';
import test from 'node:test';

import { initGlass } from '../src/modules/glass.js';

test('pointerleave cancels a pending tilt frame', () => {
  const listeners = new Map();
  const style = {
    transform: '',
    setProperty() {},
  };
  const tilt = {
    style,
    addEventListener(name, callback) {
      listeners.set(name, callback);
    },
    getBoundingClientRect() {
      return { left: 0, top: 0, width: 100, height: 100 };
    },
  };

  let pendingFrame = null;
  let cancelledFrame = null;
  globalThis.window = {
    CSS: null,
    matchMedia(query) {
      return { matches: query === '(pointer: fine)' };
    },
  };
  Object.defineProperty(globalThis, 'navigator', {
    configurable: true,
    value: { userAgent: 'test' },
  });
  globalThis.document = {
    documentElement: { classList: { add() {} } },
    querySelectorAll(selector) {
      return selector === '[data-tilt]' ? [tilt] : [];
    },
  };
  globalThis.requestAnimationFrame = (callback) => {
    pendingFrame = callback;
    return 7;
  };
  globalThis.cancelAnimationFrame = (frame) => {
    cancelledFrame = frame;
    pendingFrame = null;
  };

  initGlass();
  listeners.get('pointermove')({ clientX: 80, clientY: 20 });
  listeners.get('pointerleave')();

  assert.equal(cancelledFrame, 7);
  assert.equal(pendingFrame, null);
  assert.equal(style.transform, '');
});
