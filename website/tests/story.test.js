import assert from 'node:assert/strict';
import test from 'node:test';

import { initStory } from '../src/modules/story.js';

function makeThought(start, end) {
  const attributes = new Map();
  return {
    dataset: { start: String(start), end: String(end) },
    style: { setProperty() {} },
    classList: { toggle() {} },
    setAttribute(name, value) {
      attributes.set(name, String(value));
    },
    getAttribute(name) {
      return attributes.get(name) ?? null;
    },
  };
}

test('hero story advances its readout and hides inactive thoughts', () => {
  let top = 0;
  const readout = { textContent: '' };
  const thoughts = [
    makeThought(-0.08, 0.2),
    makeThought(0.19, 0.42),
    makeThought(0.41, 0.66),
    makeThought(0.64, 0.93),
  ];
  const hero = {
    offsetHeight: 300,
    getBoundingClientRect() {
      return { top };
    },
    querySelector(selector) {
      return selector === '[data-story-readout]' ? readout : null;
    },
  };
  const listeners = new Map();
  const previousWindow = globalThis.window;
  const previousDocument = globalThis.document;
  const previousRequestAnimationFrame = globalThis.requestAnimationFrame;
  const pendingFrames = [];
  globalThis.window = {
    innerHeight: 100,
    addEventListener(name, callback) {
      listeners.set(name, callback);
    },
    matchMedia() {
      return { matches: false };
    },
  };
  globalThis.document = {
    querySelector(selector) {
      return selector === '[data-hero-story]' ? hero : null;
    },
    querySelectorAll(selector) {
      return selector === '[data-thought]' ? thoughts : [];
    },
  };
  globalThis.requestAnimationFrame = (callback) => {
    pendingFrames.push(callback);
    return pendingFrames.length;
  };
  const flushFrame = () => pendingFrames.shift()();

  try {
    initStory();
    assert.equal(readout.textContent, '01 / 04');
    assert.equal(thoughts[0].getAttribute('aria-hidden'), 'false');
    assert.equal(thoughts[3].getAttribute('aria-hidden'), 'true');

    top = -100;
    listeners.get('scroll')();
    flushFrame();
    assert.equal(readout.textContent, '03 / 04');
    assert.equal(thoughts[2].getAttribute('aria-hidden'), 'false');

    top = -160;
    listeners.get('scroll')();
    flushFrame();
    assert.equal(readout.textContent, '04 / 04');
    assert.equal(thoughts[3].getAttribute('aria-hidden'), 'false');

    top = -200;
    listeners.get('scroll')();
    flushFrame();
    assert.equal(readout.textContent, '04 / 04');
    assert.equal(thoughts[3].getAttribute('aria-hidden'), 'false');
  } finally {
    globalThis.window = previousWindow;
    globalThis.document = previousDocument;
    globalThis.requestAnimationFrame = previousRequestAnimationFrame;
  }
});
