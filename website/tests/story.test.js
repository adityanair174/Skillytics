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
  let reduced = false;
  const readout = { textContent: '' };
  const thoughts = [
    makeThought(-0.08, 0.19),
    makeThought(0.18, 0.39),
    makeThought(0.38, 0.55),
    makeThought(0.54, 0.78),
    makeThought(0.77, 0.97),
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
      return { matches: reduced };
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
    assert.equal(readout.textContent, '01 / 05');
    assert.equal(thoughts[0].getAttribute('aria-hidden'), 'false');
    assert.equal(thoughts[3].getAttribute('aria-hidden'), 'true');

    top = -92;
    listeners.get('scroll')();
    flushFrame();
    assert.equal(readout.textContent, '03 / 05');
    assert.equal(thoughts[2].getAttribute('aria-hidden'), 'false');

    top = -178;
    listeners.get('scroll')();
    flushFrame();
    assert.equal(readout.textContent, '05 / 05');
    assert.equal(thoughts[4].getAttribute('aria-hidden'), 'false');

    top = -200;
    listeners.get('scroll')();
    flushFrame();
    assert.equal(readout.textContent, '05 / 05');
    assert.equal(thoughts[4].getAttribute('aria-hidden'), 'false');
    reduced = true;
    top = 0;
    initStory();
    assert.equal(readout.textContent, '05 / 05');
    assert.equal(thoughts[0].getAttribute('aria-hidden'), 'true');
    assert.equal(thoughts[4].getAttribute('aria-hidden'), 'false', 'the final line remains accessible with reduced motion');
  } finally {
    globalThis.window = previousWindow;
    globalThis.document = previousDocument;
    globalThis.requestAnimationFrame = previousRequestAnimationFrame;
  }
});
