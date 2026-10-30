import assert from 'node:assert/strict';
import test from 'node:test';

import { initNav } from '../src/modules/nav.js';

function makeElement() {
  const listeners = new Map();
  const attributes = new Map();
  const classes = new Set();
  let focusOptions = null;

  return {
    classList: {
      add(name) {
        classes.add(name);
      },
      remove(name) {
        classes.delete(name);
      },
      toggle(name, force) {
        if (force) classes.add(name);
        else classes.delete(name);
      },
      contains(name) {
        return classes.has(name);
      },
    },
    querySelector() { return null; },
    addEventListener(name, callback) {
      listeners.set(name, callback);
    },
    dispatch(name, event = {}) {
      listeners.get(name)?.(event);
    },
    setAttribute(name, value) {
      attributes.set(name, String(value));
    },
    getAttribute(name) {
      return attributes.get(name) ?? null;
    },
    removeAttribute(name) {
      attributes.delete(name);
    },
    focus(options) {
      focusOptions = options;
    },
    getFocusOptions() {
      return focusOptions;
    },
  };
}

test('mobile navigation restores focus when a link closes the menu', () => {
  const header = makeElement();
  const toggle = makeElement();
  const links = makeElement();
  const link = makeElement();
  links.querySelectorAll = () => [link];

  const previousWindow = globalThis.window;
  const previousDocument = globalThis.document;
  globalThis.window = {
    scrollY: 0,
    addEventListener() {},
    matchMedia() {
      return { matches: true, addEventListener() {} };
    },
  };
  globalThis.document = {
    querySelector(selector) {
      return {
        '[data-site-header]': header,
        '[data-menu-toggle]': toggle,
        '[data-nav-links]': links,
        '[data-faq]': null,
        '[data-current-year]': null,
      }[selector] ?? null;
    },
  };

  try {
    initNav();
    assert.equal(links.getAttribute('aria-hidden'), 'true');
    assert.equal(link.getAttribute('tabindex'), '-1');

    toggle.dispatch('click');
    assert.equal(toggle.getAttribute('aria-expanded'), 'true');
    assert.equal(links.getAttribute('aria-hidden'), 'false');
    assert.equal(link.getAttribute('tabindex'), '0');

    link.dispatch('click');
    assert.equal(toggle.getAttribute('aria-expanded'), 'false');
    assert.equal(links.getAttribute('aria-hidden'), 'true');
    assert.deepEqual(toggle.getFocusOptions(), { preventScroll: true });
  } finally {
    globalThis.window = previousWindow;
    globalThis.document = previousDocument;
  }
});

test('desktop stadium navigation closes accessibly, remembers discovery and supports keyboard and outside dismissal', () => {
  const header = makeElement();
  const toggle = makeElement();
  const links = makeElement();
  const link = makeElement();
  const rolls = [];
  toggle.querySelector = () => ({ getBoundingClientRect: () => ({ left: 200, width: 10, bottom: 40 }) });
  link.getBoundingClientRect = () => ({ left: 0, top: 70, width: 300 });
  link.animate = (frames, options) => {
    const animation = { frames, options, cancel() { animation.cancelled = true; } };
    rolls.push(animation);
    return animation;
  };
  header.contains = (target) => [header, toggle, links, link].includes(target);
  links.querySelectorAll = () => [link];
  const windowListeners = new Map();
  const documentListeners = new Map();
  const storage = new Map();
  const previousWindow = globalThis.window;
  const previousDocument = globalThis.document;
  globalThis.window = {
    scrollY: 0,
    addEventListener: (key, fn) => windowListeners.set(key, fn),
    matchMedia: () => ({ matches: false, addEventListener() {} }),
    sessionStorage: { getItem: (key) => storage.get(key), setItem: (key, value) => storage.set(key, value) },
  };
  globalThis.document = {
    querySelector: (selector) => ({ '[data-site-header]': header, '[data-menu-toggle]': toggle, '[data-nav-links]': links, '[data-stadium-nav]': header })[selector] ?? null,
    addEventListener: (key, fn) => documentListeners.set(key, fn),
  };
  try {
    initNav();
    assert.equal(links.inert, true, 'closed links cannot receive focus at desktop widths');
    assert.equal(link.getAttribute('tabindex'), '-1');
    assert.equal(toggle.classList.contains('is-undiscovered'), true);
    let prevented = false;
    toggle.dispatch('keydown', { key: 'ArrowDown', preventDefault() { prevented = true; } });
    assert.equal(prevented, true);
    assert.equal(links.inert, false);
    assert.match(rolls[0].frames[0].transform, /translate\(55px, -30px\)/, 'tickets start at the measured stadium entrance');
    assert.equal(rolls[0].options.fill, 'backwards');
    assert.deepEqual(link.getFocusOptions(), { preventScroll: true });
    assert.equal(toggle.classList.contains('is-undiscovered'), false);
    assert.equal(storage.get('skillytics-menu-discovered'), '1');
    windowListeners.get('keydown')({ key: 'Escape' });
    assert.equal(links.inert, true);
    assert.deepEqual(toggle.getFocusOptions(), { preventScroll: true });
    assert.equal(rolls[0].cancelled, true, 'closing cancels a ticket mid-roll');
    toggle.dispatch('click');
    documentListeners.get('click')({ target: {} });
    assert.equal(toggle.getAttribute('aria-expanded'), 'false');
    toggle.dispatch('click');
    documentListeners.get('focusin')({ target: {} });
    assert.equal(links.inert, true);
    initNav();
    assert.equal(toggle.classList.contains('is-undiscovered'), false, 'returning visitors in this session get no nudge');
  } finally {
    globalThis.window = previousWindow;
    globalThis.document = previousDocument;
  }
});
