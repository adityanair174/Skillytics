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
