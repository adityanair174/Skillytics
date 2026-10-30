import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { runInNewContext } from 'node:vm';

const page = readFileSync(new URL('../index.html', import.meta.url), 'utf8');
const bootstrap = page.match(/<script>\s*([\s\S]*?)<\/script>/)[1];

function enter({ reducedMotion = false, hash = '', supported = true } = {}) {
  const listeners = new Map();
  const rootAttributes = new Map();
  const skip = {};
  let timer;
  const intro = {
    open: false,
    removed: false,
    remove() { this.removed = true; },
    showModal: supported ? function () { this.open = true; } : undefined,
    close() { this.open = false; listeners.get('close')?.(); },
    addEventListener(name, listener) { listeners.set(name, listener); },
    querySelector() { return { addEventListener(name, listener) { skip[name] = listener; } }; },
  };
  runInNewContext(bootstrap, {
    document: {
      querySelector: () => intro,
      documentElement: {
        setAttribute: (name, value) => rootAttributes.set(name, value),
        removeAttribute: (name) => rootAttributes.delete(name),
      },
    },
    location: { hash },
    matchMedia: () => ({ matches: reducedMotion }),
    setTimeout(callback, delay) { timer = { callback, delay }; return 1; },
    clearTimeout() { timer = null; },
  });
  return { intro, rootAttributes, listeners, skip, timer: () => timer };
}

test('a missing main bundle cannot trap the visitor behind the entrance', () => {
  const state = enter();
  assert.equal(state.intro.open, true);
  assert.equal(state.timer().delay, 4500);
  state.timer().callback();
  assert.equal(state.intro.open, false);
  assert.equal(state.intro.removed, true);
  assert.equal(state.rootAttributes.size, 0);
  assert.equal(state.timer(), null);
});

test('Skip and Escape work before the main bundle has loaded', () => {
  for (const action of ['skip', 'escape']) {
    const state = enter();
    if (action === 'skip') state.skip.click();
    else state.listeners.get('cancel')({ preventDefault() {} });
    assert.equal(state.intro.open, false);
    assert.equal(state.intro.removed, true);
    assert.equal(state.rootAttributes.size, 0);
    assert.equal(state.timer(), null);
  }
});

test('reduced motion, direct section links and unsupported dialogs bypass the entrance', () => {
  for (const options of [{ reducedMotion: true }, { hash: '#find' }, { supported: false }]) {
    const state = enter(options);
    assert.equal(state.intro.open, false);
    assert.equal(state.intro.removed, true);
    assert.equal(state.rootAttributes.size, 0);
    assert.equal(state.timer(), undefined);
  }
});
