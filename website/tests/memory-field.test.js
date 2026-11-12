import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

import {
  DOMAIN_SCALE, fieldCamera, fieldRay, groundToField, rayToGround, trackToGround,
} from '../src/memory-field-model.js';

const field = { length_m: 37.25, width_m: 27.75 };

test('the shader hero looks at the centre spot from the touchline, then from above', () => {
  for (const aspect of [1.6, 0.46]) {
    const low = fieldCamera({ p: 0, aspect });
    const high = fieldCamera({ p: 1, aspect });
    assert.ok(high.ro[1] > low.ro[1] * 4, 'the camera rises as the hero scrolls');
    assert.ok(low.lens > 0 && high.lens === 0, 'the fish-eye flattens out');
    for (const camera of [low, high]) {
      // the ray through the point the pitch is centred on lands on the centre spot
      const ray = fieldRay(camera, camera.shift[0] / aspect, camera.shift[1], aspect);
      const [x, z] = rayToGround(camera, ray);
      assert.ok(Math.hypot(x, z) < 1e-6);
    }
  }
});

test('the pointer lands on the pitch where it points, and nowhere above the horizon', () => {
  const camera = fieldCamera({ p: 0, aspect: 1.6 });
  assert.equal(rayToGround(camera, fieldRay(camera, 0, 0.95, 1.6)), null);
  const ground = rayToGround(camera, fieldRay(camera, 0.3, -0.4, 1.6));
  assert.ok(ground && ground.every(Number.isFinite));
});

test('the heat texture covers the pitch and a margin around it', () => {
  assert.deepEqual(groundToField(trackToGround(field.length_m / 2, field.width_m / 2, field), field), [0.5, 0.5]);
  const corner = groundToField(trackToGround(0, 0, field), field);
  const margin = 0.5 - 0.5 / DOMAIN_SCALE;
  assert.ok(Math.abs(corner[0] - margin) < 1e-9 && Math.abs(corner[1] - margin) < 1e-9);
});

test('the page keeps its 2D hero for browsers without WebGL2 and stays still on request', () => {
  const main = readFileSync(new URL('../src/main.js', import.meta.url), 'utf8');
  assert.match(main, /if \(!mountMemoryField\(heroCanvas, tracking\)\) \{\s*new TerritoryScene/);
  const scene = readFileSync(new URL('../src/memory-field.js', import.meta.url), 'utf8');
  assert.match(scene, /if \(this\.raf \|\| this\.reduced/);
});

test('the surfaces: lamps come up while the cameras film, and foil grows with the card', async () => {
  const { FOIL_BY_STAGE, lampsAt } = await import('../src/surfaces.js');
  assert.ok(lampsAt(0.2) > 0.9 && lampsAt(0.95) > 0.9, 'lit for "Filming" at the start and for the next game');
  assert.ok(lampsAt(0.5) < 0.05, 'dark while the player studies their own match');
  assert.deepEqual([...FOIL_BY_STAGE].sort((a, b) => a - b), FOIL_BY_STAGE);
  assert.equal(FOIL_BY_STAGE.length, 4);
  const { surfaceScale } = await import('../src/shader-surface.js');
  assert.equal(surfaceScale(3, true), 1);
  assert.equal(surfaceScale(2, false, { max: 0.75 }), 0.75);
});

test('steps 04-06: the open space is the spot furthest from everyone, and routes thin without losing their ends', async () => {
  const { findFrame, openSpace } = await import('../src/find-model.js');
  const bounds = { x0: 0, y0: 0, x1: 36, y1: 26 };
  const spot = openSpace([[30, 20], [28, 6], [20, 13]], bounds);
  assert.ok(spot.at[0] < 10, 'everyone is on the right, so the space is on the left');
  assert.ok(spot.clear > 10);
  const window = { start: 1, freeze: 100 };
  assert.equal(findFrame(0.6, window).spaces, 0, 'not before your path has drawn');
  assert.equal(findFrame(0.73, window).spaces, 1);
  assert.equal(findFrame(0.8, window).spaces, 0, 'gone once the illustration takes over');
  const { readFileSync: read } = await import('node:fs');
  const glow = read(new URL('../src/find-glow.js', import.meta.url), 'utf8');
  assert.match(glow, /if \(!surface\) return null;/, 'without WebGL2 the scene keeps its own lines');
  assert.match(glow, /if \(layer\) section\.classList\.add/);
});

test('draw your run: a drawn run adds up to honest numbers and a card', async () => {
  const model = await import('../src/run-model.js');
  const pitch = { length_m: 36, width_m: 27 };
  // two seconds up the middle of the pitch, 30 m, half of it with nobody near
  const samples = Array.from({ length: 61 }, (_, i) => ({ x: 3 + i * 0.5, y: 13.5, dt: i ? 1 / 30 : 0, clear: i < 30 ? 2 : 9, stroke: 1 }));
  const stats = model.runStats(samples, pitch);
  assert.equal(stats.metres, 30);
  assert.ok(stats.space > 45 && stats.space < 56);
  assert.equal(stats.zones, 3);
  assert.equal(stats.style.title, 'The box-to-box runner.');
  // a second stroke elsewhere adds no distance for the jump between them
  const jumped = [...samples, { x: 3, y: 2, dt: 0, clear: 9, stroke: 2 }];
  assert.equal(Math.round(model.runDistance(jumped)), 30);
  const heat = model.runHeat(samples, pitch);
  assert.equal(heat.values.length, heat.nx * heat.ny);
  assert.ok(Math.max(...heat.values) <= 1.0001 && Math.max(...heat.values) > 0.99);
  // the pitch stands upright on a tall screen and the two mappings undo each other
  const fit = model.runFit(pitch, { x: 0, y: 0, w: 360, h: 640 });
  assert.equal(fit.upright, true);
  const [x, y] = fit.back(...fit.at(10, 20));
  assert.ok(Math.abs(x - 10) < 1e-9 && Math.abs(y - 20) < 1e-9);
  assert.equal(model.cardName('  aditya   nair the long one '), 'ADITYA NAIR TH');
  assert.equal(model.cardName(''), 'YOUR NAME');
  const { readFileSync: read } = await import('node:fs');
  const card = read(new URL('../src/run-card.js', import.meta.url), 'utf8');
  assert.match(card, /A REAL RUN · PILOT MATCH/, 'the card says whose run it is');
  const studio = read(new URL('../src/run-studio.js', import.meta.url), 'utf8');
  assert.match(studio, /real player’s run from a pilot match, with your name on it/);
  assert.doesNotMatch(studio, /BUDGET_S|Draw one run/, 'nobody is asked to draw');
});
