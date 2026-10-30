import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

import { CONTOUR_LEVELS, heatField, heatPeak } from '../src/modules/contours.js';
import { playBounds } from '../src/modules/replay.js';
import { RELIEF_HEIGHT, cardCamera, fieldInside, plateColour, reliefExtent, reliefLevels, terraces } from '../src/card-relief.js';

const text = (path) => readFileSync(new URL(path, import.meta.url), 'utf8');
const portrait = JSON.parse(text('../public/data/player_portrait.json'));
const tracking = JSON.parse(text('../public/data/territory_hero.json'));
const player = portrait.players.find(({ gid }) => gid === 9);
const { nx, ny, cell_m: cell } = portrait.meta.grid;
const bytes = Uint8Array.from(Buffer.from(player.heat_b64, 'base64'));
const bounds = playBounds(tracking, 1.2);
const field = fieldInside(heatField(bytes, nx, ny), cell, bounds);

// the field's value at a point in metres (nearest upsampled sample)
const valueAt = (x, y) => {
  const gx = Math.round((x / cell - 0.5) * 2);
  const gy = Math.round((y / cell - 0.5) * 2);
  if (gx < 0 || gy < 0 || gx >= field.nx || gy >= field.ny) return 0;
  return field.values[gy * field.nx + gx];
};

test('every match adds height: the plates rise one at a time into the whole model', () => {
  const first = terraces(1);
  assert.equal(first[0].grow, 1);
  assert.ok(first.slice(1).every(({ grow }) => grow === 0), 'one match, one plate');
  const growing = terraces(3.5);
  assert.ok(growing[3].grow > 0 && growing[3].grow < 1, 'the fourth plate is on its way up');
  const whole = terraces(CONTOUR_LEVELS.length);
  assert.ok(Math.abs(whole.at(-1).top - RELIEF_HEIGHT) < 1e-9);
  whole.forEach((plate, k) => {
    assert.ok(plate.top > plate.bottom);
    if (k) assert.equal(plate.bottom, whole[k - 1].top, 'each plate sits on the one below');
  });
});

test('the model stops at the pitch lines', () => {
  for (const [x, y] of [[bounds.x0 - 1, 14], [bounds.x1 + 1, 14], [20, bounds.y0 - 1], [20, bounds.y1 + 1]]) assert.equal(valueAt(x, y), 0);
  assert.ok(Math.max(...field.values) > 0.9, 'the busiest spot is inside');
});

test('every wall of every plate faces out, and they all run the same way round', () => {
  const levels = reliefLevels(field, cell);
  assert.equal(levels.length, CONTOUR_LEVELS.length);
  for (const { level, walls } of levels) {
    assert.ok(walls.length > 0);
    let outward = 0;
    for (const [ax, ay, bx, by, wx, wy] of walls) {
      assert.ok((bx - ax) * wy - (by - ay) * wx >= -1e-9, 'one winding for every wall');
      const mx = (ax + bx) / 2;
      const my = (ay + by) / 2;
      if (valueAt(mx + wx * cell, my + wy * cell) < level && valueAt(mx - wx * cell, my - wy * cell) >= level) outward += 1;
    }
    assert.ok(outward / walls.length > 0.9, `level ${level}: ${outward} of ${walls.length} walls face out`);
  }
});

test('the camera lowers and turns as the record builds, and follows the pointer', () => {
  assert.ok(cardCamera(1).rise < cardCamera(0).rise, 'lower: more model, less map');
  assert.notEqual(cardCamera(1).nudge, cardCamera(0).nudge);
  assert.ok(cardCamera(0.5, 0.5).nudge > cardCamera(0.5, -0.5).nudge);
});

test('the top plate, where they spent most time, is the lit one and stays in the picture', () => {
  assert.deepEqual(plateColour(CONTOUR_LEVELS.length - 1, CONTOUR_LEVELS.length), [203, 250, 115]);
  const peak = heatPeak(bytes, nx, cell);
  assert.ok(peak[0] > bounds.x0 && peak[0] < bounds.x1 && peak[1] > bounds.y0 && peak[1] < bounds.y1);
  assert.ok(reliefExtent(bounds, peak).some(([, , z]) => z > RELIEF_HEIGHT));
});

test('only the homepage draws the card as a model; the shelved V7 keeps its flat map', () => {
  assert.match(text('../src/main.js'), /mountCard\(.*\{ relief: true \}\);/);
  assert.doesNotMatch(text('../versions/v7-your-game-stays/src/main.js'), /relief/);
});
