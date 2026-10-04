import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

import { CONTOUR_LEVELS, contourSegments, heatContours, heatPeak, upsample } from '../src/modules/contours.js';

test('a single peak gives one closed ring, crossing each edge halfway', () => {
  // 3 x 3 grid, 1 in the middle: the 0.5 contour is a diamond around it
  const grid = [0, 0, 0, 0, 1, 0, 0, 0, 0];
  const segments = contourSegments(grid, 3, 3, 0.5);
  assert.equal(segments.length, 4);
  const points = segments.flat().map(([x, y]) => `${x},${y}`);
  for (const point of ['0.5,1', '1,0.5', '1.5,1', '1,1.5']) {
    assert.equal(points.filter((p) => p === point).length, 2, `${point} should join two segments`);
  }
});

test('upsampling keeps the original values and fills halfway between them', () => {
  const { values, nx, ny } = upsample([0, 2, 4, 6], 2, 2);
  assert.equal(nx, 3);
  assert.equal(ny, 3);
  assert.deepEqual([...values], [0, 1, 2, 2, 3, 4, 4, 5, 6]);
});

test('the real card player gives a ring for every level, each inside the pitch', () => {
  const portrait = JSON.parse(readFileSync(new URL('../public/data/player_portrait.json', import.meta.url), 'utf8'));
  const player = portrait.players.find(({ gid }) => gid === 9);
  const { nx, ny, cell_m: cell } = portrait.meta.grid;
  const bytes = Uint8Array.from(Buffer.from(player.heat_b64, 'base64'));
  const levels = heatContours(bytes, nx, ny, cell);
  assert.equal(levels.length, CONTOUR_LEVELS.length);
  levels.forEach((segments, index) => {
    assert.ok(segments.length > 10, `level ${index} has ${segments.length} segments`);
    for (const [x, y] of segments.flat()) assert.ok(x >= 0 && x <= nx * cell && y >= 0 && y <= ny * cell);
  });
  // higher levels are smaller rings
  assert.ok(levels[0].length > levels.at(-1).length);
});

test('the busiest spot is the middle of the busiest cell', () => {
  // 3 x 2 grid of 0.4 m cells, busiest at column 2, row 1
  assert.deepEqual(heatPeak([0, 10, 20, 5, 30, 90], 3, 0.4).map((m) => Number(m.toFixed(2))), [1, 0.6]);
});
