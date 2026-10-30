import assert from 'node:assert/strict';
import test from 'node:test';

import { shouldDrawTerritoryFrame, territoryPixelRatio } from '../src/modules/territory.js';

test('the hero keeps drawing at 30fps on touch devices while the page scrolls', () => {
  assert.equal(shouldDrawTerritoryFrame({ lite: true, now: 200, lastDraw: 160 }), true);
  assert.equal(shouldDrawTerritoryFrame({ lite: true, now: 180, lastDraw: 160 }), false);
  assert.equal(shouldDrawTerritoryFrame({ lite: false, now: 180, lastDraw: 160 }), true);
});

test('the hero caps its retina canvas without softening the touch version', () => {
  assert.equal(territoryPixelRatio(3, false), 1.5);
  assert.equal(territoryPixelRatio(2, true), 1);
  assert.equal(territoryPixelRatio(1, false), 1);
});
