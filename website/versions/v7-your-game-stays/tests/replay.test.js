import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

import { FOLLOW, chaikin, clock, fitPitch, pathUntil, playBounds, positionAt, replayFrame, tracksFrom } from '../src/modules/replay.js';
import { beatStrength, sceneProgress, stageAt } from '../src/modules/timeline.js';

const data = JSON.parse(readFileSync(new URL('../../../public/data/territory_hero.json', import.meta.url), 'utf8'));

test('the followed player is tracked without a long gap across the replayed stretch', () => {
  const you = tracksFrom(data).get(FOLLOW.gid);
  for (let kf = FOLLOW.from; kf <= FOLLOW.to; kf += 0.5) assert.ok(positionAt(you, kf), `no position at keyframe ${kf}`);
});

test('positions bridge short gaps but never invent a long one', () => {
  const track = { points: [{ kf: 0, x: 0, y: 0 }, { kf: 2, x: 2, y: 2 }, { kf: 10, x: 9, y: 9 }] };
  assert.deepEqual(positionAt(track, 1), { x: 1, y: 1 });
  assert.equal(positionAt(track, 5), null);
  assert.equal(positionAt(track, 11), null);
});

test('the smoothed path keeps its ends and can be cut at any moment', () => {
  const points = [{ kf: 1, x: 0, y: 0 }, { kf: 2, x: 4, y: 0 }, { kf: 3, x: 4, y: 4 }];
  const smooth = chaikin(points, 2);
  assert.deepEqual(smooth[0], points[0]);
  assert.deepEqual(smooth.at(-1), points.at(-1));
  const cut = pathUntil(smooth, 2.5);
  assert.equal(cut.at(-1).kf, 2.5);
});

test('the replay runs forward, starts empty and ends on the path alone', () => {
  const start = replayFrame(0);
  const end = replayFrame(1);
  assert.equal(start.crowd, 0);
  assert.equal(start.kf, FOLLOW.from);
  assert.equal(end.kf, FOLLOW.to);
  assert.equal(end.crowd, 0);
  assert.equal(end.you, 0);
  assert.equal(end.trail, 1);
  let previous = -Infinity;
  for (let p = 0; p <= 1; p += 0.01) {
    const { kf } = replayFrame(p);
    assert.ok(kf >= previous);
    previous = kf;
  }
  assert.equal(clock((FOLLOW.to - FOLLOW.from) / data.meta.kf_hz), '00:47');
});

test('the pitch fits its box, and stands upright on a phone', () => {
  const bounds = playBounds(data, 1.2);
  for (const box of [{ x: 0, y: 0, w: 1200, h: 600 }, { x: 0, y: 0, w: 340, h: 480 }]) {
    const fit = fitPitch(bounds, box);
    assert.equal(fit.upright, box.h > box.w);
    for (const [x, y] of [[bounds.x0, bounds.y0], [bounds.x1, bounds.y1]]) {
      const [sx, sy] = fit.at(x, y);
      assert.ok(sx >= -0.01 && sx <= box.w + 0.01 && sy >= -0.01 && sy <= box.h + 0.01);
    }
  }
});

test('scene helpers: beats fade in and out, progress and stages stay in range', () => {
  assert.equal(beatStrength(0, 0, 0.5), 1);
  assert.equal(beatStrength(0.3, 0.4, 0.6), 0);
  assert.equal(beatStrength(0.5, 0.4, 0.6), 1);
  assert.equal(beatStrength(0.7, 0.4, 0.6), 0);
  assert.equal(sceneProgress(100, 3000, 800), 0);
  assert.equal(sceneProgress(-5000, 3000, 800), 1);
  assert.equal(stageAt(0, 4), 0);
  assert.equal(stageAt(1, 4), 3);
});
