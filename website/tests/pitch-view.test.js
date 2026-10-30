import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

import { fitPitch, playBounds } from '../src/modules/replay.js';
import { ISO, matchDay, matchDayExtent, mixBox, openingBox, pitchView, storyBox, uprightFor, viewAngles } from '../src/pitch-view.js';

const data = JSON.parse(readFileSync(new URL('../public/data/territory_hero.json', import.meta.url), 'utf8'));
const bounds = playBounds(data, 1.2);
const day = matchDay(bounds);
const extra = matchDayExtent(day);
const close = (a, b, tolerance = 1e-9) => Math.abs(a - b) <= tolerance;
const points = [[bounds.x0, bounds.y0], [20, 12], [bounds.x1, bounds.y1]];

test('overhead, the camera is exactly the match view the players are picked from', () => {
  for (const box of [storyBox(1440, 900, true), storyBox(390, 844, false), storyBox(1024, 768, false)]) {
    const fit = fitPitch(bounds, box);
    const overhead = pitchView(bounds, box, { rise: 1, extra });
    assert.equal(overhead.scale, fit.scale);
    assert.equal(overhead.upright, fit.upright);
    for (const [x, y] of points) assert.deepEqual(overhead.at(x, y, 1.6), fit.at(x, y));
    // just before it lands, the rising camera is already there: no jump at the handover
    const almost = pitchView(bounds, box, { rise: 0.99999, upright: fit.upright, extra });
    for (const [x, y] of points) {
      const [a, b] = [almost.at(x, y, 1.6), fit.at(x, y)];
      assert.ok(Math.hypot(a[0] - b[0], a[1] - b[1]) < 0.05, `${x},${y} jumps`);
    }
  }
});

test('on match day the camera looks over the mast: the near touchline in front, heights up the screen', () => {
  const box = openingBox(1440, 900, true);
  const view = pitchView(bounds, box, { rise: 0, upright: false, extra });
  assert.ok(close(view.turn, ISO.turn) && close(view.tilt, ISO.tilt), 'isometric: turned 45°, looking down at 30°');
  assert.ok(view.at(day.midX, day.bottom)[1] > view.at(day.midX, day.top)[1], 'the near touchline is lower on screen');
  assert.ok(view.depth(day.mast.x, day.mast.y) > view.depth(day.midX, day.midY), 'the mast stands in front of the pitch');
  assert.ok(view.at(20, 12, 1.75)[1] < view.at(20, 12, 0)[1], 'a player stands up the screen');
  // the near side of the turf is seen, the far side is not
  assert.ok(view.facing(0, 1) > 0 && view.facing(0, -1) < 0);
  // the whole drawing, mast and turf included, fits in its place under the opening line
  for (const [x, y, z] of extra) {
    const [sx, sy] = view.at(x, y, z);
    assert.ok(sx >= box.x - 0.5 && sx <= box.x + box.w + 0.5 && sy >= box.y - 0.5 && sy <= box.y + box.h + 0.5, `${x},${y},${z} is off the drawing`);
  }
});

test('the camera rises smoothly, and on a phone the pitch ends upright', () => {
  const box = storyBox(390, 844, false);
  assert.ok(box.h > box.w * 1.05);
  let previous = null;
  for (let i = 0; i <= 100; i += 1) {
    const view = pitchView(bounds, box, { rise: i / 100, upright: true, extra });
    const point = view.at(day.midX, day.top);
    if (previous) assert.ok(Math.hypot(point[0] - previous[0], point[1] - previous[1]) < box.w * 0.06, `a jump at rise ${i / 100}`);
    previous = point;
  }
  assert.ok(close(viewAngles(0, true).turn, ISO.turn), 'a phone opens on the same view as desktop');
  const end = viewAngles(1, true);
  assert.ok(close(end.turn, Math.PI / 2) && close(end.tilt, Math.PI / 2));
});

test('a pointer turns the low camera a little without resizing the drawing, and not at all from above', () => {
  const box = openingBox(1440, 900, true);
  const still = pitchView(bounds, box, { rise: 0, upright: false, extra });
  const turned = pitchView(bounds, box, { rise: 0, upright: false, extra, nudge: 0.1 });
  assert.equal(turned.scale, still.scale);
  assert.ok(close(turned.turn, still.turn + 0.1));
  assert.ok(close(viewAngles(1, false, 0.1).turn, 0), 'the nudge is gone once the camera has risen');
});

test('the two cameras film the whole pitch between them, overlapping in the middle', () => {
  const [left, right] = day.cameras;
  assert.equal(left.covers.x0, day.left);
  assert.equal(right.covers.x1, day.right);
  assert.ok(left.covers.x1 > right.covers.x0, 'the halves overlap');
  for (const camera of day.cameras) {
    assert.equal(camera.at[2], day.mast.height);
    assert.ok(camera.at[1] > day.bottom, 'behind the near touchline');
  }
  assert.ok(day.mast.y > day.bottom && day.mast.y < day.turf.y1, 'the mast stands on the turf');
});

test('the opening drawing hands over to the story position', () => {
  const opening = openingBox(1440, 900, true);
  const story = storyBox(1440, 900, true);
  assert.deepEqual(mixBox(opening, story, 0), opening);
  assert.deepEqual(mixBox(opening, story, 1), story);
  assert.ok(story.x >= 1440 * 0.29, 'desktop keeps the left 29% for the words');
  assert.ok(opening.y > 900 * 0.3, 'the drawing sits below the opening line');
});

test('a phone always stands the pitch upright, however little height the browser leaves', () => {
  // Chrome on iPhone keeps a bar at the top and the bottom: the box ends up wider than tall
  const short = storyBox(390, 660, false);
  assert.ok(short.h <= short.w * 1.05);
  assert.equal(uprightFor(390, short, false), true);
  assert.equal(pitchView(bounds, short, { rise: 1, upright: true }).upright, true);
  assert.equal(fitPitch(bounds, short, true).upright, true);
  // and the shorter screen keeps more of its height for the pitch
  assert.ok(short.h > 660 - 104 - 236);
  // desktop and landscape tablets still follow the shape of the box
  assert.equal(uprightFor(1440, storyBox(1440, 900, true), true), false);
  assert.equal(uprightFor(1024, storyBox(1024, 768, false), false), false);
});
