import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

import { cardPaletteAt } from '../src/modules/card.js';
import { tracksFrom } from '../src/modules/replay.js';
import { V8_CARD_STAGES } from '../src/card-stages.js';
import { AUTO_PICK_AT, ILLUSTRATED_FROM, RISEN_AT, STEPS, SUGGESTED, findFrame, freezeFrame, nearestPlayer, pathPieces } from '../src/find-model.js';
import { storyBox } from '../src/pitch-view.js';

const read = (path) => readFileSync(new URL(path, import.meta.url), 'utf8');
const data = JSON.parse(read('../public/data/territory_hero.json'));
const page = read('../index.html');

test('the story runs in order: the question, play, open the app, choose a player, movement, a run, the return pass', () => {
  const window = { start: 1, freeze: 90 };
  assert.equal(findFrame(0, window).step, 0);
  STEPS.forEach((at, index) => assert.equal(findFrame(at + 0.001, window).step, index + 1));
  // the opening line sits over the pitch as it is on match day, players already on it
  const opening = findFrame(0, window);
  assert.deepEqual([opening.stage, opening.rise, opening.lit, opening.cover, opening.crowd], [0, 0, 0, 0, 1]);
  // the drawing makes room for the words before the play copy has faded in
  assert.equal(STEPS[0], 0.17);
  assert.equal(findFrame(STEPS[0] + 0.05, window).stage, 1);
  // 01 Play: the cameras switch on and show what they film, all before the camera rises
  assert.equal(findFrame(STEPS[0], window).lit, 1);
  assert.equal(findFrame(STEPS[1], window).cover, 1);
  // 02 Your match: the camera rises to the match view, and is there before anyone is picked
  assert.equal(findFrame(STEPS[1], window).rise, 0);
  assert.equal(findFrame(RISEN_AT, window).rise, 1);
  assert.ok(RISEN_AT < STEPS[2]);
  assert.equal(findFrame(RISEN_AT, window).hint, 0, 'no rings until the pitch is seen from above');
  // the match plays under the opening and while the camera rises, then holds
  assert.equal(findFrame(0, window).kf, 1);
  assert.ok(findFrame(0.2, window).kf > 1);
  assert.equal(findFrame(RISEN_AT, window).kf, 90);
  assert.equal(findFrame(0.4, window).kf, 90);
  assert.ok(findFrame(0.45, window).hint > 0.9, 'rings round the players while you look');
  // the example player appears only after the interactive beat has finished
  assert.ok(AUTO_PICK_AT >= STEPS[3]);
  // your path draws, and only then the illustration takes over
  assert.equal(findFrame(0.6, window).path, 0);
  assert.equal(findFrame(0.74, window).path, 1);
  assert.equal(findFrame(0.74, window).illustrated, false);
  assert.equal(findFrame(ILLUSTRATED_FROM, window).illustrated, true);
  const end = findFrame(1, window);
  assert.deepEqual([end.pass, end.run, end.back, end.there], [1, 1, 1, 1]);
});

test('the match holds on its busiest moment with the suggested player in it', () => {
  const kf = freezeFrame(data.players, 45, 140);
  assert.ok(kf >= 45 && kf <= 140);
  assert.ok(data.players[kf].some(([gid]) => gid === SUGGESTED));
  const most = Math.max(...data.players.slice(45, 141).filter((frame) => frame.some(([gid]) => gid === SUGGESTED)).map((frame) => frame.length));
  assert.equal(data.players[kf].length, most);
});

test('a tap lands on the nearest player within reach, or on nobody', () => {
  const dots = [{ gid: 1, x: 100, y: 100 }, { gid: 2, x: 130, y: 100 }];
  assert.equal(nearestPlayer(dots, 112, 100, 30), 1);
  assert.equal(nearestPlayer(dots, 120, 101, 30), 2);
  assert.equal(nearestPlayer(dots, 300, 300, 30), null);
});

test('a path breaks where tracking lost the player, rather than inventing the gap', () => {
  const track = { points: [{ kf: 1, x: 0, y: 0 }, { kf: 2, x: 1, y: 0 }, { kf: 3, x: 2, y: 0 }, { kf: 30, x: 9, y: 9 }, { kf: 31, x: 10, y: 9 }] };
  const pieces = pathPieces(track);
  assert.equal(pieces.length, 2);
  assert.ok(pieces[0].at(-1).kf <= 3 && pieces[1][0].kf >= 30);
  // the suggested player is tracked through most of the clip
  const suggested = pathPieces(tracksFrom(data).get(SUGGESTED));
  assert.ok(suggested.length >= 1 && suggested.length <= 3);
});

test('the page: one pinned story after the hero, then the card, the world line and the way in', () => {
  const at = (id) => page.indexOf(`id="${id}"`);
  assert.ok(at('top') < at('find') && at('find') < at('card') && at('card') < at('early-access'));
  assert.match(page, /Your next game <br \/><em>could tell you\.<\/em>/);
  assert.match(page, /Skillytics cameras capture the match\./);
  assert.match(page, /Your match is ready\./);
  assert.match(page, /Pick Yourself\./);
  assert.match(page, /Every dot is a player\./);
  assert.match(page, /Click a dot/);
  assert.match(page, /Tap a dot/);
  assert.match(page, /Show me an example/);
  assert.doesNotMatch(page, /let us pick for you/i);
  assert.match(page, /The world may not know your name\. <em>Yet\.<\/em>/);
  // menu, hero, closing invitation, and the header's Join once you're past the hero
  assert.equal(page.match(/data-open-access/g)?.length, 4);
  assert.doesNotMatch(page, /<meta name="robots" content="noindex,nofollow" \/>/, 'the production homepage can be indexed');
  assert.match(page, /href="#find">See how it works/);
});

test('the page says what is real and what is illustrated, and makes no promises it can’t keep', () => {
  assert.doesNotMatch(page, /data-find-proof|Real tracking from a pilot match/);
  assert.doesNotMatch(read('../src/find.js'), /data-find-proof|Illustrated example: pass, move, receive/);
  assert.doesNotMatch(page, /Illustrative card, drawn from a real pilot player’s movement\./);
  assert.doesNotMatch(page, /Keep this card/);
  assert.doesNotMatch(page, /02 \/ Find yourself in the game|03 \/ Your card|04 \/ The first generation/);
  assert.match(page, /the card’s progression stages show how it works; they’re illustrations\./);
  // no cities, no pitch finder, no notification, no claim that we recognise you
  assert.doesNotMatch(page, /Hyderabad|Bengaluru|Bangalore|Mumbai|Find a pitch|notification|recogni[sz]e/i);
  assert.doesNotMatch(page, /[↔-↙✳✴❇]/u, 'no character an iPhone shows as an emoji');
});

test('scroll advances four named tiers from the first match to 100+', () => {
  assert.deepEqual(V8_CARD_STAGES.map(({ tier }) => tier), ['Beginner', 'Amateur', 'Rising', 'Advanced']);
  assert.deepEqual(V8_CARD_STAGES.map(({ matchLabel }) => matchLabel), ['01', '10', '50+', '100+']);
  for (const { tier, matchLabel } of V8_CARD_STAGES) {
    assert.match(page, new RegExp(`${tier}[\\s\\S]*Match ${matchLabel.replace('+', '\\+')}`));
  }
  assert.equal(page.match(/data-card-tier-step/g)?.length, 4);
  assert.doesNotMatch(page, /data-card-match(?:=|\s|>)/, 'the tiers are driven by scroll, not buttons');
  const css = read('../src/styles/v8.css');
  for (const stage of [0, 1, 2, 3]) assert.match(css, new RegExp(`\\.card-v8 \\.pc\\[data-stage="${stage}"\\]`));
  assert.equal(new Set(V8_CARD_STAGES.map(({ palette }) => palette)).size, 4);
  assert.match(css, /\.scenes-live \.card-v8\s*\{[^}]*height:\s*360svh/s);
  assert.match(read('../src/main.js'), /const scenes = \[find, card\];/);
});

test('the card palette blends continuously as the visitor scrolls', () => {
  const beginner = cardPaletteAt(V8_CARD_STAGES, 0);
  const between = cardPaletteAt(V8_CARD_STAGES, 0.25);
  const advanced = cardPaletteAt(V8_CARD_STAGES, 1);
  assert.notDeepEqual(beginner, between);
  assert.notDeepEqual(between, advanced);
  assert.match(beginner['--tier-a'], /^rgb\(/);
  assert.match(advanced['--tier-accent'], /^rgb\(/);
});

test('only a player chosen by the visitor is labelled as them', () => {
  const source = read('../src/find.js');
  assert.match(source, /pickedByYou \? ['\"]THAT’S ME['\"] : ['\"]EXAMPLE PLAYER['\"]/);
});

test('desktop gives the story a quarter-width copy rail and the pitch the remaining space', () => {
  const css = read('../src/styles/v8.css');
  const desktop = css.slice(css.indexOf('@media (min-width: 900px)'));
  assert.match(desktop, /\.find__hud\.shell\s*{[^}]*width:\s*100%/s);
  // the canvas spans the screen (the opening drawing sits under the full-width line);
  // find.js keeps the story's pitch to the right of the copy rail
  assert.doesNotMatch(desktop.slice(0, desktop.indexOf('\n}\n')), /\.find canvas/);
  const box = storyBox(1440, 900, true);
  assert.ok(box.x >= 1440 * 0.29 && box.x + box.w <= 1440);
  assert.match(desktop, /\.scenes-live \.find__steps\s*{[^}]*left:\s*var\(--find-gutter\);[^}]*width:\s*calc\(25% - var\(--find-gutter\)\)/s);
  assert.match(desktop, /\.scenes-live \.find__steps li\s*{[^}]*transform:\s*translateY\(calc\(-50%/s);
  assert.match(desktop, /\.find__intro\s*{[^}]*width:\s*100%;[^}]*text-align:\s*center/s);
  assert.match(desktop, /\.find__intro br\s*{\s*display:\s*none/);
});

test('your path is smoothed: the wobble goes, the run and its ends stay', async () => {
  const { smoothPoints } = await import('../src/find-model.js');
  const wobbly = Array.from({ length: 30 }, (_, kf) => ({ kf, x: kf, y: kf % 2 ? 0.4 : -0.4 }));
  const smooth = smoothPoints(wobbly);
  assert.deepEqual(smooth[0], wobbly[0]);
  assert.deepEqual(smooth.at(-1), wobbly.at(-1));
  const wobble = (points) => Math.max(...points.slice(5, -5).map(({ y }) => Math.abs(y)));
  assert.ok(wobble(smooth) < wobble(wobbly) / 4, 'side to side jitter is mostly gone');
  // away from the ends (where the window is one-sided) a straight run is untouched
  smooth.slice(5, -5).forEach(({ x, kf }) => assert.ok(Math.abs(x - kf) < 0.01, 'the run itself is untouched'));
});

test('the next match is drawn on the same pitch, carrying on from where your path ended', async () => {
  const { lessonGeometry, partOf } = await import('../src/find-model.js');
  const bounds = { x0: 3.88, x1: 33.2, y0: 3.82, y1: 23.18 };
  const anchored = lessonGeometry(bounds, [12.8, 18.2]);
  assert.deepEqual(anchored.you.map((v) => Number(v.toFixed(2))), [12.8, 18.2]);
  // even from a corner, the players, the runs and the space stay inside the lines
  for (const anchor of [[33, 23], [4, 4], [33, 4]]) {
    const lesson = lessonGeometry(bounds, anchor);
    for (const [x, y] of [lesson.you, lesson.mate, ...lesson.rivals, ...lesson.run]) {
      assert.ok(x > bounds.x0 + 0.4 && x < bounds.x1 - 0.4 && y > bounds.y0 + 0.4 && y < bounds.y1 - 0.4, `${x},${y} is off the pitch`);
    }
  }
  const line = [[0, 0], [10, 0]];
  assert.deepEqual(partOf(line, 0.3).at(-1), [3, 0]);
  assert.deepEqual(partOf(line, 0), []);
});

test('under the opening line the match plays on its own, and scroll carries on from there', async () => {
  const { PLAYS_ON_ITS_OWN_UNTIL, playOn } = await import('../src/find-model.js');
  const window = { start: 1, freeze: 90, idle: 12 };
  assert.equal(findFrame(0, window).kf, 13);
  assert.equal(findFrame(PLAYS_ON_ITS_OWN_UNTIL, window).kf, 13, 'no jump when scroll takes over');
  assert.equal(findFrame(RISEN_AT, window).kf, 90);
  // real time at first, then it eases to a stop at the limit instead of halting mid-run
  assert.equal(playOn(0, 1, 3, 40), 3);
  assert.ok(playOn(39, 1, 3, 40) - 39 < 1, 'slows down near the end');
  let idle = 0;
  for (let i = 0; i < 600; i += 1) idle = playOn(idle, 1 / 30, 3, 40);
  assert.equal(idle, 40);
});

test('for the next game the camera comes back down to match day, and only then', async () => {
  const { NEXT_GAME_AT } = await import('../src/find-model.js');
  const window = { start: 1, freeze: 90 };
  assert.equal(NEXT_GAME_AT, STEPS[5]);
  // choosing a player, your path and the one thing to try all happen from above
  for (const p of [RISEN_AT, STEPS[2], STEPS[3], STEPS[4], NEXT_GAME_AT]) assert.equal(findFrame(p, window).rise, 1, `overhead at ${p}`);
  // then down again, the cameras on, and what each camera films stays off this time
  const end = findFrame(1, window);
  assert.equal(end.rise, 0);
  assert.equal(end.lit, 1);
  assert.equal(end.cover, 0);
  // the next match only starts once the camera is most of the way down
  assert.ok(findFrame(NEXT_GAME_AT + 0.05, window).rise === 0 && findFrame(NEXT_GAME_AT + 0.02, window).pass === 0);
  assert.match(page, /data-in="0\.9"><i><\/i>Filming · next game/);
});
