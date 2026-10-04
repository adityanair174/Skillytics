import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import test from 'node:test';

const read = (path) => readFileSync(new URL(path, import.meta.url), 'utf8');

test('the homepage tells its six moments in order, with honest labels', () => {
  assert.ok(existsSync(new URL('../index.html', import.meta.url)));
  const page = read('../index.html');

  const moments = ['top', 'every-week', 'real-match', 'next-step', 'your-card', 'early-access'];
  const positions = moments.map((id) => page.indexOf(`id="${id}"`));
  positions.forEach((position, index) => assert.ok(position >= 0, `missing ${moments[index]}`));
  for (let index = 1; index < positions.length; index += 1) {
    assert.ok(positions[index - 1] < positions[index], `${moments[index]} is out of order`);
  }

  assert.match(page, /Real tracking from a pilot match, shown as dots/);
  assert.match(page, /Illustrative example\. In the pilot, it comes from your own match\./);
  assert.match(page, /Illustrative card, drawn from a real pilot player’s movement\./);
  assert.match(page, /Still finding out\./);
  assert.match(page, /Aditya · No\. 7/);
  assert.doesNotMatch(page, /AI-generated|Development footage|\d+\.\d+\s*km/i);
  // the real replay doesn't draw the ball (its track is too noisy), so it never mentions one;
  // the illustrated next step can
  const replay = page.slice(page.indexOf('id="real-match"'), page.indexOf('</section>', page.indexOf('id="real-match"')));
  assert.doesNotMatch(replay, /\bball\b/i);
});

test('each moment is wired up, with privacy and the enquiry in reach', () => {
  const page = read('../index.html');
  const script = read('../src/main.js');

  for (const module of ['./modules/every-week.js', './modules/match.js', './modules/next-step.js', './modules/card.js', './modules/enquiry.js']) {
    assert.ok(script.includes(module), `main.js does not wire ${module}`);
  }
  assert.match(page, /data-save-card/);
  assert.match(page, /data-access-form/);
  assert.match(page, /href="\/privacy"/);
  assert.match(page, /<details>/);
});

test('the card earns its name at Match 12, not before', async () => {
  const { CARD_STAGES } = await import('../src/modules/card.js');
  assert.deepEqual(CARD_STAGES.map(({ match }) => match), [1, 5, 12, 20]);
  assert.deepEqual(CARD_STAGES.map(({ title }) => title), ['Still finding out.', 'Still finding out.', 'The box-to-box runner.', 'The box-to-box runner.']);
});

test('the next step plays a pass, a run into space and the ball back, and ends on "There."', () => {
  const page = read('../index.html');
  const step = page.slice(page.indexOf('id="next-step"'), page.indexOf('</section>', page.indexOf('id="next-step"')));
  for (const part of ['data-mini="see"', 'data-mini="try"', 'data-mini="there"', 'data-pass', 'data-run', 'data-return', '>There.</text>']) {
    assert.ok(step.includes(part), `missing ${part}`);
  }
  // the markup is the last frame, so it reads the same without motion
  assert.match(step, /data-replay-steps hidden/);
});

test('the pinned scenes stay short enough to reach the pilot', () => {
  const all = read('../src/styles/main.css');
  const css = all.slice(all.indexOf('Home page (V7)'));
  const heights = [...css.slice(0, css.indexOf('@media')).matchAll(/\.scenes-live \.[\w-]+ \{ height: (\d+)svh; \}/g)].map((match) => Number(match[1]));
  assert.equal(heights.length, 3, 'every week, the real match and the card');
  // the hero (200) plus these: the live page reaches its enquiry at about 9 screens
  assert.ok(heights.reduce((sum, height) => sum + height, 0) <= 830, `pinned scenes add up to ${heights.join(' + ')}svh`);
});

test('the card fills in: more rings and higher counts at every stage', async () => {
  const { CARD_STAGES } = await import('../src/modules/card.js');
  const { CONTOUR_LEVELS } = await import('../src/modules/contours.js');
  for (let index = 1; index < CARD_STAGES.length; index += 1) {
    assert.ok(CARD_STAGES[index].rings > CARD_STAGES[index - 1].rings);
    for (const key of ['matches', 'moments', 'milestones']) assert.ok(CARD_STAGES[index].stats[key] >= CARD_STAGES[index - 1].stats[key]);
  }
  assert.equal(CARD_STAGES.at(-1).rings, CONTOUR_LEVELS.length);
});

test('the FAQ says what is true today, as the privacy page does', () => {
  const page = read('../index.html');
  const faq = page.slice(page.indexOf('data-faq'), page.indexOf('</section>', page.indexOf('data-faq')));
  assert.match(faq, /invite-only pilot/);
  assert.match(faq, /href="https:\/\/app\.skillytics\.pro\/"/);
  assert.match(faq, /parent or guardian/);
  assert.match(faq, /href="\/privacy"/);
  assert.doesNotMatch(faq, /preparing an early pilot/);
});

test('a line break that phones hide never glues two words together', () => {
  assert.doesNotMatch(read('../index.html'), /[^\s>]<br \/>[A-Za-z]/);
});

test('the card shows the zones the player plays in, not their track, under a single 7', async () => {
  const card = read('../src/modules/card.js');
  assert.doesNotMatch(card, /trail|chaikin/);
  assert.match(read('../index.html'), /<span class="pc__number" aria-hidden="true">7<\/span>/);
  const { ringsAt } = await import('../src/modules/card.js');
  const { CONTOUR_LEVELS } = await import('../src/modules/contours.js');
  assert.equal(ringsAt(0), 1);
  assert.equal(ringsAt(1), CONTOUR_LEVELS.length);
  let previous = 0;
  for (let p = 0; p <= 1; p += 0.05) {
    assert.ok(ringsAt(p) >= previous, 'the zones only ever fill in as you scroll down');
    previous = ringsAt(p);
  }
});
