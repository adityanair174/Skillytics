import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

const page = readFileSync(new URL('../index.html', import.meta.url), 'utf8');
const hero = page.slice(page.indexOf('data-hero-story'), page.indexOf('</section>'));

test('the hero connects past potential to the game still ahead', () => {
  const beats = [
    'You still<br />wonder.',
    'How good<br />could you have been?',
    'But you’re<br />still playing.',
    'How good can<br /><em>you still become?</em>',
  ];

  const flat = hero.replace(/\s*<br \/>/g, '<br />');
  beats.forEach((beat) => assert.ok(flat.includes(beat), `missing hero beat: ${beat}`));
});
