import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

const page = readFileSync(new URL('../index.html', import.meta.url), 'utf8');
const hero = page.slice(page.indexOf('data-hero-story'), page.indexOf('</section>'));

test('the hero keeps its story wording, from V4 to V7', () => {
  const beats = [
    'You still<br />think about it.',
    'How good<br />could I have been?',
    'Maybe that’s<br />the wrong question.',
    'How good can<br /><em>you still become?</em>',
  ];

  const flat = hero.replace(/\s*<br \/>/g, '<br />');
  beats.forEach((beat) => assert.ok(flat.includes(beat), `missing hero beat: ${beat}`));
});
