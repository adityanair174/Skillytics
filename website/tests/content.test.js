import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

const page = readFileSync(new URL('../index.html', import.meta.url), 'utf8');
const hero = page.slice(page.indexOf('data-hero-story'), page.indexOf('</section>'));

test('the hero uses the requested five-part story', () => {
  const beats = [
    'You still<br />think about it.',
    '<strong>How good<br />could you have been?</strong>',
    "But the game<br />isn't over.",
    "So, stop wondering<br />about who you<br />could've been",
    '<strong>Find out how good<br />you can become.</strong>',
  ];

  const flat = hero.replace(/\s*<br \/>/g, '<br />');
  beats.forEach((beat) => assert.ok(flat.includes(beat), `missing hero beat: ${beat}`));
});
