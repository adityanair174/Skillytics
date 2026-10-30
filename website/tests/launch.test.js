import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

import site from '../vite.site.config.js';

const page = readFileSync(new URL('../index.html', import.meta.url), 'utf8');

test('the live build is the homepage and the privacy page, never the versions/ shelf', () => {
  assert.deepEqual(site.build.rollupOptions.input, [fileURLToPath(new URL('../index.html', import.meta.url)), fileURLToPath(new URL('../privacy.html', import.meta.url))]);
  assert.doesNotMatch(page, /href="\/versions\//);
});

test('players can reach the app sign-in from the header and the footer', () => {
  const nav = page.slice(page.indexOf('data-nav-links'), page.indexOf('</nav>', page.indexOf('data-nav-links')));
  const footer = page.slice(page.indexOf('<footer'), page.indexOf('</footer>'));
  // Sign-in remains available inside the responsive navigation.
  assert.match(nav, /<a href="https:\/\/app\.skillytics\.pro\/">[\s\S]*?Log in[\s\S]*?<\/a>/);
  assert.match(nav, /href="#early-access" data-open-access/);
  assert.match(footer, /href="https:\/\/app\.skillytics\.pro\/">Player log in/);
});
