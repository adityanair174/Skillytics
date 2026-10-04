import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import test from 'node:test';

const read = (path) => readFileSync(new URL(path, import.meta.url), 'utf8');
const page = read('../index.html');
const privacy = read('../privacy.html');
const css = read('../src/styles/main.css');
const script = read('../src/main.js');

test('one primary action, in the same words everywhere', () => {
  assert.equal(page.match(/>Join the early pilot <span>↗<\/span>/g)?.length, 3, 'nav, hero and closing invitation');
  assert.doesNotMatch(page, /Be part of the beginning/);
  assert.equal(page.match(/data-open-access/g)?.length, 3);
});

test('the first screen says plainly what Skillytics is', () => {
  const hero = page.slice(page.indexOf('data-hero-story'), page.indexOf('</section>'));
  assert.match(hero, /Camera-based match analysis for everyday 5-, 6- and 7-a-side football\./);
  assert.match(page, /<meta name="description" content="Camera-based match analysis/);
});

test('the real footage comes straight after the opening belief', () => {
  const at = (id) => page.indexOf(`id="${id}"`);
  assert.ok(at('belief') < at('reveal') && at('reveal') < at('the-game') && at('the-game') < at('identity'));
});

test('illustrative and generated things say so, at a size people can read', () => {
  for (const label of ['AI-generated campaign image', 'Illustrative player & metrics · AI-generated image', 'Calibration validation is in progress', 'Illustrative progression, not a measured player result', 'discovery features are not live']) {
    assert.ok(page.includes(label), `missing honesty label: ${label}`);
  }
  // the selectors that carry those labels, desktop and phone
  for (const selector of ['.image-caption', '.card-caption', '.compare-control p', '.journey-controls > .fineprint', '.recognition-list small']) {
    const sizes = [...css.matchAll(new RegExp(`${selector.replace(/[.>]/g, (c) => `\\${c}`)}\\s*\\{[^}]*?font(?:-size)?:\\s*(?:\\d{3}\\s+)?([\\d.]+)px`, 'g'))].map((m) => Number(m[1]));
    assert.ok(sizes.length > 0, `no size found for ${selector}`);
    sizes.forEach((px) => assert.ok(px >= 12, `${selector} is ${px}px`));
  }
});

test('no text is set below 8px anywhere', () => {
  const sizes = [...css.matchAll(/font(?:-size)?:\s*(?:\d{3}\s+)?([\d.]+)(px|rem)/g)].map((m) => Number(m[1]) * (m[2] === 'rem' ? 16 : 1));
  sizes.forEach((px) => assert.ok(px >= 8, `found ${px}px`));
});

test('a line break that phones hide never glues two words together', () => {
  assert.doesNotMatch(page, /[^\s>]<br \/>[A-Za-z]/);
});

test('it can be shared and found', () => {
  assert.match(page, /<link rel="canonical" href="https:\/\/skillytics\.pro\/" \/>/);
  assert.match(page, /<meta property="og:image" content="https:\/\/skillytics\.pro\/og-image\.png" \/>/);
  assert.match(page, /<meta name="twitter:card" content="summary_large_image" \/>/);
  assert.ok(existsSync(new URL('../public/og-image.png', import.meta.url)));
  assert.match(read('../public/robots.txt'), /Sitemap: https:\/\/skillytics\.pro\/sitemap\.xml/);
  assert.match(read('../public/sitemap.xml'), /https:\/\/skillytics\.pro\/privacy/);
});

test('the app sign-in page has a hosted logo to point at', () => {
  assert.ok(existsSync(new URL('../public/brand/skillytics-mark.png', import.meta.url)));
  assert.match(read('../public/brand/skillytics-mark.svg'), /fill="#cbfa73"/);
});

test('the privacy page is linked and gives the same contact as the enquiry', () => {
  assert.match(page, /<a href="\/privacy">Privacy<\/a>/);
  const contact = script.match(/const CONTACT_EMAIL = "([^"]+)"/)[1];
  assert.ok(page.includes(`mailto:${contact}`));
  assert.ok(privacy.includes(`mailto:${contact}`));
});

test('the enquiry works without an email app', () => {
  assert.match(script, /Copy the address/);
  assert.match(script, /Copy the message/);
  assert.match(page, /No email app\? You can copy the message instead\./);
});

test('the concept player is Aditya, number 7', () => {
  assert.match(page, /aria-label="Illustrative player card for Aditya, number 7"/);
  assert.match(page, /<span class="card-name">Aditya · No\. 7<\/span>/);
});
