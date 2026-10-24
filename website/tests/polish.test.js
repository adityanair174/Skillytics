import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import test from 'node:test';

const read = (path) => readFileSync(new URL(path, import.meta.url), 'utf8');
const page = read('../index.html');
const privacy = read('../privacy.html');
const css = read('../src/styles/main.css');
const v8css = read('../src/styles/v8.css');
const script = read('../src/modules/enquiry.js');

test('one primary action, in the same words everywhere', () => {
  assert.equal(page.match(/Join the early pilot <span/g)?.length, 3, 'nav, hero and closing invitation');
  assert.doesNotMatch(page, /Be part of the beginning/);
  // menu, hero, closing invitation, and the header's Join once you're past the hero
  assert.equal(page.match(/data-open-access/g)?.length, 4);
});

test('search results and shared links say plainly what Skillytics is', () => {
  // the hero itself stays a question; the description carries the plain line
  assert.match(page, /<meta name="description" content="Camera-based match analysis for everyday 5-, 6- and 7-a-side football\./);
  assert.match(page, /<meta property="og:description" content="Camera-based match analysis for everyday 5-, 6- and 7-a-side football\./);
});

test('the real match comes straight after the opening, before anything illustrated', () => {
  const at = (id) => page.indexOf(`id="${id}"`);
  assert.ok(at('top') < at('find') && at('find') < at('card') && at('card') < at('early-access'));
});

test('the FAQ explains the real data and illustrated examples while the scene copy stays readable', () => {
  assert.match(page, /The players moving on the pitch, the path you see and the zones on the card come from a real pilot match\./);
  assert.match(page, /The drawing of the pitch and its cameras, the pass-and-run example and the card’s progression stages show how it works; they’re illustrations\./);
  assert.doesNotMatch(page, /AI-generated|Development footage/);
  assert.match(v8css, /\.find__steps small\s*{[^}]*font-size:\s*15px/s);
});

test('no text is set below 8px anywhere', () => {
  const sizes = [...`${css}\n${v8css}`.matchAll(/font(?:-size)?:\s*(?:\d{3}\s+)?([\d.]+)(px|rem)/g)].map((m) => Number(m[1]) * (m[2] === 'rem' ? 16 : 1));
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
  const contact = script.match(/const CONTACT_EMAIL = ['"]([^'"]+)['"]/)[1];
  assert.ok(page.includes(`mailto:${contact}`));
  assert.ok(privacy.includes(`mailto:${contact}`));
});

test('the enquiry works without an email app', () => {
  assert.match(script, /Copy the address/);
  assert.match(script, /Copy the message/);
  assert.match(page, /No email app\? You can copy the message instead\./);
});

test('the concept player is Aditya, number 7', () => {
  assert.match(page, /aria-label="Player progression card for Aditya, number 7"/);
  assert.match(page, /<span class="card-name">Aditya · No\. 7<\/span>/);
});

test('no character that an iPhone turns into an emoji', () => {
  // ↗ ↘ ✳ and friends show as coloured emoji on iOS; the page draws its arrows instead
  for (const [name, text] of [['index.html', page], ['privacy.html', privacy], ['enquiry.js', script]]) {
    assert.doesNotMatch(text, /[\u2194-\u2199\u2733\u2734\u2747]/u, `${name} has an emoji-prone character`);
  }
});

test('a first visit on a phone always shows the next thing to do', () => {
  // the hero says how to start, and steps aside once you have
  assert.match(page, /<p class="swipe-cue" aria-hidden="true">.*Swipe up to begin<\/p>/);
  assert.match(v8css, /\.has-scrolled \.swipe-cue\s*{[^}]*opacity:\s*0/);
  // the match story shows its six steps as a bar
  assert.match(page, /<div class="find__progress" aria-hidden="true">(<i><\/i>){6}<\/div>/);
  // past the hero, the header keeps the way in, as a proper tap target
  assert.match(page, /<a class="nav-join" href="#early-access" data-open-access>Join<span class="nav-join__more">&nbsp;the early pilot<\/span><\/a>/);
  assert.match(v8css, /\.past-hero \.nav-join\s*{[^}]*min-height:\s*44px/s);
  // while you choose, the players' rings pulse, and stop once someone is chosen
  assert.match(read('../src/find.js'), /chosen === null && progress >= STEPS\[2\] && progress < AUTO_PICK_AT/);
});
