// "Find yourself in the game": the production homepage.
import './styles/main.css';
import './styles/v8.css';
import './styles/microinteractions.css';
import { initKicks } from './modules/microinteractions.js';
import { mountCard } from './modules/card.js';
import { initEnquiry } from './modules/enquiry.js';
import { initNav } from './modules/nav.js';
import { watchScenes } from './modules/scenes.js';
import { initStory } from './modules/story.js';
import { TerritoryScene } from './modules/territory.js';
import { V8_CARD_STAGES } from './card-stages.js';
import { mountFind } from './find.js';
import { mountFootballIntro } from './modules/football-intro.js';
import { mountMemoryField } from './memory-field.js';
import { mountSurfaces } from './surfaces.js';
import { mountFindGlow } from './find-glow.js';
import { addRunEntries, mountRunStudio } from './run-studio.js';
import './styles/run.css';

mountFootballIntro();

const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
const hero = document.querySelector('[data-hero-story]');

if (!reducedMotion.matches) {
  initStory();
  requestAnimationFrame(() => hero?.classList.add('story-ready'));
} else {
  const thoughts = document.querySelectorAll('[data-thought]');
  thoughts.forEach((thought, index) => thought.setAttribute('aria-hidden', String(index !== thoughts.length - 1)));
}

initNav();
initKicks();
initEnquiry();

if ('IntersectionObserver' in window) {
  const reveals = new IntersectionObserver((entries) => {
    entries.forEach((entry) => {
      if (!entry.isIntersecting) return;
      entry.target.classList.add('is-visible');
      reveals.unobserve(entry.target);
    });
  }, { threshold: 0.08 });
  document.querySelectorAll('[data-reveal]').forEach((element) => reveals.observe(element));
  document.documentElement.classList.add('js-ready');
}

const progress = document.querySelector('.scroll-progress i');
let progressFrame = null;
let scrollable = 1;
function updateProgress() {
  if (progressFrame !== null) return;
  progressFrame = requestAnimationFrame(() => {
    progressFrame = null;
    const value = scrollable > 0 ? Math.min(1, Math.max(0, window.scrollY / scrollable)) : 0;
    progress.style.transform = `scaleX(${value})`;
  });
}
function measureProgress() {
  scrollable = document.documentElement.scrollHeight - window.innerHeight;
  updateProgress();
}
window.addEventListener('scroll', updateProgress, { passive: true });
window.addEventListener('resize', measureProgress, { passive: true });
if ('ResizeObserver' in window) new ResizeObserver(measureProgress).observe(document.body);
measureProgress();

const find = mountFind(document.querySelector('[data-find]'));
// Steps 04–06 are lit by a shader over the drawing: your heat, the open space, the run.
find.setGlow(mountFindGlow(document.querySelector('[data-find]')));
// The card holds the screen while scroll turns one match into a long-term record: its
// picture is a contour model of the real zones that grows a plate at a time.
const card = mountCard(document.querySelector('[data-card-scene]'), V8_CARD_STAGES, { relief: true });
const scenes = [find, card];

// The card's surface has a chalk centre circle: keep it centred on the card at any size.
const cardStage = document.querySelector('.card-v8__sticky');
const cardWrap = document.querySelector('#card .pc-wrap');
if (cardStage && cardWrap && 'ResizeObserver' in window) {
  new ResizeObserver(() => {
    const stage = cardStage.getBoundingClientRect();
    const card = cardWrap.getBoundingClientRect();
    cardStage.style.setProperty('--spot-x', `${(card.left + card.width / 2 - stage.left).toFixed(1)}px`);
    cardStage.style.setProperty('--spot-y', `${(card.top + card.height / 2 - stage.top).toFixed(1)}px`);
  }).observe(cardStage);
}

if (reducedMotion.matches) {
  scenes.forEach((scene) => scene.update(1));
} else {
  document.documentElement.classList.add('scenes-live');
  watchScenes(scenes);
}

// Night mist behind the pitch story, foil on the card, a contour map under the invitation.
mountSurfaces();

// Pick a player: a real run from the match becomes the visitor's first card.
const runStudio = mountRunStudio();
addRunEntries(runStudio);

const heroCanvas = document.querySelector('[data-hero-pitch]');

Promise.allSettled([
  fetch('/data/territory_hero.json').then((response) => {
    if (!response.ok) throw new Error('Tracking data unavailable');
    return response.json();
  }),
  fetch('/data/player_portrait.json').then((response) => {
    if (!response.ok) throw new Error('Portrait data unavailable');
    return response.json();
  }),
]).then(([trackingResult, portraitResult]) => {
  if (trackingResult.status !== 'fulfilled') return;
  const tracking = trackingResult.value;
  if (heroCanvas && tracking?.meta?.n_kf) {
    // The shader hero where the browser can run it; the 2D drawing everywhere else.
    if (!mountMemoryField(heroCanvas, tracking)) {
      new TerritoryScene(document.querySelector('[data-hero-pitch]'), tracking);
    }
  }
  find.setData(tracking);
  runStudio?.setData(tracking);
  if (portraitResult.status === 'fulfilled') card.setData(portraitResult.value, tracking);
});
