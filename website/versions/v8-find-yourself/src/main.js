// V8, "Find yourself in the game". It reuses the live page's styles and modules (hero,
// nav, card, enquiry, scroll scenes) and adds its own scene: find.js.
import '../../../src/styles/main.css';
import './styles/v8.css';
import { mountCard } from '../../../src/modules/card.js';
import { initEnquiry } from '../../../src/modules/enquiry.js';
import { initNav } from '../../../src/modules/nav.js';
import { watchScenes } from '../../../src/modules/scenes.js';
import { initStory } from '../../../src/modules/story.js';
import { TerritoryScene } from '../../../src/modules/territory.js';
import { V8_CARD_STAGES } from './card-stages.js';
import { mountFind } from './find.js';

const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
const hero = document.querySelector('[data-hero-story]');

if (!reducedMotion.matches) {
  initStory();
  requestAnimationFrame(() => hero?.classList.add('story-ready'));
} else {
  document.querySelectorAll('[data-thought]').forEach((thought, index) => thought.setAttribute('aria-hidden', String(index !== 3)));
}

initNav();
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
// The card holds the screen while scroll turns one match into a long-term record.
const card = mountCard(document.querySelector('[data-card-scene]'), V8_CARD_STAGES);
const scenes = [find, card];

if (reducedMotion.matches) {
  scenes.forEach((scene) => scene.update(1));
} else {
  document.documentElement.classList.add('scenes-live');
  watchScenes(scenes);
}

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
  if (heroCanvas && tracking?.meta?.n_kf) new TerritoryScene(heroCanvas, tracking);
  find.setData(tracking);
  if (portraitResult.status === 'fulfilled') card.setData(portraitResult.value, tracking);
});
