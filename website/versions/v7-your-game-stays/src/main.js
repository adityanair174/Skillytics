import './styles/main.css';
import { mountCard } from '../../../src/modules/card.js';
import { initEnquiry } from '../../../src/modules/enquiry.js';
import { mountEveryWeek } from '../../../src/modules/every-week.js';
import { mountMatch } from '../../../src/modules/match.js';
import { initNav } from '../../../src/modules/nav.js';
import { initNextStep } from '../../../src/modules/next-step.js';
import { watchScenes } from '../../../src/modules/scenes.js';
import { initStory } from '../../../src/modules/story.js';
import { TerritoryScene } from '../../../src/modules/territory.js';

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

const everyWeek = mountEveryWeek(document.querySelector('[data-every-week]'));
const match = mountMatch(document.querySelector('[data-real-match]'));
const card = mountCard(document.querySelector('[data-card-scene]'));
const scenes = [everyWeek, match, card];
initNextStep(document.querySelector('#next-step'), { motion: !reducedMotion.matches });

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
  everyWeek.setData(tracking);
  match.setData(tracking);
  if (portraitResult.status === 'fulfilled') card.setData(portraitResult.value, tracking);
});
