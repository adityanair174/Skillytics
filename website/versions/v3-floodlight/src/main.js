import './styles/main.css';

import { siteData } from './modules/site-data.js';
import { PitchScene } from './modules/pitch.js';
import { mountTerritoryHero } from './modules/territory.js';
import { initGlass } from './modules/glass.js';
import { initReveals } from './modules/reveals.js';
import { initNav } from './modules/nav.js';
import { initScroll } from './modules/scroll.js';
import { initStory } from './modules/story.js';

function formatFrame(frame) {
  return `FRAME ${String(frame).padStart(4, '0')}`;
}

async function initHeroScene() {
  const canvas = document.querySelector('[data-hero-pitch]');
  if (!canvas) return;
  const scene = await mountTerritoryHero(canvas, '/data/territory_hero.json');
  if (scene) return;
  new PitchScene(canvas, siteData.timeline, { mode: 'trails' });
}

function initMatchScene() {
  const canvas = document.querySelector('[data-match-pitch]');
  if (!canvas) return;

  const readout = document.querySelector('[data-match-readout]');
  new PitchScene(canvas, siteData.timeline, {
    mode: 'trails',
    onFrame: (frame) => {
      if (readout) readout.textContent = formatFrame(frame.frame);
    },
  });
}

initStory();
initNav();
initGlass();
initReveals();
initScroll();
initHeroScene();
initMatchScene();
