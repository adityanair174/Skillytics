import './styles/main.css';

import { siteData } from './modules/site-data.js';
import { PitchScene } from './modules/pitch.js';
import { mountTerritoryHero } from './modules/territory.js';
import { initGlass } from './modules/glass.js';
import { initReveals } from './modules/reveals.js';
import { initNav } from './modules/nav.js';
import { initScroll } from './modules/scroll.js';
import { mountWorkrate } from './modules/workrate.js';

function formatFrame(frame) {
  return `FRAME ${String(frame).padStart(4, '0')}`;
}

function formatTerritory({ time, territoryA }) {
  const a = Math.round(territoryA * 100);
  const mm = Math.floor(time / 60);
  const ss = String(Math.floor(time % 60)).padStart(2, '0');
  return `TERRITORY ${a}–${100 - a} · ${mm}:${ss}`;
}

async function initHeroScene() {
  const canvas = document.querySelector('[data-hero-pitch]');
  if (!canvas) return;
  const readout = document.querySelector('[data-frame-readout]');
  const scene = await mountTerritoryHero(canvas, '/data/territory_hero.json', {
    onFrame: (frame) => {
      if (readout) readout.textContent = formatTerritory(frame);
    },
  });
  if (scene) return;
  // Fallback: synthetic replay if the exported portrait data is unavailable.
  new PitchScene(canvas, siteData.timeline, {
    mode: 'live',
    onFrame: (frame) => {
      if (readout) readout.textContent = formatFrame(frame.frame);
    },
  });
}

function initDemoScene() {
  const canvas = document.querySelector('[data-demo-pitch]');
  if (!canvas) return;

  const readout = document.querySelector('[data-demo-readout]');
  const scene = new PitchScene(canvas, siteData.timeline, {
    mode: 'live',
    onFrame: (frame) => {
      if (readout) readout.textContent = formatFrame(frame.frame);
    },
  });

  document.querySelectorAll('[data-mode-button]').forEach((button) => {
    button.addEventListener('click', () => {
      document.querySelectorAll('[data-mode-button]').forEach((other) => {
        const active = other === button;
        other.classList.toggle('is-active', active);
        other.setAttribute('aria-selected', String(active));
      });
      scene.setMode(button.dataset.modeButton);
    });
  });
}

function initLeaders() {
  const list = document.querySelector('[data-leaders]');
  if (!list) return;

  const players = siteData.topPlayers;
  const max = Math.max(...players.map((p) => p.distanceM));

  list.innerHTML = players
    .map(
      (p) => `
      <li data-team="${p.team}">
        <span class="leaders__avatar">${String(p.id).padStart(2, '0')}</span>
        <span class="leaders__body">
          <strong>Player ${p.id}</strong>
          <span class="leaders__bar"><i style="--w: ${((p.distanceM / max) * 100).toFixed(1)}%"></i></span>
        </span>
        <span class="leaders__value">${Math.round(p.distanceM)} m · ${p.passAccuracyPct.toFixed(0)}%</span>
      </li>`,
    )
    .join('');
}

function initProofTabs() {
  const buttons = document.querySelectorAll('[data-proof-button]');
  const panels = document.querySelectorAll('[data-proof-panel]');
  if (!buttons.length) return;

  buttons.forEach((button) => {
    button.addEventListener('click', () => {
      const view = button.dataset.proofButton;
      buttons.forEach((other) => {
        const active = other === button;
        other.classList.toggle('is-active', active);
        other.setAttribute('aria-selected', String(active));
      });
      panels.forEach((panel) => {
        const active = panel.dataset.proofPanel === view;
        panel.classList.toggle('is-active', active);
        panel.hidden = !active;
        const video = panel.querySelector('video');
        if (video) {
          if (active) video.play().catch(() => {});
          else video.pause();
        }
      });
    });
  });
}

async function initWorkrateCard() {
  const canvas = document.querySelector('[data-workrate]');
  if (!canvas) return;
  const ok = await mountWorkrate(canvas, '/data/player_portrait.json');
  const badge = document.querySelector('[data-workrate-badge]');
  if (ok && badge) badge.textContent = 'REAL DATA · 90S CLIP';
}

initNav();
initGlass();
initReveals();
initScroll();
initHeroScene();
initDemoScene();
initWorkrateCard();
initLeaders();
initProofTabs();
