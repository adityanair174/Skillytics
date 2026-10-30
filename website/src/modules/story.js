import { clamp } from './timeline.js';

function initHeroThoughts() {
  const hero = document.querySelector('[data-hero-story]');
  const thoughts = document.querySelectorAll('[data-thought]');
  if (!hero || !thoughts.length) return;

  const stepReadout = hero.querySelector('[data-story-readout]');
  const totalSteps = thoughts.length;
  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const previousHidden = new WeakMap();
  let travel = 1;
  let previousStep = -1;
  let frame = null;

  const render = () => {
    frame = null;
    const progress = reduced ? 1 : clamp(-hero.getBoundingClientRect().top / travel);

    let activeIndex = 0;
    let strongest = 0;
    const finalEnd = Number(thoughts[totalSteps - 1].dataset.end ?? 1);
    const resolved = progress >= finalEnd;
    thoughts.forEach((thought, index) => {
      const start = Number(thought.dataset.start ?? 0);
      const end = Number(thought.dataset.end ?? 1);
      const fade = 0.06;
      const entering = clamp((progress - start) / fade);
      const leaving = clamp((end - progress) / fade);
      const strength = resolved && index === totalSteps - 1 ? 1 : Math.min(entering, leaving);
      const visibleStrength = strength < 0.18 ? 0 : strength;
      thought.style.setProperty('--thought-opacity', visibleStrength.toFixed(3));
      thought.style.setProperty('--thought-shift', `${((1 - visibleStrength) * 26).toFixed(1)}px`);
      thought.style.setProperty('--thought-scale', (0.98 + visibleStrength * 0.02).toFixed(3));
      thought.style.setProperty('--thought-blur', `${((1 - visibleStrength) * 5).toFixed(1)}px`);
      thought.classList.toggle('is-active', visibleStrength > 0.62);
      const hidden = visibleStrength < 0.22;
      if (previousHidden.get(thought) !== hidden) {
        thought.setAttribute('aria-hidden', hidden);
        previousHidden.set(thought, hidden);
      }
      if (visibleStrength > strongest) {
        strongest = visibleStrength;
        activeIndex = index;
      }
    });

    if (resolved) activeIndex = totalSteps - 1;
    if (stepReadout && previousStep !== activeIndex) {
      stepReadout.textContent = `${String(activeIndex + 1).padStart(2, '0')} / ${String(totalSteps).padStart(2, '0')}`;
      previousStep = activeIndex;
    }
    const progressBar = document.querySelector('.scroll-progress i');
    if (progressBar && window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      progressBar.style.transform = `scaleX(${progress})`;
    }
  };

  const requestRender = () => {
    if (frame !== null) return;
    frame = requestAnimationFrame(render);
  };

  const updateTravel = () => {
    travel = Math.max(hero.offsetHeight - window.innerHeight, 1);
  };
  window.addEventListener('scroll', requestRender, { passive: true });
  window.addEventListener('resize', () => {
    updateTravel();
    requestRender();
  }, { passive: true });
  updateTravel();
  render();
}

function initPointerGlow() {
  if (!window.matchMedia('(pointer: fine)').matches) return;
  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  if (reduced) return;

  let frame = null;
  let x = window.innerWidth / 2;
  let y = window.innerHeight / 2;
  window.addEventListener('pointermove', (event) => {
    x = event.clientX;
    y = event.clientY;
    if (frame !== null) return;
    frame = requestAnimationFrame(() => {
      frame = null;
      document.documentElement.style.setProperty('--pointer-x', `${x}px`);
      document.documentElement.style.setProperty('--pointer-y', `${y}px`);
    });
  });
}

function initMagneticButtons() {
  if (!window.matchMedia('(pointer: fine)').matches) return;
  if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;

  document.querySelectorAll('.button--magnetic').forEach((button) => {
    let frame = null;
    let rect = null;
    let x = 0;
    let y = 0;
    const render = () => {
      frame = null;
      if (!rect) return;
      button.style.transform = `translate(${(x * 7).toFixed(1)}px, ${(y * 5).toFixed(1)}px)`;
    };
    button.addEventListener('pointermove', (event) => {
      rect ??= button.getBoundingClientRect();
      x = clamp((event.clientX - rect.left) / rect.width - 0.5, -0.5, 0.5);
      y = clamp((event.clientY - rect.top) / rect.height - 0.5, -0.5, 0.5);
      if (frame === null) frame = requestAnimationFrame(render);
    });
    button.addEventListener('pointerleave', () => {
      if (frame !== null) cancelAnimationFrame(frame);
      frame = null;
      rect = null;
      button.style.transform = '';
    });
  });
}

export function initStory() {
  initHeroThoughts();
  initPointerGlow();
  initMagneticButtons();
}
