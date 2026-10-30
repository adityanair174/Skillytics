// Pinned, scroll-driven scenes. Each scene is a tall section with a sticky
// viewport; its progress (0..1) drives what's on screen. Without motion the
// sections sit in place, finished (see `.scenes-live` in main.css).

import { beatStrength, sceneProgress, viewProgress } from './timeline.js';

// Fade [data-beat] elements in and out by progress: data-in, data-out, data-fade.
export function applyBeats(elements, p) {
  for (const element of elements) {
    const start = Number(element.dataset.in ?? 0);
    const end = element.dataset.out === undefined ? Infinity : Number(element.dataset.out);
    const strength = beatStrength(p, start, end, Number(element.dataset.fade ?? 0.05));
    element.style.setProperty('--beat', strength.toFixed(3));
  }
}

// Show one of `count` stages. A scroll-driven scene is driven by where the page
// is, so go there (setting the stage directly would undo itself on the next
// scroll); a scene that sits still is simply set.
export function goToStage(scene, stage, count) {
  const p = (stage + 0.5) / count;
  if (scene.mode === 'view' || !document.documentElement.classList.contains('scenes-live')) {
    scene.update(p);
    return;
  }
  const top = scene.el.getBoundingClientRect().top + window.scrollY;
  window.scrollTo({ top: top + (scene.el.offsetHeight - window.innerHeight) * p, behavior: 'smooth' });
}

// scenes: [{ el, update(p), mode? }]. Only scenes on or near the screen are updated. A
// pinned scene's progress runs while it holds the screen; mode 'view' is for a section
// that scrolls normally, and runs while it passes through the screen.
// Where each scene sits is measured once (and again when the page changes size), so a
// scroll frame reads nothing from the layout: on phones that keeps scrolling smooth.
export function watchScenes(scenes) {
  let frame = null;
  let geometry = [];
  const measure = () => {
    geometry = scenes.map(({ el }) => {
      const rect = el.getBoundingClientRect();
      return { top: rect.top + window.scrollY, height: rect.height };
    });
  };
  const render = () => {
    frame = null;
    const viewport = window.innerHeight;
    const scrolled = window.scrollY;
    scenes.forEach((scene, index) => {
      const { top, height } = geometry[index];
      const fromTop = top - scrolled;
      if (fromTop + height < -viewport || fromTop > viewport * 2) return;
      scene.update(scene.mode === 'view' ? viewProgress(fromTop, height, viewport) : sceneProgress(fromTop, height, viewport));
    });
  };
  const request = () => {
    if (frame === null) frame = requestAnimationFrame(render);
  };
  const remeasure = () => {
    measure();
    request();
  };
  window.addEventListener('scroll', request, { passive: true });
  window.addEventListener('resize', remeasure, { passive: true });
  // the page grows as fonts and match data arrive
  if ('ResizeObserver' in window) new ResizeObserver(remeasure).observe(document.body);
  measure();
  render();
  return request;
}
