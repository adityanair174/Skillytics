// Pinned, scroll-driven scenes. Each scene is a tall section with a sticky
// viewport; its progress (0..1) drives what's on screen. Without motion the
// sections sit in place, finished (see `.scenes-live` in main.css).

import { beatStrength, sceneProgress } from './timeline.js';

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
  if (!document.documentElement.classList.contains('scenes-live')) {
    scene.update(p);
    return;
  }
  const top = scene.el.getBoundingClientRect().top + window.scrollY;
  window.scrollTo({ top: top + (scene.el.offsetHeight - window.innerHeight) * p, behavior: 'smooth' });
}

// scenes: [{ el, update(p) }]. Only scenes on or near the screen are updated.
export function watchScenes(scenes) {
  let frame = null;
  const render = () => {
    frame = null;
    const viewport = window.innerHeight;
    for (const scene of scenes) {
      const rect = scene.el.getBoundingClientRect();
      if (rect.bottom < -viewport || rect.top > viewport * 2) continue;
      scene.update(sceneProgress(rect.top, rect.height, viewport));
    }
  };
  const request = () => {
    if (frame === null) frame = requestAnimationFrame(render);
  };
  window.addEventListener('scroll', request, { passive: true });
  window.addEventListener('resize', request, { passive: true });
  render();
  return request;
}
