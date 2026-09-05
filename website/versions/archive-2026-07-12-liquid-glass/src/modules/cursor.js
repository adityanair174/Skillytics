// Custom cursor with hover-state reactivity.

import { gsap } from 'gsap';

export function initCursor() {
  if (window.matchMedia('(hover: none)').matches) return;

  const cursor = document.querySelector('.cursor');
  const ring = cursor.querySelector('.cursor-ring');
  const label = cursor.querySelector('.cursor-label');
  if (!cursor) return;

  const pos = { x: window.innerWidth / 2, y: window.innerHeight / 2 };
  const ringPos = { x: pos.x, y: pos.y };

  gsap.set(cursor, { x: pos.x, y: pos.y });
  gsap.set(ring, { x: 0, y: 0 });

  window.addEventListener('pointermove', (e) => {
    pos.x = e.clientX;
    pos.y = e.clientY;
    gsap.to(cursor, { x: pos.x, y: pos.y, duration: 0.12, ease: 'power2.out' });
  });

  // Ring lags slightly.
  gsap.ticker.add(() => {
    ringPos.x += (pos.x - ringPos.x) * 0.16;
    ringPos.y += (pos.y - ringPos.y) * 0.16;
    gsap.set(ring, {
      x: ringPos.x - pos.x,
      y: ringPos.y - pos.y,
    });
  });

  // Hover states.
  document.querySelectorAll('[data-cursor]').forEach((el) => {
    const state = el.dataset.cursor;
    const text = el.dataset.cursorLabel || 'VIEW';

    el.addEventListener('pointerenter', () => {
      cursor.classList.add(`is-${state}`);
      if (state === 'explore' && label) label.textContent = text;
    });
    el.addEventListener('pointerleave', () => {
      cursor.classList.remove(`is-${state}`);
    });
  });

  document.addEventListener('pointerleave', () => cursor.classList.add('is-hidden'));
  document.addEventListener('pointerenter', () => cursor.classList.remove('is-hidden'));
}
