// Scroll feel — Lenis inertia scrolling with scroll-driven choreography.
// Parallax, marquee skew and the progress line are all driven directly from
// Lenis scroll events (no ScrollTrigger): work happens only while scrolling,
// and the CSS keyframes on orbs/marquee track keep owning their own
// transforms — we only move the wrapper layers.

import Lenis from 'lenis';
import { gsap } from 'gsap';

export function initScroll() {
  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  if (reduced) return;

  const lenis = new Lenis({ lerp: 0.11 });
  gsap.ticker.add((time) => lenis.raf(time * 1000));
  gsap.ticker.lagSmoothing(0);

  // Anchor navigation inherits the same easing.
  document.querySelectorAll('a[href^="#"]').forEach((a) => {
    a.addEventListener('click', (event) => {
      const id = a.getAttribute('href');
      if (!id || id.length < 2) return;
      const target = document.querySelector(id);
      if (!target) return;
      event.preventDefault();
      lenis.scrollTo(target, { offset: -84, duration: 1.1 });
    });
  });

  const layers = [...document.querySelectorAll('[data-depth]')].map((el) => ({
    to: gsap.quickTo(el, 'y', { duration: 0.6, ease: 'power2.out' }),
    depth: Number(el.dataset.depth),
  }));
  const marquee = document.querySelector('.marquee');
  const skew = marquee
    ? gsap.quickTo(marquee, 'skewX', { duration: 0.45, ease: 'power2.out' })
    : null;
  const progress = document.querySelector('.scroll-progress i');

  lenis.on('scroll', ({ scroll, limit, velocity }) => {
    const p = limit ? scroll / limit : 0;
    for (const layer of layers) layer.to(layer.depth * p);
    if (skew) skew(gsap.utils.clamp(-7, 7, velocity * 0.5));
    if (progress) progress.style.transform = `scaleX(${p})`;
  });
}
