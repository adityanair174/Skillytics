// Reveal animations: fade-ins for [data-reveal], split-line ups for
// hero/manifesto titles, and the strike-through effect.

import { gsap } from 'gsap';
import { ScrollTrigger } from 'gsap/ScrollTrigger';

export function initReveals() {
  if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
    gsap.set('[data-reveal]', { opacity: 1, y: 0 });
    gsap.set('[data-split-line]', { y: '0%' });
    return;
  }

  // Generic fade-up reveals.
  gsap.utils.toArray('[data-reveal]').forEach((el) => {
    gsap.fromTo(
      el,
      { opacity: 0, y: 24 },
      {
        opacity: 1,
        y: 0,
        duration: 0.9,
        ease: 'power3.out',
        scrollTrigger: {
          trigger: el,
          start: 'top 88%',
          once: true,
        },
      },
    );
  });

  // Split-line reveals: hero, manifesto, and any [data-split-line].
  gsap.utils.toArray('[data-split-line]').forEach((el, i) => {
    gsap.fromTo(
      el,
      { y: '110%' },
      {
        y: '0%',
        duration: 1.05,
        ease: 'expo.out',
        delay: Math.min(i * 0.05, 0.3),
        scrollTrigger: {
          trigger: el.closest('.line') || el,
          start: 'top 85%',
          once: true,
        },
      },
    );
  });

  // Strike-through on the "vibes" word when in view.
  gsap.utils.toArray('.strike').forEach((el) => {
    ScrollTrigger.create({
      trigger: el,
      start: 'top 72%',
      once: true,
      onEnter: () => el.classList.add('is-struck'),
    });
  });
}

// Count-up for any element with [data-count].
export function initCountUps(ctx = document) {
  ctx.querySelectorAll('[data-count]').forEach((el) => {
    const target = parseFloat(el.textContent) || parseFloat(el.dataset.to) || 0;
    const decimals = parseInt(el.dataset.decimals || '0', 10);
    const suffix = el.dataset.suffix || '';
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      el.textContent = `${decimals === 0 ? Math.floor(target) : target.toFixed(decimals)}${suffix}`;
      return;
    }
    const obj = { n: 0 };
    gsap.to(obj, {
      n: target,
      duration: 1.8,
      ease: 'power2.out',
      scrollTrigger: {
        trigger: el,
        start: 'top 88%',
        once: true,
      },
      onUpdate() {
        const v = decimals === 0 ? Math.floor(obj.n) : obj.n.toFixed(decimals);
        el.textContent = `${v}${suffix}`;
      },
    });
  });
}

// Header scroll state + magnetic buttons.
export function initChrome() {
  const header = document.querySelector('.header');
  ScrollTrigger.create({
    start: 'top top-=24',
    end: 99999,
    onUpdate: (self) => {
      header?.classList.toggle('is-scrolled', self.scroll() > 24);
    },
  });

  // Magnetic effect on primary buttons.
  document.querySelectorAll('.btn').forEach((btn) => {
    const strength = 0.22;
    btn.addEventListener('pointermove', (e) => {
      const rect = btn.getBoundingClientRect();
      const dx = e.clientX - rect.left - rect.width / 2;
      const dy = e.clientY - rect.top - rect.height / 2;
      gsap.to(btn, { x: dx * strength, y: dy * strength, duration: 0.3, ease: 'power2.out' });
    });
    btn.addEventListener('pointerleave', () => {
      gsap.to(btn, { x: 0, y: 0, duration: 0.5, ease: 'elastic.out(1, 0.5)' });
    });
  });
}
