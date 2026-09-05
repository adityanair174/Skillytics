// Scroll-scrubbed before/after calibration comparison.
// As the user scrolls through the evidence section, the clip-path on the
// "after" mask reveals left-to-right, and the bright axis line tracks with it.

import { gsap } from 'gsap';
import { ScrollTrigger } from 'gsap/ScrollTrigger';

export function initEvidence() {
  const stage = document.getElementById('evidence-stage');
  const mask = document.getElementById('ev-mask');
  const axis = document.getElementById('ev-axis');
  if (!stage || !mask) return;

  const state = { p: 0 };

  gsap.to(state, {
    p: 1,
    ease: 'none',
    scrollTrigger: {
      trigger: stage,
      start: 'top 72%',
      end: 'bottom 30%',
      scrub: 0.6,
      onUpdate: (self) => {
        const p = self.progress;
        // Clip-path inset from the right: reveals the "after" image.
        const rightInset = Math.max(0, 100 - p * 110);
        mask.style.clipPath = `inset(0 ${rightInset}% 0 0)`;
        if (axis) {
          const pct = Math.min(100, p * 110);
          axis.style.left = `${pct}%`;
          axis.style.opacity = p > 0.02 && p < 0.98 ? '1' : '0';
        }
      },
    },
  });
}
