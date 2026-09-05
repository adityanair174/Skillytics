// Horizontal pinned scroll pipeline.
// The .pipeline-stages element is translated on X as the user scrolls through
// the pinned .pipeline-track. Progress bar + index update with the scrub.

import { gsap } from 'gsap';
import { ScrollTrigger } from 'gsap/ScrollTrigger';

export function initPipeline() {
  const track = document.getElementById('pipeline-track');
  const stages = document.getElementById('pipeline-stages');
  if (!track || !stages) return;

  const stageEls = stages.querySelectorAll('.stage');
  const progressEl = document.getElementById('pipeline-progress');
  const idxEl = document.getElementById('pipeline-idx');

  // Horizontal distance to travel = total stages width - viewport width.
  const calcDistance = () => stages.scrollWidth - window.innerWidth;

  let distance = calcDistance();

  const tween = gsap.to(stages, {
    x: () => -calcDistance(),
    ease: 'none',
    scrollTrigger: {
      trigger: track,
      pin: true,
      start: 'top top',
      end: () => `+=${calcDistance()}`,
      scrub: 0.8,
      anticipatePin: 1,
      invalidateOnRefresh: true,
      onUpdate: (self) => {
        const p = self.progress;
        if (progressEl) progressEl.style.setProperty('--p', `${(p * 100).toFixed(1)}%`);
        const idx = Math.min(stageEls.length, Math.max(1, Math.ceil(p * stageEls.length)));
        if (idxEl) idxEl.textContent = String(idx).padStart(2, '0');

        // Active stage emphasis.
        stageEls.forEach((s, i) => {
          const isActive = i === idx - 1;
          s.classList.toggle('is-active', isActive);
        });
      },
    },
  });

  // Subtle zoom-in on the active stage visual as it approaches center.
  stageEls.forEach((stage) => {
    const visual = stage.querySelector('.stage-visual');
    if (!visual) return;
    gsap.fromTo(
      visual,
      { scale: 0.92, opacity: 0.6 },
      {
        scale: 1,
        opacity: 1,
        ease: 'none',
        scrollTrigger: {
          trigger: stage,
          containerAnimation: tween,
          start: 'left 70%',
          end: 'left 30%',
          scrub: true,
        },
      },
    );
  });

  return tween;
}
