// Liquid glass behaviors: refraction capability gate, pointer-tracked
// specular sheen, and a subtle 3D tilt for the hero console.

export function initGlass() {
  // SVG displacement inside backdrop-filter only renders on Chromium; other
  // engines keep the plain blur fallback.
  const supportsLens =
    (window.CSS &&
      (CSS.supports('backdrop-filter', 'url(#liquid-lens)') ||
        CSS.supports('-webkit-backdrop-filter', 'url(#liquid-lens)'))) ||
    false;
  const isChromium =
    navigator.userAgentData?.brands?.some((b) => /chromium/i.test(b.brand)) ??
    /chrome\//i.test(navigator.userAgent);
  if (supportsLens && isChromium) {
    document.documentElement.classList.add('lens-on');
  }

  const finePointer = window.matchMedia('(pointer: fine)').matches;
  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  if (!finePointer) return;

  // Specular sheen follows the pointer across each glass surface
  document.querySelectorAll('[data-glass]').forEach((el) => {
    el.addEventListener('pointermove', (event) => {
      const rect = el.getBoundingClientRect();
      el.style.setProperty('--mx', `${((event.clientX - rect.left) / rect.width) * 100}%`);
      el.style.setProperty('--my', `${((event.clientY - rect.top) / rect.height) * 100}%`);
    });
  });

  if (reduced) return;

  // Gentle tilt on featured panels
  document.querySelectorAll('[data-tilt]').forEach((el) => {
    let raf = null;
    el.addEventListener('pointermove', (event) => {
      if (raf !== null) return;
      raf = requestAnimationFrame(() => {
        raf = null;
        const rect = el.getBoundingClientRect();
        const dx = (event.clientX - rect.left) / rect.width - 0.5;
        const dy = (event.clientY - rect.top) / rect.height - 0.5;
        el.style.transform = `perspective(1100px) rotateX(${(-dy * 4).toFixed(2)}deg) rotateY(${(dx * 5).toFixed(2)}deg)`;
      });
    });
    el.addEventListener('pointerleave', () => {
      if (raf !== null) {
        cancelAnimationFrame(raf);
        raf = null;
      }
      el.style.transform = '';
    });
  });
}
