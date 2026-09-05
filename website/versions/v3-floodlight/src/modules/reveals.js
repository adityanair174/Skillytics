// Scroll-driven entrances and count-up numbers.

function animateCount(el) {
  const target = Number(el.dataset.count);
  const decimals = Number(el.dataset.decimals ?? 0);
  const duration = 1400;
  const start = performance.now();

  const tick = (now) => {
    const t = Math.min((now - start) / duration, 1);
    const eased = 1 - Math.pow(1 - t, 3);
    const value = target * eased;
    el.textContent = value.toLocaleString('en-US', {
      minimumFractionDigits: decimals,
      maximumFractionDigits: decimals,
    });
    if (t < 1) requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

export function initReveals() {
  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  const revealables = document.querySelectorAll('[data-reveal]');
  if (reduced || !('IntersectionObserver' in window)) {
    revealables.forEach((el) => el.classList.add('is-in'));
  } else {
    const io = new IntersectionObserver(
      (entries) => {
        entries
          .filter((entry) => entry.isIntersecting)
          .forEach((entry, index) => {
            entry.target.style.setProperty('--reveal-delay', `${Math.min(index * 80, 400)}ms`);
            entry.target.classList.add('is-in');
            io.unobserve(entry.target);
          });
      },
      { threshold: 0.12, rootMargin: '0px 0px -8% 0px' },
    );
    revealables.forEach((el) => io.observe(el));
  }

  const counters = document.querySelectorAll('[data-count]');
  if (reduced || !('IntersectionObserver' in window)) {
    counters.forEach((el) => {
      const decimals = Number(el.dataset.decimals ?? 0);
      el.textContent = Number(el.dataset.count).toLocaleString('en-US', {
        minimumFractionDigits: decimals,
        maximumFractionDigits: decimals,
      });
    });
    return;
  }

  const countIo = new IntersectionObserver(
    (entries) => {
      entries
        .filter((entry) => entry.isIntersecting)
        .forEach((entry) => {
          animateCount(entry.target);
          countIo.unobserve(entry.target);
        });
    },
    { threshold: 0.4 },
  );
  counters.forEach((el) => countIo.observe(el));
}
