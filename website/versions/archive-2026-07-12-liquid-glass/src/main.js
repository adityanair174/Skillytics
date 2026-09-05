import './styles/main.css';

document.documentElement.classList.add('has-js');

const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const hasFinePointer = window.matchMedia('(hover: hover) and (pointer: fine)').matches;

function initHeader() {
  const header = document.querySelector('[data-site-header]');
  const navShell = header?.querySelector('.nav-shell');
  const menuToggle = document.querySelector('[data-menu-toggle]');
  const navLinks = document.querySelector('[data-nav-links]');

  if (!header) return;

  const updateHeader = () => {
    header.classList.toggle('is-scrolled', window.scrollY > 24);
  };

  const setMenu = (open) => {
    if (!menuToggle || !navShell) return;
    navShell.classList.toggle('is-menu-open', open);
    menuToggle.setAttribute('aria-expanded', String(open));
    menuToggle.setAttribute('aria-label', open ? 'Close navigation' : 'Open navigation');
    document.body.classList.toggle('menu-open', open);
  };

  updateHeader();
  window.addEventListener('scroll', updateHeader, { passive: true });

  menuToggle?.addEventListener('click', () => {
    setMenu(menuToggle.getAttribute('aria-expanded') !== 'true');
  });

  navLinks?.querySelectorAll('a').forEach((link) => {
    link.addEventListener('click', () => setMenu(false));
  });

  document.addEventListener('keydown', (event) => {
    if (event.key !== 'Escape' || !navShell?.classList.contains('is-menu-open')) return;
    setMenu(false);
    menuToggle?.focus();
  });

  document.addEventListener('click', (event) => {
    if (!navShell?.classList.contains('is-menu-open')) return;
    if (!navShell.contains(event.target)) setMenu(false);
  });

  window.addEventListener('resize', () => {
    if (window.innerWidth > 760) setMenu(false);
  });
}

function initGlassLight() {
  if (!hasFinePointer || reduceMotion) return;

  document.querySelectorAll('[data-glass]').forEach((panel) => {
    panel.addEventListener('pointermove', (event) => {
      const bounds = panel.getBoundingClientRect();
      panel.style.setProperty('--glass-x', `${event.clientX - bounds.left}px`);
      panel.style.setProperty('--glass-y', `${event.clientY - bounds.top}px`);
    });

    panel.addEventListener('pointerleave', () => {
      panel.style.setProperty('--glass-x', '50%');
      panel.style.setProperty('--glass-y', '20%');
    });
  });
}

function initHeroParallax() {
  const hero = document.querySelector('.hero');
  if (!hero || !hasFinePointer || reduceMotion) return;

  hero.addEventListener('pointermove', (event) => {
    const x = (event.clientX / window.innerWidth - 0.5) * -18;
    const y = (event.clientY / window.innerHeight - 0.5) * -12;
    hero.style.setProperty('--hero-x', `${x.toFixed(2)}px`);
    hero.style.setProperty('--hero-y', `${y.toFixed(2)}px`);
  });

  hero.addEventListener('pointerleave', () => {
    hero.style.setProperty('--hero-x', '0px');
    hero.style.setProperty('--hero-y', '0px');
  });
}

function initViewSwitcher() {
  const buttons = [...document.querySelectorAll('[data-view-button]')];
  const panels = [...document.querySelectorAll('[data-view-panel]')];

  if (!buttons.length || !panels.length) return;

  const showView = (view) => {
    document.querySelector('.console-viewport')?.classList.toggle('is-map', view === 'map');

    buttons.forEach((button) => {
      const active = button.dataset.viewButton === view;
      button.classList.toggle('is-active', active);
      button.setAttribute('aria-selected', String(active));
      button.tabIndex = active ? 0 : -1;
    });

    panels.forEach((panel) => {
      const active = panel.dataset.viewPanel === view;
      panel.hidden = !active;
      panel.classList.toggle('is-active', active);
      panel.setAttribute('aria-hidden', String(!active));
    });
  };

  buttons.forEach((button, index) => {
    button.addEventListener('click', () => showView(button.dataset.viewButton));
    button.addEventListener('keydown', (event) => {
      if (!['ArrowLeft', 'ArrowRight'].includes(event.key)) return;
      event.preventDefault();
      const direction = event.key === 'ArrowRight' ? 1 : -1;
      const nextIndex = (index + direction + buttons.length) % buttons.length;
      showView(buttons[nextIndex].dataset.viewButton);
      buttons[nextIndex].focus();
    });
  });
}

function initAuditSwitcher() {
  const buttons = [...document.querySelectorAll('[data-audit-button]')];
  const panels = [...document.querySelectorAll('[data-audit-panel]')];

  if (!buttons.length || !panels.length) return;

  const showAudit = (view) => {
    document.querySelector('.audit-viewport')?.classList.toggle('is-map', view === 'map');

    buttons.forEach((button) => {
      const active = button.dataset.auditButton === view;
      button.classList.toggle('is-active', active);
      button.setAttribute('aria-selected', String(active));
      button.tabIndex = active ? 0 : -1;
    });

    panels.forEach((panel) => {
      const active = panel.dataset.auditPanel === view;
      panel.hidden = !active;
      panel.classList.toggle('is-active', active);
      panel.setAttribute('aria-hidden', String(!active));
    });
  };

  buttons.forEach((button, index) => {
    button.addEventListener('click', () => showAudit(button.dataset.auditButton));
    button.addEventListener('keydown', (event) => {
      if (!['ArrowLeft', 'ArrowRight'].includes(event.key)) return;
      event.preventDefault();
      const direction = event.key === 'ArrowRight' ? 1 : -1;
      const nextIndex = (index + direction + buttons.length) % buttons.length;
      showAudit(buttons[nextIndex].dataset.auditButton);
      buttons[nextIndex].focus();
    });
  });
}

function initReveals() {
  const items = [...document.querySelectorAll('[data-reveal]')];
  if (!items.length) return;

  if (reduceMotion || !('IntersectionObserver' in window)) {
    items.forEach((item) => item.classList.add('is-visible'));
    return;
  }

  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        entry.target.classList.add('is-visible');
        observer.unobserve(entry.target);
      });
    },
    { rootMargin: '0px 0px -10% 0px', threshold: 0.12 },
  );

  items.forEach((item) => observer.observe(item));
}

function formatCount(value, decimals) {
  if (decimals > 0) return value.toFixed(decimals);
  return Math.round(value).toLocaleString('en-US');
}

function initCounters() {
  const counters = [...document.querySelectorAll('[data-count]')];
  if (!counters.length) return;

  const runCounter = (counter) => {
    if (counter.dataset.counted === 'true') return;
    counter.dataset.counted = 'true';

    const targetString = counter.dataset.count || '0';
    const target = Number(targetString);
    const decimals = targetString.includes('.') ? targetString.split('.')[1].length : 0;
    const suffix = counter.dataset.suffix || '';

    if (reduceMotion || !Number.isFinite(target)) {
      counter.textContent = `${formatCount(target, decimals)}${suffix}`;
      return;
    }

    const duration = 1100;
    const start = performance.now();

    const tick = (now) => {
      const elapsed = Math.min((now - start) / duration, 1);
      const eased = 1 - (1 - elapsed) ** 4;
      counter.textContent = `${formatCount(target * eased, decimals)}${suffix}`;
      if (elapsed < 1) requestAnimationFrame(tick);
    };

    requestAnimationFrame(tick);
  };

  if (!('IntersectionObserver' in window)) {
    counters.forEach(runCounter);
    return;
  }

  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        runCounter(entry.target);
        observer.unobserve(entry.target);
      });
    },
    { threshold: 0.5 },
  );

  counters.forEach((counter) => observer.observe(counter));
}

function initFooter() {
  const year = String(new Date().getFullYear());
  document.querySelectorAll('[data-current-year]').forEach((element) => {
    element.textContent = year;
  });
}

initHeader();
initGlassLight();
initHeroParallax();
initViewSwitcher();
initAuditSwitcher();
initReveals();
initCounters();
initFooter();
