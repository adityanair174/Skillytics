import './styles/main.css';

document.documentElement.classList.add('js');

const evidenceContent = {
  physical: {
    label: 'physical match frame',
    title: 'The footage keeps the context.',
    copy: 'See the moment as it happened: the pressure around you, the space your teammate made, and the small human details a clean number cannot hold by itself.',
  },
  digital: {
    label: 'digital field record',
    title: 'The map makes your movement easier to question.',
    copy: 'Pull back from the noise. See the spaces you kept returning to, the runs that changed shape, and the moments worth watching again.',
  },
};

function initNavigation() {
  const header = document.querySelector('[data-site-header]');
  const toggle = document.querySelector('[data-menu-toggle]');
  const links = document.querySelector('[data-nav-links]');
  if (!header || !toggle || !links) return;

  const close = () => {
    header.classList.remove('is-open');
    toggle.setAttribute('aria-expanded', 'false');
    toggle.setAttribute('aria-label', 'Open navigation');
  };

  toggle.addEventListener('click', () => {
    const isOpen = header.classList.toggle('is-open');
    toggle.setAttribute('aria-expanded', String(isOpen));
    toggle.setAttribute('aria-label', isOpen ? 'Close navigation' : 'Open navigation');
  });

  links.querySelectorAll('a').forEach((link) => link.addEventListener('click', close));
  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape') close();
  });
}

function initEvidenceToggle() {
  const evidence = document.querySelector('[data-evidence]');
  if (!evidence) return;

  const buttons = [...evidence.querySelectorAll('[data-evidence-button]')];
  const label = evidence.querySelector('[data-evidence-label]');
  const title = evidence.querySelector('[data-evidence-title]');
  const copy = evidence.querySelector('[data-evidence-copy]');
  if (!buttons.length || !label || !title || !copy) return;

  const selectView = (mode, shouldFocus = false) => {
    const content = evidenceContent[mode];
    if (!content) return;

    evidence.dataset.mode = mode;
    buttons.forEach((button) => {
      const isActive = button.dataset.evidenceButton === mode;
      button.classList.toggle('is-active', isActive);
      button.setAttribute('aria-selected', String(isActive));
    });
    label.textContent = content.label;
    title.textContent = content.title;
    copy.textContent = content.copy;

    if (shouldFocus) {
      const stage = document.querySelector('#evidence-stage');
      stage?.focus({ preventScroll: true });
    }
  };

  buttons.forEach((button, index) => {
    button.addEventListener('click', () => selectView(button.dataset.evidenceButton));
    button.addEventListener('keydown', (event) => {
      const direction = event.key === 'ArrowRight' || event.key === 'ArrowDown' ? 1 : event.key === 'ArrowLeft' || event.key === 'ArrowUp' ? -1 : 0;
      if (!direction) return;
      event.preventDefault();
      const nextIndex = (index + direction + buttons.length) % buttons.length;
      buttons[nextIndex].focus();
      selectView(buttons[nextIndex].dataset.evidenceButton);
    });
  });

  selectView(evidence.dataset.mode || 'digital');
}

function initReveals() {
  const items = [...document.querySelectorAll('[data-reveal]')];
  if (!items.length) return;

  if (!('IntersectionObserver' in window)) {
    items.forEach((item) => item.classList.add('is-visible'));
    return;
  }

  const observer = new IntersectionObserver(
    (entries, currentObserver) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        entry.target.classList.add('is-visible');
        currentObserver.unobserve(entry.target);
      });
    },
    { threshold: 0.12 },
  );

  items.forEach((item) => observer.observe(item));
}

function initYear() {
  const year = String(new Date().getFullYear());
  document.querySelectorAll('[data-current-year]').forEach((element) => {
    element.textContent = year;
  });
}

initNavigation();
initEvidenceToggle();
initReveals();
initYear();
