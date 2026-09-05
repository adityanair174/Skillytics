import './styles/main.css';

document.documentElement.classList.add('js');

const goalContent = {
  energy: {
    tone: 'energy',
    kicker: 'The engine',
    passport: 'Run with a reason.',
    title: 'Run with a reason.',
    copy: 'Your effort is more than a distance number. See where your legs took you, where they faded, and choose one repeatable target for the next match.',
    quote: '“I’m not chasing a bigger number. I’m chasing a better repeat.”',
    metrics: [
      { label: 'distance', value: '9.2', unit: 'km', detail: 'sample match' },
      { label: 'top speed', value: '26.4', unit: 'km/h', detail: 'best burst' },
      { label: 'bursts', value: '14', unit: '', detail: 'high-intensity runs' },
    ],
    action: 'Next move → Pick one repeatable run',
  },
  involvement: {
    tone: 'involvement',
    kicker: 'The connector',
    passport: 'Be easier to find.',
    title: 'Be easier to find.',
    copy: 'Your best work may start before the ball gets to you. See the spaces you keep opening, the touches you collect, and the patterns that make you available.',
    quote: '“I don’t need the ball all game. I want to matter when it moves.”',
    metrics: [
      { label: 'touches', value: '19', unit: '', detail: 'sample match' },
      { label: 'pass accuracy', value: '91.7', unit: '%', detail: 'completed passes' },
      { label: 'your map', value: 'wide', unit: '', detail: 'repeatable space' },
    ],
    action: 'Next move → Arrive where your team needs you',
  },
  bravery: {
    tone: 'bravery',
    kicker: 'The instinct',
    passport: 'Play with intent.',
    title: 'Play with intent.',
    copy: 'Confidence is easier to build when it has something solid underneath it. Revisit your movement, name the moment you saw, and give yourself permission to go earlier next time.',
    quote: '“The goal is not fearless. It’s one less second of doubt.”',
    metrics: [
      { label: 'field view', value: '01', unit: '', detail: 'your whole match' },
      { label: 'patterns', value: '03', unit: '', detail: 'worth reviewing' },
      { label: 'next target', value: '01', unit: '', detail: 'thing to try' },
    ],
    action: 'Next move → Trust the first good idea',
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

function renderMetrics(container, metrics) {
  container.innerHTML = metrics
    .map(
      ({ label, value, unit, detail }) => `
        <div class="goal-metric">
          <span>${label}</span>
          <strong>${value}${unit ? ` <em>${unit}</em>` : ''}</strong>
          <small>${detail}</small>
        </div>`,
    )
    .join('');
}

function initGoalPicker() {
  const picker = document.querySelector('[data-goal-picker]');
  if (!picker) return;

  const buttons = [...picker.querySelectorAll('[data-goal-tab]')];
  const panel = picker.querySelector('[data-goal-panel]') || picker.querySelector('[role="tabpanel"]');
  const kicker = picker.querySelector('[data-goal-kicker]');
  const title = picker.querySelector('[data-goal-title]');
  const copy = picker.querySelector('[data-goal-copy]');
  const quote = picker.querySelector('[data-goal-quote]');
  const metrics = picker.querySelector('[data-goal-metrics]');
  const action = picker.querySelector('[data-goal-action]');
  const passportGoal = document.querySelector('[data-passport-goal]');
  if (!buttons.length || !kicker || !title || !copy || !quote || !metrics || !action) return;

  const selectGoal = (name, shouldFocus = false) => {
    const goal = goalContent[name];
    if (!goal) return;

    picker.dataset.tone = goal.tone;
    picker.dataset.goal = name;
    buttons.forEach((button) => {
      const isActive = button.dataset.goalTab === name;
      button.classList.toggle('is-active', isActive);
      button.setAttribute('aria-selected', String(isActive));
    });

    kicker.textContent = goal.kicker;
    title.textContent = goal.title;
    copy.textContent = goal.copy;
    quote.textContent = goal.quote;
    action.textContent = goal.action;
    renderMetrics(metrics, goal.metrics);
    if (passportGoal) passportGoal.textContent = goal.passport;
    if (shouldFocus && panel) panel.focus({ preventScroll: true });
  };

  buttons.forEach((button, index) => {
    button.addEventListener('click', () => selectGoal(button.dataset.goalTab));
    button.addEventListener('keydown', (event) => {
      const direction = event.key === 'ArrowRight' || event.key === 'ArrowDown' ? 1 : event.key === 'ArrowLeft' || event.key === 'ArrowUp' ? -1 : 0;
      if (!direction) return;
      event.preventDefault();
      const nextIndex = (index + direction + buttons.length) % buttons.length;
      buttons[nextIndex].focus();
      selectGoal(buttons[nextIndex].dataset.goalTab);
    });
  });

  document.querySelectorAll('[data-goal-link]').forEach((link) => {
    link.addEventListener('click', () => selectGoal(link.dataset.goalLink));
  });

  selectGoal('energy');
}

function initReplay() {
  const replay = document.querySelector('[data-replay-window]');
  const toggle = document.querySelector('[data-replay-toggle]');
  const progress = document.querySelector('[data-replay-progress]');
  const timeReadout = document.querySelector('[data-replay-time]');
  const player = document.querySelector('.mini-player--a');
  if (!replay || !toggle || !progress || !timeReadout || !player) return;

  const reducedMotion = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
  const duration = 45;
  const path = [
    [45, 43],
    [52, 50],
    [61, 42],
    [68, 31],
    [59, 25],
    [50, 35],
  ];
  let elapsed = reducedMotion ? 18.4 : 0;
  let animationFrame = null;
  let lastTimestamp = 0;
  let playing = !reducedMotion;

  const formatTime = (seconds) => {
    const minutes = Math.floor(seconds / 60);
    const remainder = String(Math.floor(seconds % 60)).padStart(2, '0');
    return `${String(minutes).padStart(2, '0')}:${remainder}`;
  };

  const update = () => {
    const ratio = elapsed / duration;
    const segment = ratio * (path.length - 1);
    const index = Math.min(Math.floor(segment), path.length - 2);
    const amount = segment - index;
    const x = path[index][0] + (path[index + 1][0] - path[index][0]) * amount;
    const y = path[index][1] + (path[index + 1][1] - path[index][1]) * amount;
    progress.style.width = `${Math.max(3, ratio * 100)}%`;
    timeReadout.textContent = formatTime(elapsed);
    player.style.left = `${x}%`;
    player.style.top = `${y}%`;
  };

  const tick = (timestamp) => {
    if (!playing) return;
    if (!lastTimestamp) lastTimestamp = timestamp;
    elapsed = (elapsed + (timestamp - lastTimestamp) / 1000) % duration;
    lastTimestamp = timestamp;
    update();
    animationFrame = requestAnimationFrame(tick);
  };

  const setPlaying = (next) => {
    playing = next;
    toggle.setAttribute('aria-pressed', String(next));
    const label = toggle.querySelector('[data-replay-label]');
    if (label) label.textContent = next ? 'Pause pattern' : 'Play pattern';
    if (next) {
      lastTimestamp = 0;
      animationFrame = requestAnimationFrame(tick);
    } else if (animationFrame) {
      cancelAnimationFrame(animationFrame);
      animationFrame = null;
    }
  };

  toggle.addEventListener('click', () => {
    if (reducedMotion) return;
    setPlaying(!playing);
  });
  if (reducedMotion) {
    toggle.disabled = true;
    toggle.setAttribute('aria-label', 'Static pattern preview');
    const label = toggle.querySelector('[data-replay-label]');
    if (label) label.textContent = 'Static preview';
  }
  update();
  if (playing) setPlaying(true);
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
initGoalPicker();
initReplay();
initReveals();
initYear();
