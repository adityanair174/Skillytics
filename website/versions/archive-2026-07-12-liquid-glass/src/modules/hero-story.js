import { gsap } from 'gsap';
import { ScrollTrigger } from 'gsap/ScrollTrigger';

function clamp(value, min = 0, max = 1) {
  return Math.min(max, Math.max(min, value));
}

function mix(progress, start, end) {
  return clamp((progress - start) / Math.max(end - start, 0.0001));
}

function weight(progress, center, spread = 0.2) {
  return clamp(1 - Math.abs(progress - center) / spread);
}

function fmtCoord(value) {
  return `${Number(value || 0).toFixed(1)}m`;
}

function fmtSpeed(value) {
  return `${Number(value || 0).toFixed(1)} m/s`;
}

function createDot(className) {
  const dot = document.createElement('span');
  dot.className = className;
  return dot;
}

function chooseFocusPlayer(frame, preferredId) {
  if (!frame?.players?.length) return null;

  return (
    frame.players.find((player) => player.id === preferredId) ||
    frame.players.find((player) => player.team === 1) ||
    frame.players[0]
  );
}

function calculateSpeed(current, previous, sampleRate, frameGap) {
  if (!current || !previous) return 0;
  const dx = current.x - previous.x;
  const dy = current.y - previous.y;
  const distance = Math.hypot(dx, dy);
  const fps = sampleRate || 15;
  const dt = Math.max(frameGap / fps, 0.001);
  return distance / dt;
}

function paintPitch(pitch, frame, field, focusId) {
  if (!pitch || !field) return;

  pitch.innerHTML = '';

  const visiblePlayers = (frame?.players || []).slice(0, 16);
  visiblePlayers.forEach((player) => {
    const dot = createDot(`pitch-dot pitch-dot--player team-${player.team ?? 'null'}`);
    if (player.id === focusId) dot.classList.add('is-focus');
    dot.style.left = `${(player.x / field.lengthM) * 100}%`;
    dot.style.top = `${(player.y / field.widthM) * 100}%`;
    pitch.appendChild(dot);
  });

  if (frame?.ball) {
    const ball = createDot('pitch-dot pitch-dot--ball');
    ball.style.left = `${(frame.ball.x / field.lengthM) * 100}%`;
    ball.style.top = `${(frame.ball.y / field.widthM) * 100}%`;
    pitch.appendChild(ball);
  }
}

export function initHeroStory(data) {
  const story = document.querySelector('.hero-story');
  const progressBar = document.getElementById('hero-progress');
  const backgrounds = gsap.utils.toArray('.hero-layer');
  const heroCopy = document.querySelector('.hero-copy');
  const heroHud = document.querySelector('.hero-hud');
  const pitch = document.getElementById('hero-pitch');
  if (!story || !progressBar || backgrounds.length === 0) return;

  const timeline = data?.timeline;
  const frames = timeline?.frames || [];
  const field = timeline?.field;
  const focusSeed = data?.topPlayers?.[0]?.id || 3;

  const phaseEl = document.getElementById('hero-phase');
  const captionEl = document.getElementById('hero-caption');
  const frameEl = document.getElementById('hero-current-frame');
  const playerIdEl = document.getElementById('hero-player-id');
  const velocityEl = document.getElementById('hero-velocity');
  const exactEl = document.getElementById('hero-exact-live');
  const visibleEl = document.getElementById('hero-visible');
  const playerCoordEl = document.getElementById('hero-player-coord');
  const ballCoordEl = document.getElementById('hero-ball-coord');

  const phases = [
    {
      label: 'Capture',
      caption: 'Two touchline cameras lock onto the same football action without changing the capture setup.',
      center: 0.12,
    },
    {
      label: 'Identity',
      caption: 'Global IDs keep the same player attached to the same run, even as views disagree for a moment.',
      center: 0.37,
    },
    {
      label: 'Calibration',
      caption: 'The system projects motion into metric field space so movement can be measured in meters and seconds.',
      center: 0.62,
    },
    {
      label: 'Export',
      caption: 'Once the football is solved in space, analyst outputs become clip-ready, coachable, and reusable.',
      center: 0.86,
    },
  ];

  const updateScene = (progress) => {
    progressBar.style.width = `${(progress * 100).toFixed(1)}%`;

    const bg0 = 1 - mix(progress, 0.18, 0.42) * 0.82;
    const bg1 = weight(progress, 0.38, 0.28);
    const bg2 = mix(progress, 0.5, 0.8);
    gsap.set(backgrounds[0], { opacity: bg0, scale: 1.04 - progress * 0.04 });
    gsap.set(backgrounds[1], { opacity: bg1, scale: 1.02 - progress * 0.03 });
    gsap.set(backgrounds[2], { opacity: bg2, scale: 1.08 - progress * 0.06 });

    if (heroCopy) {
      gsap.set(heroCopy, {
        y: -progress * 68,
        opacity: 1 - mix(progress, 0.82, 1) * 0.2,
      });
    }

    if (heroHud) {
      gsap.set(heroHud, {
        y: progress * -20,
        rotateX: progress * 3,
      });
    }

    const phase =
      phases.reduce((closest, item) => {
        return Math.abs(item.center - progress) < Math.abs(closest.center - progress) ? item : closest;
      }, phases[0]) || phases[0];

    if (phaseEl) phaseEl.textContent = phase.label;
    if (captionEl) captionEl.textContent = phase.caption;

    if (!frames.length || !field) return;

    const index = Math.min(frames.length - 1, Math.floor(progress * (frames.length - 1)));
    const frame = frames[index];
    const prev = frames[Math.max(0, index - 1)];
    const focus = chooseFocusPlayer(frame, focusSeed);
    const prevFocus = prev?.players?.find((player) => player.id === focus?.id) || null;
    const speed = calculateSpeed(focus, prevFocus, timeline.sampleRate, (frame?.frame || 0) - (prev?.frame || 0));
    const exactPct = data?.proof?.exactPct ?? 0;
    const confidence = focus?.quality === 'exact' ? exactPct : exactPct * 0.74;

    if (frameEl) frameEl.textContent = `F ${String(frame.frame || 0).padStart(4, '0')}`;
    if (playerIdEl) playerIdEl.textContent = focus ? `G-${String(focus.id).padStart(2, '0')}` : 'none';
    if (velocityEl) velocityEl.textContent = fmtSpeed(speed);
    if (exactEl) exactEl.textContent = `${confidence.toFixed(1)}%`;
    if (visibleEl) visibleEl.textContent = String(frame?.players?.length || 0);
    if (playerCoordEl) {
      playerCoordEl.textContent = focus ? `${fmtCoord(focus.x)} / ${fmtCoord(focus.y)}` : 'not visible';
    }
    if (ballCoordEl) {
      ballCoordEl.textContent = frame?.ball ? `${fmtCoord(frame.ball.x)} / ${fmtCoord(frame.ball.y)}` : 'not visible';
    }

    paintPitch(pitch, frame, field, focus?.id);
  };

  updateScene(0);

  gsap.to({}, {
    scrollTrigger: {
      trigger: story,
      start: 'top top',
      end: 'bottom bottom',
      scrub: 0.45,
      onUpdate: (self) => updateScene(self.progress),
    },
  });
}
