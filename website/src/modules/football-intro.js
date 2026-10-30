import { createFootball, sampleFootball } from './football-geometry.js';
import { clamp } from './timeline.js';

const ease = (value) => 1 - (1 - clamp(value)) ** 3;

export function mountFootballIntro() {
  const dialog = document.querySelector('[data-football-intro]');
  if (!dialog?.open) return;
  const canvas = dialog.querySelector('canvas');
  const context = canvas.getContext('2d');
  if (!context) {
    dialog.close();
    return;
  }

  const motion = window.matchMedia('(prefers-reduced-motion: reduce)');
  const particles = sampleFootball(createFootball(), window.innerWidth < 600 ? 9000 : 14000);
  let width;
  let height;
  let frame;
  let started;
  let finishTimer;
  const resize = () => {
    width = window.innerWidth;
    height = window.innerHeight;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    context.setTransform(dpr, 0, 0, dpr, 0, 0);
  };
  const close = () => { if (dialog.open) dialog.close(); };
  const onMotionChange = () => { if (motion.matches) close(); };
  const cleanup = () => {
    cancelAnimationFrame(frame);
    clearTimeout(finishTimer);
    window.removeEventListener('resize', resize);
    motion.removeEventListener('change', onMotionChange);
  };
  dialog.addEventListener('close', cleanup, { once: true });
  window.addEventListener('resize', resize, { passive: true });
  motion.addEventListener('change', onMotionChange);
  resize();

  function draw(now) {
    if (!dialog.open) return;
    started ??= now;
    const seconds = (now - started) / 1000;
    const assembled = ease((seconds - 0.1) / 1.65);
    const radius = Math.min(width * 0.29, height * 0.235, 190);
    const centreX = width / 2;
    const centreY = height * 0.45;
    const yaw = -0.22 + seconds * 0.18;
    const pitch = 0.55;
    const cy = Math.cos(yaw);
    const sy = Math.sin(yaw);
    const cx = Math.cos(pitch);
    const sx = Math.sin(pitch);
    const bob = Math.sin(seconds * 1.1) * 3;
    const entranceOpacity = ease(seconds / 0.45);
    context.clearRect(0, 0, width, height);

    // A quiet rim light makes the particle silhouette read against the stadium dark.
    const glow = context.createRadialGradient(centreX, centreY, radius * 0.5, centreX, centreY, radius * 1.7);
    glow.addColorStop(0, `rgba(203,250,115,${0.025 * assembled})`);
    glow.addColorStop(1, 'rgba(203,250,115,0)');
    context.fillStyle = glow;
    context.fillRect(centreX - radius * 1.7, centreY - radius * 1.7, radius * 3.4, radius * 3.4);

    for (const particle of particles) {
      const [px, py, pz] = particle.position;
      const x = px * cy + pz * sy;
      const z0 = pz * cy - px * sy;
      const y = py * cx - z0 * sx;
      const z = py * sx + z0 * cx;
      const settle = ease((seconds - particle.seed * 0.28) / 1.55);
      if (z < 0.12 && settle > 0.99) continue;
      let scatterX = 0;
      let scatterY = 0;
      if (settle < 1) {
        const angle = particle.seed * Math.PI * 26 + seconds * (1 - settle) * 0.45;
        const spread = (1 - settle) * radius * (1.3 + particle.seed * 2.1);
        scatterX = Math.cos(angle) * spread;
        scatterY = Math.sin(angle) * spread * 0.68;
      }
      const perspective = 3.7 / (3.7 - z);
      const screenX = centreX + x * radius * perspective + scatterX;
      const screenY = centreY - y * radius * perspective + scatterY + bob;
      const front = clamp((z + 0.25) / 1.25);
      const light = clamp(0.85 + y * 0.15 - x * 0.1);
      const opacity = (0.28 + front * 0.72) * light * entranceOpacity;
      context.fillStyle = particle.seam || particle.dark
        ? `rgba(203,250,115,${opacity * (particle.seam ? 0.45 : 0.12)})`
        : `rgba(238,243,226,${opacity})`;
      const size = particle.size * (0.6 + front * 0.35);
      context.beginPath();
      context.arc(screenX, screenY, size, 0, Math.PI * 2);
      context.fill();
    }
    if (seconds > 2.8 && finishTimer === undefined) {
      dialog.classList.add('is-leaving');
      finishTimer = setTimeout(close, 650);
    }
    frame = requestAnimationFrame(draw);
  }
  frame = requestAnimationFrame(draw);
}
