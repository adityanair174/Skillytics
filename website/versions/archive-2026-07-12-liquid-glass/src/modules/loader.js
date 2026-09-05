import { gsap } from 'gsap';

const TAU = Math.PI * 2;

function finishLoader(loader, resolve) {
  const header = document.querySelector('.header');
  const hud = document.querySelector('.hero-hud');

  document.body.classList.remove('no-scroll');
  header?.classList.add('is-ready');
  hud?.classList.add('is-ready');
  loader.remove();
  resolve();
}

function clamp(value, min = 0, max = 1) {
  return Math.min(max, Math.max(min, value));
}

function easeOutExpo(value) {
  return value === 1 ? 1 : 1 - 2 ** (-10 * value);
}

function lerp(start, end, progress) {
  return start + (end - start) * progress;
}

function seeded(index) {
  const value = Math.sin(index * 127.1 + 311.7) * 43758.5453;
  return value - Math.floor(value);
}

function soccerSeamWeight(nx, ny) {
  const centerPentagon = Math.abs(Math.hypot(nx, ny) - 0.21);
  const rings = Math.min(
    Math.abs(Math.hypot(nx - 0.36, ny + 0.05) - 0.2),
    Math.abs(Math.hypot(nx + 0.28, ny - 0.18) - 0.18),
    Math.abs(Math.hypot(nx - 0.12, ny - 0.42) - 0.17),
    Math.abs(Math.hypot(nx + 0.4, ny + 0.22) - 0.18),
  );
  const diagonals = Math.min(
    Math.abs(nx * 0.72 + ny * 0.44 - 0.12),
    Math.abs(nx * -0.5 + ny * 0.8 + 0.08),
    Math.abs(nx * 0.24 + ny * -0.9 + 0.1),
  );

  return Math.min(centerPentagon, rings, diagonals);
}

function makeParticles(canvas, totalEl) {
  const rect = canvas.getBoundingClientRect();
  const width = Math.max(1, rect.width);
  const height = Math.max(1, rect.height);
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const particleCount = width < 520 ? 660 : 960;

  canvas.width = Math.floor(width * dpr);
  canvas.height = Math.floor(height * dpr);
  canvas.dataset.dpr = String(dpr);
  if (totalEl) totalEl.textContent = String(particleCount);

  const radius = Math.min(width, height) * 0.285;
  const cx = width / 2;
  const cy = height * 0.48;

  return Array.from({ length: particleCount }, (_, index) => {
    const seedA = seeded(index + 1);
    const seedB = seeded(index + 7);
    const seedC = seeded(index + 13);
    const seedD = seeded(index + 29);
    const seedE = seeded(index + 47);
    const r = Math.sqrt(seedA) * radius;
    const angle = seedB * TAU;
    const nx = (Math.cos(angle) * r) / radius;
    const ny = (Math.sin(angle) * r) / radius;
    const sphereZ = Math.sqrt(Math.max(0, 1 - nx * nx - ny * ny));
    const seam = soccerSeamWeight(nx, ny);
    const isSeam = seam < 0.025 || (seedE > 0.83 && seam < 0.08);
    const startAngle = angle + Math.PI + (seedC - 0.5) * 1.4;
    const startRadius = radius * (2.3 + seedD * 2.7);

    return {
      tx: cx + nx * radius * 0.98,
      ty: cy + ny * radius * 0.98,
      sx: cx + Math.cos(startAngle) * startRadius,
      sy: cy + Math.sin(startAngle) * startRadius + (seedE - 0.5) * height * 0.34,
      size: lerp(1.2, 5.4, seedC) * (isSeam ? 0.82 : 1),
      targetRotate: lerp(-Math.PI, Math.PI, seedD),
      startRotate: lerp(-Math.PI * 3, Math.PI * 3, seedE),
      delay: seedD * 0.34,
      alpha: lerp(0.2, 0.9, sphereZ) * (isSeam ? 1 : 0.74),
      tone: isSeam
        ? { r: 170 + seedC * 26, g: 147 + seedC * 22, b: 88 + seedC * 16 }
        : { r: 226 + sphereZ * 20, g: 208 + sphereZ * 18, b: 150 + seedE * 20 },
      drift: seedA * TAU,
      z: sphereZ,
    };
  });
}

function renderParticles(canvas, particles, state) {
  const ctx = canvas.getContext('2d');
  const dpr = Number(canvas.dataset.dpr) || 1;
  const width = canvas.width / dpr;
  const height = canvas.height / dpr;
  const time = performance.now() * 0.001;

  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, width, height);
  ctx.globalCompositeOperation = 'source-over';

  particles.forEach((particle) => {
    const local = clamp((state.form - particle.delay) / 0.78);
    const progress = easeOutExpo(local);
    const scatter = Math.sin(time * 1.8 + particle.drift) * (1 - progress) * 18;
    const x = lerp(particle.sx, particle.tx, progress) + scatter;
    const y = lerp(particle.sy, particle.ty, progress) + Math.cos(time * 1.6 + particle.drift) * (1 - progress) * 12;
    const rotate = lerp(particle.startRotate, particle.targetRotate, progress) + state.roll * 0.012;
    const scale = lerp(0.18, 1, progress) * (1 + state.pulse * particle.z * 0.08);
    const glow = progress > 0.9 ? (progress - 0.9) * 1.3 : 0;
    const r = particle.tone.r + state.flash * 26 + glow * 22;
    const g = particle.tone.g + state.flash * 22 + glow * 18;
    const b = particle.tone.b + state.flash * 12 + glow * 10;

    ctx.save();
    ctx.translate(x, y + state.drop);
    ctx.rotate(rotate);
    ctx.globalAlpha = clamp((particle.alpha + glow) * state.fade, 0, 1);
    ctx.fillStyle = `rgb(${r}, ${g}, ${b})`;
    ctx.fillRect((-particle.size * scale) / 2, (-particle.size * 0.72 * scale) / 2, particle.size * scale, particle.size * 0.72 * scale);
    ctx.restore();
  });

  if (state.form > 0.74 && state.fade > 0.2) {
    const cx = width / 2;
    const cy = height * 0.48 + state.drop;
    const radius = Math.min(width, height) * 0.285;
    const gradient = ctx.createRadialGradient(cx - radius * 0.35, cy - radius * 0.42, radius * 0.05, cx, cy, radius * 1.05);
    gradient.addColorStop(0, `rgba(251, 236, 194, ${0.34 * state.fade})`);
    gradient.addColorStop(0.45, `rgba(235, 212, 151, ${0.1 * state.fade})`);
    gradient.addColorStop(1, `rgba(172, 148, 90, ${0.14 * state.fade})`);
    ctx.globalCompositeOperation = 'source-over';
    ctx.fillStyle = gradient;
    ctx.beginPath();
    ctx.arc(cx, cy, radius * (1 + state.pulse * 0.018), 0, TAU);
    ctx.fill();
  }

  ctx.restore();
}

export function runLoader() {
  const loader = document.getElementById('loader');
  if (!loader) return Promise.resolve();

  const canvas = document.getElementById('loader-particles');
  const particleWrap = loader.querySelector('.loader-particle-wrap');
  const shadow = loader.querySelector('.loader-shadow');
  const countEl = document.getElementById('loader-count');
  const totalEl = document.getElementById('loader-total');
  const statusEl = document.getElementById('loader-status');
  const fieldLines = loader.querySelector('.loader-field-lines');
  const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  if (reduceMotion || !canvas) {
    return new Promise((resolve) => finishLoader(loader, resolve));
  }

  const particles = makeParticles(canvas, totalEl);
  const state = { form: 0, drop: 0, fade: 1, flash: 0, pulse: 0, roll: 0 };

  renderParticles(canvas, particles, state);
  gsap.set(particleWrap, { scale: 1, rotate: -2, transformOrigin: '50% 50%' });
  gsap.set(shadow, { opacity: 0, scaleX: 0.32 });
  gsap.set(fieldLines, { opacity: 0, scale: 1.08 });

  return new Promise((resolve) => {
    const tl = gsap.timeline({
      defaults: { ease: 'power2.out' },
      onUpdate: () => renderParticles(canvas, particles, state),
      onComplete: () => finishLoader(loader, resolve),
    });

    tl.to(fieldLines, { opacity: 0.2, scale: 1, duration: 1 }, 0)
      .to(shadow, { opacity: 0.18, scaleX: 1, duration: 1.6 }, 0.1)
      .to(
        state,
        {
          form: 1,
          roll: 110,
          duration: 2.5,
          ease: 'power3.inOut',
          onUpdate() {
            if (countEl) {
              const assembled = Math.round(particles.length * clamp(state.form));
              countEl.textContent = String(assembled).padStart(3, '0');
            }
          },
        },
        0.12,
      )
      .to(particleWrap, { rotate: 0, scale: 1.01, duration: 2.3, ease: 'power3.inOut' }, 0.18)
      .call(() => {
        if (statusEl) statusEl.textContent = 'sphere locked';
      }, null, 2.18)
      .to(state, { flash: 1, pulse: 1, duration: 0.25, ease: 'power2.out' }, 2.34)
      .to(state, { flash: 0, pulse: 0, duration: 0.62, ease: 'power2.out' }, '>')
      .call(() => {
        if (statusEl) statusEl.textContent = 'entering match';
      }, null, 2.92)
      .to(particleWrap, { scale: 1.06, y: -8, duration: 0.58, ease: 'sine.out' }, 3.02)
      .to(shadow, { scaleX: 0.82, opacity: 0.08, duration: 0.58, ease: 'sine.out' }, 3.02)
      .to('.loader-copy', { y: 10, opacity: 0, duration: 0.45, ease: 'power2.in' }, 3.06)
      .to(state, { fade: 0, duration: 0.45, ease: 'power2.inOut' }, 3.08)
      .to(loader, { opacity: 0, duration: 0.5, ease: 'power2.out' }, 3.28);
  });
}
