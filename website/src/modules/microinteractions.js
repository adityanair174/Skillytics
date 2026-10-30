// Decorative feedback only: activation and navigation never wait for the kick.
const BALL = `<svg viewBox="0 0 32 32" xmlns="http://www.w3.org/2000/svg"><circle cx="16" cy="16" r="14.5" fill="#eeeee5" stroke="#627451" stroke-width="1"/><g fill="#182218" stroke="#182218" stroke-width=".7" stroke-linejoin="round"><path d="m16 9 6.7 4.8-2.6 7.8h-8.2l-2.6-7.8Z"/><path d="m9 2 1 4-5 5-3-.5M23 2l-1 4 5 5 3-.5M29 23l-5-1-3 5 2 3M3 23l5-1 3 5-2 3M12 2h8l-4 3Z"/></g><g fill="none" stroke="#182218" stroke-width=".7"><path d="m16 9 0-4M22.7 13.8 27 11M20.1 21.6 21 27M11.9 21.6 11 27M9.3 13.8 5 11"/></g><path d="M7 8c2-3 6-4 9-4" fill="none" stroke="#fff" stroke-width="2" stroke-linecap="round" opacity=".7"/></svg>`;

export function initKicks() {
  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)');
  const active = new Set();
  document.addEventListener('click', (event) => {
    if (reduced.matches || !Element.prototype.animate) return;
    const control = event.target.closest('button, a.button, .hero-skip, .stadium-menu a, summary');
    if (!control || control.disabled || control.closest('[data-football-intro]')) return;
    const rect = control.getBoundingClientRect();
    // Keyboard activation starts at the button's centre; touch uses its tap position.
    const x = Math.max(15, Math.min(window.innerWidth - 15, event.detail ? event.clientX : rect.left + rect.width / 2));
    const y = Math.max(15, Math.min(window.innerHeight - 15, event.detail ? event.clientY : rect.top + rect.height / 2));
    const direction = x > window.innerWidth - 120 ? -1 : 1;
    const lift = y < 85 ? 20 : -48;
    const landing = Math.min(y < 85 ? 34 : 10, window.innerHeight - y - 15);
    const ball = document.createElement('span');
    ball.className = 'football-kick';
    ball.setAttribute('aria-hidden', 'true');
    ball.style.left = `${x - 11.5}px`;
    ball.style.top = `${y - 11.5}px`;
    ball.innerHTML = BALL;
    const impact = document.createElement('span');
    impact.className = 'football-impact';
    impact.setAttribute('aria-hidden', 'true');
    impact.style.left = `${x - 13}px`;
    impact.style.top = `${y - 13}px`;
    // A modal owns the top layer. Its feedback must live there too.
    const host = control.closest('dialog[open]') || document.querySelector('dialog[open]') || document.body;
    host.append(ball, impact);
    // Wind up, strike, loft, land and take one small bounce. Full contrast
    // through the flight keeps the classic panels readable at a glance.
    const flight = ball.animate([
      { transform: 'translate(0, 0) scale(.8) rotate(0deg)', opacity: 0 },
      { transform: 'translate(0, 0) scale(1) rotate(0deg)', opacity: 1, offset: .08 },
      { transform: `translate(${-direction * 4}px, 2px) scale(1) rotate(${-direction * 15}deg)`, opacity: 1, offset: .16, easing: 'ease-out' },
      { transform: `translate(${direction * 32}px, ${lift}px) scale(1) rotate(${direction * 110}deg)`, opacity: 1, offset: .4, easing: 'ease-in' },
      { transform: `translate(${direction * 60}px, ${landing}px) scale(1.08, .88) rotate(${direction * 195}deg)`, opacity: 1, offset: .67, easing: 'ease-out' },
      { transform: `translate(${direction * 72}px, ${landing - 12}px) scale(1) rotate(${direction * 240}deg)`, opacity: 1, offset: .83, easing: 'ease-in' },
      { transform: `translate(${direction * 88}px, ${landing}px) scale(.9) rotate(${direction * 300}deg)`, opacity: 0 },
    ], { duration: 640, easing: 'linear' });
    const ring = impact.animate([{ transform: 'scale(.4)', opacity: .6 }, { transform: 'scale(1.6)', opacity: 0 }], { duration: 240, delay: 100, fill: 'backwards', easing: 'ease-out' });
    const cleanup = () => { flight.cancel(); ring.cancel(); ball.remove(); impact.remove(); active.delete(cleanup); };
    active.add(cleanup);
    flight.finished.then(cleanup, cleanup);
    // Rapid tapping never accumulates a pile of balls.
    if (active.size > 2) active.values().next().value();
  });
  reduced.addEventListener?.('change', () => { if (reduced.matches) [...active].forEach((cleanup) => cleanup()); });
}
