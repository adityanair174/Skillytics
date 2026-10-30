// Small, DOM-free helpers for scroll-driven scenes, so the tests can import them.

export const clamp = (value, min = 0, max = 1) => Math.min(max, Math.max(min, value));
export const lerp = (a, b, u) => a + (b - a) * u;
export const smoothstep = (u) => {
  const x = clamp(u);
  return x * x * (3 - 2 * x);
};

// How far p has travelled from a to b, 0..1.
export const ramp = (p, a, b) => clamp((p - a) / (b - a));

// How visible a beat is at progress p: it fades in from `start`, out by `end`.
// A beat that starts at 0 is already showing; one that never ends stays.
export function beatStrength(p, start, end = Infinity, fade = 0.05) {
  const entering = start <= 0 ? 1 : ramp(p, start, start + fade);
  const leaving = end === Infinity ? 1 : 1 - ramp(p, end - fade, end);
  return smoothstep(Math.min(entering, leaving));
}

// Scroll progress through a pinned scene: 0 when its top reaches the top of the
// screen, 1 when its bottom reaches the bottom.
export function sceneProgress(top, height, viewport) {
  const travel = height - viewport;
  if (travel <= 0) return top <= 0 ? 1 : 0;
  return clamp(-top / travel);
}

// How far something that scrolls normally (not pinned) has come up the screen: 0 as its
// top passes 85% of the way down, 1 when its top reaches 15% from the top.
export function viewProgress(top, height, viewport) {
  return clamp((viewport * 0.85 - top) / (viewport * 0.7));
}

// Which of `count` equal stages progress p falls in.
export const stageAt = (p, count) => Math.min(count - 1, Math.floor(clamp(p) * count));
