// The hero's "memory field": the camera and the pitch geometry, free of the DOM and of
// WebGL so the tests can import them. The shader draws with exactly these numbers (they
// are passed in as uniforms), so where the pointer lands is where the light lands.

import { lerp, smoothstep } from './modules/timeline.js';

// The heat texture covers the pitch plus a margin, so a visitor can also run off it.
export const DOMAIN_SCALE = 1.5;
export const MAX_SEGMENTS = 24;
export const MAX_PLAYERS = 16;

const normalize = ([x, y, z]) => {
  const l = Math.hypot(x, y, z) || 1;
  return [x / l, y / l, z / l];
};
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

// Where the camera is for scroll progress p (0..1 through the hero). It starts low at the
// touchline with a wide, slightly fish-eyed lens (what the cameras see) and rises to a
// flat overhead view (what the player is shown).
export function fieldCamera({ p = 0, aspect = 1.6, time = 0, pointerX = 0, pointerY = 0 } = {}) {
  const e = smoothstep(p);
  const wide = aspect >= 1;
  const angle = -0.62 + 0.08 * Math.sin(time * 0.07) + e * 0.75 + pointerX * 0.05;
  const radius = lerp(wide ? 24.5 : 31, wide ? 15 : 19, e);
  const height = lerp(5.6, wide ? 30 : 44, e) - pointerY * 0.6;
  const ro = [Math.sin(angle) * radius, height, Math.cos(angle) * radius];
  const fw = normalize([-ro[0], -ro[1], -ro[2]]);
  const right = normalize([-fw[2], 0, fw[0]]);
  const up = cross(right, fw);
  return {
    ro,
    fw,
    right,
    up,
    focal: lerp(1.65, 1.9, e) * Math.min(1, aspect),
    // the headline sits on the left on wide screens, so the pitch sits to the right of it
    shift: wide ? [Math.min(0.24 * aspect, 0.42), 0.04] : [0, -0.2],
    lens: lerp(0.22, 0, e),
  };
}

// The view ray through a point on screen (x right, y up, both -1..1).
export function fieldRay(camera, ndcX, ndcY, aspect) {
  let u = ndcX * aspect - camera.shift[0];
  let v = ndcY - camera.shift[1];
  const bend = 1 + camera.lens * (u * u + v * v);
  u *= bend;
  v *= bend;
  return normalize([
    camera.fw[0] * camera.focal + camera.right[0] * u + camera.up[0] * v,
    camera.fw[1] * camera.focal + camera.right[1] * u + camera.up[1] * v,
    camera.fw[2] * camera.focal + camera.right[2] * u + camera.up[2] * v,
  ]);
}

// Where that ray meets the ground, in metres from the centre spot; null above the horizon.
export function rayToGround(camera, ray, maxDistance = 140) {
  if (ray[1] > -1e-4) return null;
  const t = -camera.ro[1] / ray[1];
  if (t > maxDistance) return null;
  return [camera.ro[0] + ray[0] * t, camera.ro[2] + ray[2] * t];
}

// Metres from the centre spot -> 0..1 in the heat texture.
export function groundToField([x, z], field) {
  return [
    x / (field.length_m * DOMAIN_SCALE) + 0.5,
    z / (field.width_m * DOMAIN_SCALE) + 0.5,
  ];
}

// Tracking metres (origin at a corner) -> metres from the centre spot.
export const trackToGround = (xm, ym, field) => [xm - field.length_m / 2, ym - field.width_m / 2];
