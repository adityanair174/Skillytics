// The shader surfaces after the hero. Each one is a canvas added by script, so the page
// without JavaScript or without WebGL2 is exactly the page it was.
//
//   night   behind the pitch story: floodlit mist and dust, continuing the hero's night
//   foil    on the player card: holographic foil that grows with the card's level
//   contour on the closing invitation: a slow contour map that rises under the pointer

import { clamp } from './modules/timeline.js';
import { mountSurface, NOISE } from './shader-surface.js';

const HEAD = `#version 300 es
precision highp float;
uniform vec2 uRes;
uniform float uTime;
uniform vec2 uPointer;
uniform float uPointerOn;
in vec2 vUv;
out vec4 o;
${NOISE}`;

const NIGHT = `${HEAD}
uniform float uLamps;
void main() {
  float asp = uRes.x / uRes.y;
  vec2 p = vec2(vUv.x * asp, vUv.y);
  float mist = fbm(p * 1.5 + vec2(uTime * 0.02, -uTime * 0.012));
  float fine = fbm(p * 3.4 - vec2(uTime * 0.03, uTime * 0.01) + mist);
  vec3 col = vec3(0.012, 0.017, 0.013);
  // two lamps above the top corners, their beams caught in the mist
  for (int i = 0; i < 2; i++) {
    vec2 lamp = vec2(i == 0 ? -0.04 * asp : 1.04 * asp, 1.12);
    vec2 d = p - lamp;
    float lean = i == 0 ? 0.55 : -0.55;
    float a = atan(d.x, -d.y) - lean;
    float beam = exp(-a * a * 5.0) / (1.0 + dot(d, d) * 1.6);
    col += vec3(0.42, 0.62, 0.38) * beam * (0.11 + 0.30 * uLamps) * (0.35 + 2.6 * mist * fine);
  }
  col += vec3(0.30, 0.46, 0.24) * mist * fine * 0.085 * smoothstep(1.1, 0.2, abs(vUv.y - 0.5) * 2.0);
  // dust drifting through the light
  vec2 g = p * 26.0 + vec2(uTime * 0.25, uTime * 0.12);
  vec2 cell = floor(g);
  vec2 f = fract(g) - 0.5 - (vec2(hash(cell), hash(cell + 3.1)) - 0.5) * 0.7;
  float mote = smoothstep(0.07, 0.0, length(f)) * step(0.9, hash(cell + 9.7));
  col += vec3(0.75, 0.95, 0.6) * mote * (0.12 + 0.2 * uLamps) * (0.5 + 0.5 * sin(uTime * 1.3 + hash(cell) * 40.0));
  col *= 1.0 - 0.5 * dot(vUv - 0.5, vUv - 0.5) * 2.0;
  col += (hash(gl_FragCoord.xy + fract(uTime) * 37.0) - 0.5) * 0.018;
  o = vec4(max(col, 0.0), 1.0);
}`;

// Drawn on black and laid over the card with "screen", so black adds nothing. One clean
// band of light crossing the card, its edges split into colour the way real foil does;
// nothing else, so the card underneath stays easy to read.
export const FOIL = `${HEAD}
uniform vec2 uTilt;
uniform float uFoil;
uniform vec3 uTint;
void main() {
  vec2 c = vUv - 0.5;
  float along = dot(c, vec2(0.72, 0.69));
  float at = uTilt.x * 0.5 + uTilt.y * 0.35;
  float d = along - at;
  vec3 band = vec3(exp(-(d + 0.04) * (d + 0.04) * 55.0), exp(-d * d * 55.0), exp(-(d - 0.04) * (d - 0.04) * 55.0));
  float core = exp(-d * d * 1100.0);
  // a diffraction grating: hair-fine parallel lines that only show inside the light
  float grating = 0.5 + 0.5 * sin(dot(gl_FragCoord.xy, vec2(0.72, -0.69)) * 1.7);
  vec3 col = band * (0.11 + 0.05 * grating) + vec3(1.0) * core * 0.09;
  col = mix(col, col * uTint * 1.5, 0.4);
  o = vec4(col * uFoil, 1.0);
}`;

const CONTOUR = `${HEAD}
void main() {
  float asp = uRes.x / uRes.y;
  vec2 p = vec2(vUv.x * asp, vUv.y) * 1.5;
  float t = uTime * 0.035;
  vec2 warp = p + 0.55 * vec2(fbm(p * 0.8 + t), fbm(p * 0.8 - t + 5.2));
  float h = fbm(warp * 0.9 + vec2(0.0, t * 0.5));
  vec2 m = vec2(uPointer.x * asp, uPointer.y) * 1.5;
  float hill = exp(-dot(p - m, p - m) * 4.5);
  h += uPointerOn * 0.2 * hill;
  float lv = h * 16.0;
  float w = fwidth(lv);
  float line = 1.0 - smoothstep(0.0, w * 1.4 + 0.015, abs(fract(lv) - 0.5));
  float lv4 = lv / 4.0;
  float major = 1.0 - smoothstep(0.0, fwidth(lv4) * 2.2 + 0.01, abs(fract(lv4) - 0.5));
  vec3 lime = vec3(0.796, 0.980, 0.451);
  vec3 ink = vec3(0.031, 0.043, 0.035);
  // a little relief so the lines read as ground, lit from the top left
  float shade = (fbm(warp * 0.9 + vec2(0.012, 0.012 + t * 0.5)) - h + uPointerOn * 0.0) * 9.0;
  vec3 col = lime * (0.975 + clamp(shade, -0.035, 0.035) + 0.05 * h);
  col = mix(col, ink, line * 0.085 + major * 0.11 + uPointerOn * hill * line * 0.16);
  col += vec3(1.0, 1.0, 0.9) * uPointerOn * hill * 0.05;
  col += (hash(gl_FragCoord.xy) - 0.5) * 0.012;
  o = vec4(col, 1.0);
}`;

function addCanvas(parent, className, { first = true } = {}) {
  const canvas = document.createElement('canvas');
  canvas.className = className;
  canvas.setAttribute('aria-hidden', 'true');
  if (first) parent.prepend(canvas);
  else parent.append(canvas);
  return canvas;
}

const hex = (value, fallback) => {
  const match = /^#?([0-9a-f]{6})$/i.exec((value || '').trim());
  if (!match) return fallback;
  const n = parseInt(match[1], 16);
  return [(n >> 16) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
};

// How much foil each card level carries: a hint on the first card, the full sheet on the last.
export const FOIL_BY_STAGE = [0.35, 0.55, 0.8, 1];

// How bright the lamps over the pitch story are: up while the cameras are filming.
export function lampsAt(p) {
  const filming = clamp((p - 0.1) / 0.06) * (1 - clamp((p - 0.27) / 0.08));
  const nextGame = clamp((p - 0.86) / 0.06);
  return Math.max(0.25 * (1 - clamp(p / 0.1)), filming, nextGame);
}

export function mountSurfaces(root = document) {
  const mounted = {};

  const find = root.querySelector('[data-find] .scene__sticky');
  if (find) {
    const section = find.closest('[data-find]');
    const canvas = addCanvas(find, 'find__night');
    mounted.night = mountSurface(canvas, NIGHT, {
      max: 0.75, // mist has no fine detail: draw it small and let the browser smooth it
      liteMax: 0.5,
      liteFps: 24,
      uniforms: () => {
        const rect = section.getBoundingClientRect();
        const travel = rect.height - window.innerHeight;
        return { uLamps: lampsAt(travel > 0 ? clamp(-rect.top / travel) : 0) };
      },
    });
    if (mounted.night) section.classList.add('find--night');
  }

  const card = root.querySelector('[data-card-scene] [data-card]');
  if (card) {
    const section = card.closest('[data-card-scene]');
    const canvas = addCanvas(card, 'pc__foil', { first: false });
    let foil = FOIL_BY_STAGE[0];
    const tilt = [0, 0];
    const tint = [0.8, 0.82, 0.82];
    let tintFor = null;
    mounted.foil = mountSurface(canvas, FOIL, {
      max: 2,
      liteMax: 1.5,
      pointerTarget: card,
      uniforms: (state) => {
        const stage = Number(card.dataset.stage) || 0;
        if (tintFor !== stage) {
          tintFor = stage;
          const next = hex(getComputedStyle(card).getPropertyValue('--tier-accent'), tint);
          tint[0] = next[0]; tint[1] = next[1]; tint[2] = next[2];
        }
        foil += ((FOIL_BY_STAGE[stage] ?? 1) - foil) * 0.06;
        // with a mouse the foil follows the lean of the card; otherwise it sways a little
        // and turns with the scroll that levels the card up
        const progress = Number(section.style.getPropertyValue('--card-progress')) || 0;
        const idleX = Math.sin(state.time * 0.45) * 0.28 + (progress * 2 - 1) * 0.5;
        const idleY = Math.cos(state.time * 0.33) * 0.2;
        const on = state.pointerOn;
        const wantX = idleX * (1 - on) + (state.pointer[0] * 2 - 1) * on;
        const wantY = idleY * (1 - on) + (state.pointer[1] * 2 - 1) * on;
        tilt[0] += (wantX - tilt[0]) * 0.12;
        tilt[1] += (wantY - tilt[1]) * 0.12;
        return { uTilt: tilt, uFoil: foil, uTint: tint };
      },
    });
    if (mounted.foil) card.classList.add('pc--foil');
  }

  const closing = root.querySelector('.early-access');
  if (closing) {
    const canvas = addCanvas(closing, 'early-access__contour');
    mounted.contour = mountSurface(canvas, CONTOUR, { max: 1.5, liteMax: 1, liteFps: 24 });
    if (mounted.contour) closing.classList.add('early-access--contour');
  }

  return mounted;
}
