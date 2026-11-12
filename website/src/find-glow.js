// The light on the pitch in steps 04–06 of the match story.
//
// find.js still draws the pitch, the players and the words. This layer sits over that
// drawing (blended with "screen", so it only ever adds light) and shows what a line
// drawing cannot:
//   04  where you were, as heat that builds along your path and settles into contour
//       rings, and the open space on the pitch at that moment, as cool dotted ground
//   05  the ground each defender covers, the pocket between them, and the run into it as
//       light flowing along the route
//   06  the same pocket and run on the turf once the camera is back down, and a ripple
//       when the ball comes back
// Everything is worked out in metres on the pitch and placed with the same projection
// find.js draws with, so it stays on the turf while the camera moves.

import { mountSurface, NOISE } from './shader-surface.js';

const OTHERS = 16;
const RIVALS = 4;
const LINE = 24;
const HEAT_W = 192;

const FRAG = `#version 300 es
precision highp float;
uniform vec2 uRes;
uniform float uTime;
uniform float uScale;
uniform vec2 uA, uBx, uCy;
uniform vec4 uBounds;
uniform sampler2D uHeat;
uniform float uHeatOn;
uniform vec3 uHead;
uniform vec2 uOthers[${OTHERS}];
uniform int uOtherCount;
uniform float uSpaces;
uniform vec2 uRivals[${RIVALS}];
uniform int uRivalCount;
uniform float uCover;
uniform vec4 uPocket;
uniform float uPocketOn;
uniform vec2 uLine[${LINE}];
uniform int uLineCount;
uniform float uLineOn;
uniform float uLineDash;
uniform vec3 uShock;
in vec2 vUv;
out vec4 o;
${NOISE}

const vec3 LIME = vec3(0.796, 0.980, 0.451);
const vec3 COOL = vec3(0.62, 0.90, 0.98);
const vec3 CHALK = vec3(0.80, 0.86, 0.78);

float stroke(float d, float w, float aa) { return 1.0 - smoothstep(w, w + aa, abs(d)); }

void main() {
  // screen pixel -> metres on the pitch
  vec2 px = vec2(gl_FragCoord.x, uRes.y - gl_FragCoord.y) / uScale;
  vec2 d = px - uA;
  float det = uBx.x * uCy.y - uCy.x * uBx.y;
  vec2 g = vec2(d.x * uCy.y - uCy.x * d.y, uBx.x * d.y - d.x * uBx.y) / det;
  float aa = length(fwidth(g)) * 1.2;

  vec2 lo = g - uBounds.xy, hi = uBounds.zw - g;
  float edge = min(min(lo.x, lo.y), min(hi.x, hi.y));
  float inside = smoothstep(0.0, 0.4, edge);
  vec3 col = vec3(0.0);

  // 04: where you were
  float h = 0.0;
  if (uHeatOn > 0.001) {
    h = texture(uHeat, lo / (uBounds.zw - uBounds.xy)).r * 1.5 * inside;
    col += LIME * h * (0.24 + 0.24 * h) * uHeatOn;
    float lv = h * 6.0 + 0.5;
    float ring = 1.0 - smoothstep(0.0, fwidth(lv) * 1.5 + 0.02, abs(fract(lv) - 0.5));
    col += LIME * ring * smoothstep(0.1, 0.3, h) * 0.42 * uHeatOn;
  }
  float hd = length(g - uHead.xy);
  col += LIME * uHead.z * (exp(-hd * hd / 2.2) * 0.55 + stroke(hd - (1.5 + 0.2 * sin(uTime * 3.0)), 0.04, aa) * 0.7);

  // 04: the open space at that moment: ground further than a few strides from anyone
  if (uSpaces > 0.001) {
    float nearest = 1e3;
    for (int i = 0; i < ${OTHERS}; i++) {
      if (i >= uOtherCount) break;
      nearest = min(nearest, length(g - uOthers[i]));
    }
    float open = smoothstep(3.8, 6.0, nearest) * smoothstep(0.3, 2.6, edge);
    vec2 cell = fract(g / 0.95) - 0.5;
    float dots = 1.0 - smoothstep(0.10, 0.10 + aa * 1.2 + 0.04, length(cell));
    float breathe = 0.8 + 0.2 * sin(uTime * 1.2 + nearest * 0.6);
    col += COOL * uSpaces * open * (0.05 + 0.30 * dots * breathe);
    // where your path crossed open ground: space you found
    col += vec3(1.0, 1.0, 0.92) * uSpaces * open * h * 0.55;
  }

  // 05–06: the ground each defender covers...
  if (uCover > 0.001) {
    for (int i = 0; i < ${RIVALS}; i++) {
      if (i >= uRivalCount) break;
      float r = length(g - uRivals[i]);
      float hatch = 0.5 + 0.5 * sin((g.x + g.y) * 7.0);
      col += CHALK * uCover * ((1.0 - smoothstep(2.3, 3.1, r)) * (0.03 + 0.035 * hatch) + stroke(r - 3.1, 0.03, aa) * 0.13);
    }
  }
  // ...and the pocket between them
  if (uPocketOn > 0.001) {
    vec2 q = (g - uPocket.xy) / uPocket.zw;
    float e = length(q) + 0.10 * (noise(g * 0.55 + uTime * 0.25) - 0.5);
    float fill = 1.0 - smoothstep(0.25, 1.05, e);
    float lv = e * 3.0 + uTime * 0.45;
    float rings = (1.0 - smoothstep(0.0, fwidth(lv) * 1.5 + 0.03, abs(fract(lv) - 0.5))) * (1.0 - smoothstep(0.9, 1.05, e));
    float rim = stroke(e - 1.0, 0.012, fwidth(e) * 1.5);
    col += LIME * uPocketOn * (fill * 0.20 + rings * 0.20 * (0.4 + 0.6 * e) + rim * 0.55);
  }

  // the run: light flowing along the route
  if (uLineOn > 0.001 && uLineCount > 1) {
    float best = 1e3, at = 0.0, walked = 0.0;
    for (int i = 0; i < ${LINE} - 1; i++) {
      if (i >= uLineCount - 1) break;
      vec2 a = uLine[i], b = uLine[i + 1];
      vec2 pa = g - a, ba = b - a;
      float len = length(ba);
      float t = clamp(dot(pa, ba) / max(len * len, 1e-5), 0.0, 1.0);
      float dist = length(pa - ba * t);
      if (dist < best) { best = dist; at = walked + t * len; }
      walked += len;
    }
    float flow = mix(1.0, smoothstep(0.35, 0.5, fract(at / 1.6 - uTime * 0.8)), uLineDash);
    float lead = smoothstep(walked - 3.0, walked, at);
    col += LIME * uLineOn * (stroke(best, 0.10, aa) * (0.55 + 0.45 * flow) + exp(-best * best / 0.7) * (0.16 + 0.30 * flow * (0.5 + lead)));
  }

  // 06: the ball comes back: ripples on the turf round you
  if (uShock.z > 0.001) {
    float r = length(g - uShock.xy);
    for (int i = 0; i < 2; i++) {
      float phase = fract(uTime * 0.55 + float(i) * 0.5);
      col += LIME * uShock.z * stroke(r - (1.1 + phase * 4.4), 0.06, aa) * (1.0 - phase) * 0.8;
    }
    col += LIME * uShock.z * exp(-r * r / 3.0) * 0.35;
  }

  o = vec4(col, 1.0);
}`;

// A soft round stamp, drawn once per keyframe of the path: where the player lingers the
// stamps pile up, which is what makes dwell hotter than a sprint through.
function stampSprite(radius) {
  const sprite = document.createElement('canvas');
  sprite.width = radius * 2;
  sprite.height = radius * 2;
  const ctx = sprite.getContext('2d');
  const gradient = ctx.createRadialGradient(radius, radius, 0, radius, radius, radius);
  gradient.addColorStop(0, 'rgba(255,255,255,0.034)');
  gradient.addColorStop(0.5, 'rgba(255,255,255,0.012)');
  gradient.addColorStop(1, 'rgba(255,255,255,0)');
  ctx.fillStyle = gradient;
  ctx.fillRect(0, 0, radius * 2, radius * 2);
  return sprite;
}

// Reduce a polyline to at most `max` points, keeping both ends.
export function thin(points, max = LINE) {
  if (points.length <= max) return points;
  return Array.from({ length: max }, (_, i) => points[Math.round((i * (points.length - 1)) / (max - 1))]);
}

// Mount the layer over the find scene's canvas. Returns { frame(state) } for find.js to
// call whenever what it draws changes, or null without WebGL2 (find.js then draws its
// own lines exactly as before).
export function mountFindGlow(section) {
  const under = section.querySelector('[data-find-canvas]');
  if (!under) return null;
  const canvas = document.createElement('canvas');
  canvas.className = 'find__glow';
  canvas.setAttribute('aria-hidden', 'true');
  under.after(canvas);
  const layer = mountGlow(canvas);
  if (layer) section.classList.add('find--glow');
  return layer;
}

// The layer itself, on any canvas laid over a drawing of the pitch. `frame(state)` takes
// the projection (a, bx, cy: where the pitch origin and one metre each way land on
// screen), the bounds in metres, and whatever should be lit.
export function mountGlow(canvas) {
  let state = null;
  const heat = document.createElement('canvas');
  const heatCtx = heat.getContext('2d');
  let heatFor = '';
  let heatUpTo = -1;
  let heatDirty = false;
  let texture = null;
  let sprite = null;
  const others = new Float32Array(OTHERS * 2);
  const rivals = new Float32Array(RIVALS * 2);
  const line = new Float32Array(LINE * 2);
  const fill = (target, points, max) => {
    const count = Math.min(points.length, max);
    for (let i = 0; i < count; i += 1) {
      target[i * 2] = points[i][0];
      target[i * 2 + 1] = points[i][1];
    }
    return count;
  };

  // Bring the heat picture up to keyframe `upTo`: add stamps going forward, start again
  // going back.
  function paintHeat({ id, points, upTo }, bounds) {
    const w = bounds.x1 - bounds.x0;
    const hgt = bounds.y1 - bounds.y0;
    const key = `${id}|${w.toFixed(2)}x${hgt.toFixed(2)}`;
    const perMetre = HEAT_W / w;
    if (key !== heatFor) {
      heatFor = key;
      heat.width = HEAT_W;
      heat.height = Math.round(hgt * perMetre);
      sprite = stampSprite(Math.round(2.3 * perMetre));
      heatUpTo = -1;
    }
    if (upTo === heatUpTo) return;
    if (upTo < heatUpTo) {
      heatCtx.clearRect(0, 0, heat.width, heat.height);
      heatUpTo = -1;
    }
    if (heatUpTo < 0) {
      heatCtx.fillStyle = '#000';
      heatCtx.fillRect(0, 0, heat.width, heat.height);
    }
    heatCtx.globalCompositeOperation = 'lighter';
    const half = sprite.width / 2;
    for (const point of points) {
      if (point.kf <= heatUpTo) continue;
      if (point.kf > upTo) break;
      heatCtx.drawImage(sprite, (point.x - bounds.x0) * perMetre - half, (point.y - bounds.y0) * perMetre - half);
    }
    heatCtx.globalCompositeOperation = 'source-over';
    heatUpTo = upTo;
    heatDirty = true;
  }

  const surface = mountSurface(canvas, FRAG, {
    max: 1.25,
    liteMax: 1,
    liteFps: 30,
    uniforms: () => {
      if (!state || !state.active) return null;
      const s = state;
      return {
        uScale: canvas.width / Math.max(1, canvas.getBoundingClientRect().width),
        uA: s.a,
        uBx: s.bx,
        uCy: s.cy,
        uBounds: [s.bounds.x0, s.bounds.y0, s.bounds.x1, s.bounds.y1],
        uHeatOn: s.heat ? s.heat.amount : 0,
        uHead: s.head || [0, 0, 0],
        uSpaces: s.spaces || 0,
        uCover: s.cover || 0,
        uPocket: s.pocket ? [...s.pocket.at, ...s.pocket.r] : [0, 0, 1, 1],
        uPocketOn: s.pocket ? s.pocket.amount : 0,
        uLineOn: s.line ? s.line.amount : 0,
        uLineDash: s.line && s.line.dashed ? 1 : 0,
        uShock: s.shock || [0, 0, 0],
      };
    },
    onDraw: (gl, at) => {
      const s = state;
      if (!texture) {
        texture = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, texture);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4));
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      }
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, texture);
      if (heatDirty && heat.width) {
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, heat);
        heatDirty = false;
      }
      gl.uniform1i(at('uHeat'), 0);
      gl.uniform1i(at('uOtherCount'), fill(others, s.others || [], OTHERS));
      gl.uniform2fv(at('uOthers'), others);
      gl.uniform1i(at('uRivalCount'), fill(rivals, s.rivals || [], RIVALS));
      gl.uniform2fv(at('uRivals'), rivals);
      gl.uniform1i(at('uLineCount'), fill(line, s.line ? thin(s.line.points) : [], LINE));
      gl.uniform2fv(at('uLine'), line);
    },
  });
  if (!surface) return null;

  return {
    frame(next) {
      state = next;
      if (next.active && next.heat) paintHeat(next.heat, next.bounds);
      // nothing animates for visitors who asked for less motion: draw each change once
      if (surface.state.reduced || !next.active) surface.render(0);
    },
  };
}
