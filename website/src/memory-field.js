// The hero's memory field: a floodlit pitch at night that remembers where everyone ran.
//
// Two WebGL2 passes. The first keeps a small "heat" texture alive from frame to frame:
// every real player from the tracked match, and the visitor's own pointer, burn a trail
// into it, and the trail drifts, spreads and fades. The second draws the pitch in
// perspective from that texture: glowing ground, contour rings, a figure of light on each
// player, floodlights with lens streaks. The lens starts fish-eyed and low (what the
// cameras see) and flattens as the page scrolls (what the player is shown).
//
// No library. If WebGL2 is not there the caller keeps the 2D hero it had before.

import { clamp, lerp, smoothstep } from './modules/timeline.js';
import {
  DOMAIN_SCALE, MAX_PLAYERS, MAX_SEGMENTS,
  fieldCamera, fieldRay, groundToField, rayToGround, trackToGround,
} from './memory-field-model.js';

const VERT = `#version 300 es
in vec2 aPos;
out vec2 vUv;
void main() { vUv = aPos * 0.5 + 0.5; gl_Position = vec4(aPos, 0.0, 1.0); }`;

// Pass 1: the heat texture. r = lime team, g = cyan team, b = the visitor.
const SIM = `#version 300 es
precision highp float;
#define N ${MAX_SEGMENTS}
uniform sampler2D uPrev;
uniform vec2 uTexel;
uniform vec2 uMetres;
uniform float uDt;
uniform float uTime;
uniform vec4 uSeg[N];
uniform vec4 uSegInfo[N];
uniform int uSegCount;
in vec2 vUv;
out vec4 o;

float toSegment(vec2 p, vec2 a, vec2 b) {
  vec2 pa = p - a, ba = b - a;
  float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
  return length(pa - ba * h);
}

void main() {
  // a slow drift, so old trails smear like breath in cold air
  vec2 flow = 0.0045 * vec2(
    sin(vUv.y * 9.0 + uTime * 0.23) + 0.5 * sin(vUv.y * 17.0 - uTime * 0.31),
    cos(vUv.x * 8.0 - uTime * 0.19) + 0.5 * cos(vUv.x * 15.0 + uTime * 0.27));
  vec2 uv = vUv - flow * uDt;
  vec3 c = texture(uPrev, uv).rgb;
  vec3 around = 0.25 * (
    texture(uPrev, uv + vec2(uTexel.x, 0.0)).rgb + texture(uPrev, uv - vec2(uTexel.x, 0.0)).rgb +
    texture(uPrev, uv + vec2(0.0, uTexel.y)).rgb + texture(uPrev, uv - vec2(0.0, uTexel.y)).rgb);
  c = mix(c, around, 1.0 - exp(-uDt * 4.0));
  c *= exp(-uDt / vec3(12.0, 12.0, 14.0));
  c = max(c - 0.0015, 0.0);

  vec2 here = vUv * uMetres;
  for (int i = 0; i < N; i++) {
    if (i >= uSegCount) break;
    vec4 info = uSegInfo[i];
    float d = toSegment(here, uSeg[i].xy * uMetres, uSeg[i].zw * uMetres);
    float amount = info.y * exp(-(d * d) / (info.z * info.z)) * uDt;
    c += amount * vec3(info.x < 0.5, info.x > 0.5 && info.x < 1.5, info.x > 1.5);
  }
  // fade to nothing at the edge of the texture
  vec2 edge = smoothstep(0.0, 0.04, vUv) * smoothstep(0.0, 0.04, 1.0 - vUv);
  o = vec4(min(c, 2.6) * edge.x * edge.y, 1.0);
}`;

// Pass 2: the picture.
const DRAW = `#version 300 es
precision highp float;
#define P ${MAX_PLAYERS}
uniform sampler2D uHeat;
uniform vec2 uRes;
uniform vec2 uTexel;
uniform vec2 uField;      // pitch length, width in metres
uniform float uTime;
uniform float uScroll;
uniform float uIgnite;
uniform float uWide;
uniform vec3 uRo, uFw, uRight, uUp;
uniform float uFocal, uLens;
uniform vec2 uShift;
uniform vec4 uPl[P];      // x, z, team, strength
uniform int uPlCount;
uniform vec3 uBall;       // x, z, strength
uniform vec3 uYou;        // x, z, strength
in vec2 vUv;
out vec4 o;

const vec3 LIME = vec3(0.80, 0.98, 0.45);
const vec3 CYAN = vec3(0.30, 0.86, 1.00);
const vec3 WARM = vec3(1.00, 0.93, 0.78);
const vec3 CHALK = vec3(0.86, 0.93, 0.84);

float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x),
             mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x), f.y);
}

vec3 heatAt(vec2 g) {
  return texture(uHeat, g / (uField * ${DOMAIN_SCALE.toFixed(1)}) + 0.5).rgb;
}

float stroke(float d, float w) {
  float aa = fwidth(d) * 1.2;
  return 1.0 - smoothstep(w - aa, w + aa, abs(d));
}

// chalk markings of a small-sided pitch, in metres from the centre spot
float markings(vec2 g) {
  vec2 half_ = uField * 0.5;
  vec2 q = abs(g) - half_;
  float box = max(q.x, q.y);
  float inside = step(box, 0.06);
  float m = stroke(box, 0.07);
  m = max(m, stroke(g.x, 0.06) * inside);
  m = max(m, stroke(length(g) - 3.0, 0.06));
  m = max(m, 1.0 - smoothstep(0.16, 0.24, length(g)));
  float goal = length(vec2(abs(g.x) - half_.x, g.y)) - 6.0;
  m = max(m, stroke(goal, 0.06) * inside);
  return m;
}

// glow of an upright bar of light standing at foot, as seen along the ray
float figure(vec3 ro, vec3 rd, vec2 foot, float tall, float thick, float tMax) {
  vec2 d2 = rd.xz;
  float s = clamp(dot(foot - ro.xz, d2) / max(dot(d2, d2), 1e-5), 0.0, tMax);
  vec3 c = ro + rd * s;
  float off = length(c.xz - foot);
  float body = exp(-(off * off) / (thick * thick));
  return body * smoothstep(tall, 0.0, c.y) * step(-0.05, c.y);
}

void main() {
  float asp = uRes.x / uRes.y;
  vec2 ndc = vUv * 2.0 - 1.0;
  vec2 uv = vec2(ndc.x * asp, ndc.y) - uShift;
  uv *= 1.0 + uLens * dot(uv, uv);
  vec3 rd = normalize(uFw * uFocal + uRight * uv.x + uUp * uv.y);
  vec3 ro = uRo;

  vec3 col = vec3(0.0);
  float tHit = 140.0;
  vec3 fog = vec3(0.0012, 0.0034, 0.0024);

  if (rd.y < -0.0005) {
    tHit = min(-ro.y / rd.y, 140.0);
    vec2 g = (ro + rd * tHit).xz;
    vec2 half_ = uField * 0.5;

    vec3 heat = heatAt(g);
    float e = 0.45;
    vec3 hx = heatAt(g + vec2(e, 0.0));
    vec3 hz = heatAt(g + vec2(0.0, e));
    float h = heat.r + heat.g + heat.b * 1.2;
    vec2 slope = vec2((hx.r + hx.g + hx.b * 1.2) - h, (hz.r + hz.g + hz.b * 1.2) - h) / e;

    // turf: mown stripes, a little grain close up, darker beyond the touchline
    vec2 q = abs(g) - half_;
    float onPitch = 1.0 - smoothstep(-0.05, 0.05, max(q.x, q.y));
    float stripe = step(0.5, fract((g.x + half_.x) / (uField.x / 10.0)));
    float near = exp(-tHit * 0.035);
    float grain = mix(0.5, noise(g * 9.0), near) * mix(0.5, noise(g * 31.0), near) * 4.0;
    vec3 turf = vec3(0.0035, 0.0115, 0.0058) * (0.55 + 0.45 * onPitch) * (0.85 + 0.3 * stripe * onPitch) * (0.6 + 0.4 * grain);

    // four floodlights on masts at the corners
    vec3 n = normalize(vec3(-slope.x * 1.6, 1.0, -slope.y * 1.6) + vec3(noise(g * 14.0) - 0.5, 0.0, noise(g * 14.0 + 7.0) - 0.5) * 0.10 * near);
    vec3 pos = vec3(g.x, 0.0, g.y);
    float lit = 0.0, shine = 0.0;
    for (int i = 0; i < 4; i++) {
      vec3 lp = vec3((i < 2 ? -1.0 : 1.0) * (half_.x + 5.0), 13.0, ((i == 0 || i == 2) ? -1.0 : 1.0) * (half_.y + 5.0));
      vec3 l = lp - pos;
      float d2 = dot(l, l);
      l *= inversesqrt(d2);
      float fall = 260.0 / (160.0 + d2);
      lit += max(dot(n, l), 0.0) * fall;
      shine += pow(max(dot(n, normalize(l - rd)), 0.0), 60.0) * fall;
    }
    col = turf * (0.35 + 2.6 * lit) + vec3(0.55, 0.75, 0.6) * shine * 0.035;

    // chalk, bent a little by the heat lying on it
    float chalk = markings(g + slope * 0.9);
    col += CHALK * chalk * (0.035 + 0.075 * lit) * (1.0 + uIgnite * 1.2);

    // the memory itself
    float hot = 1.0 + uIgnite * 0.9;
    vec3 glow = LIME * heat.r * (0.30 + 0.75 * heat.r)
              + CYAN * heat.g * (0.26 + 0.70 * heat.g)
              + WARM * heat.b * (0.45 + 1.10 * heat.b);
    glow = mix(glow, LIME * dot(glow, vec3(0.45)), uIgnite * 0.7);
    col += glow * hot * 0.55;

    // contour rings: the same plates the player card is built from
    float levels = h * 5.0;
    float ring = 1.0 - smoothstep(0.0, fwidth(levels) * 1.6 + 0.02, abs(fract(levels - 0.5) - 0.5));
    ring *= smoothstep(0.12, 0.3, h) * smoothstep(90.0, 20.0, tHit);
    vec3 ringCol = mix(mix(LIME, CYAN, clamp(heat.g / max(h, 1e-3), 0.0, 1.0)), WARM, clamp(heat.b * 1.2 / max(h, 1e-3), 0.0, 1.0));
    col += ringCol * ring * (0.34 + uIgnite * 0.5);

    // ball, and feet
    float bd = length(g - uBall.xy);
    col += vec3(1.0) * uBall.z * (exp(-bd * bd / 0.05) * 1.6 + exp(-bd * bd / 0.9) * 0.18);
    for (int i = 0; i < P; i++) {
      if (i >= uPlCount) break;
      vec4 pl = uPl[i];
      float pd = length(g - pl.xy);
      vec3 pc = pl.z < 0.5 ? CYAN : (pl.z < 1.5 ? LIME : CHALK);
      col += pc * pl.w * (exp(-pd * pd / 0.10) * 1.1 + exp(-pd * pd / 1.6) * 0.16);
    }
    // the visitor: a ring on the ground under the light
    float yd = length(g - uYou.xy);
    col += WARM * uYou.z * (stroke(yd - (0.9 + 0.12 * sin(uTime * 3.0)), 0.035) * 0.9 + exp(-yd * yd / 0.5) * 0.35);

    col = mix(fog, col, exp(-tHit * 0.013));
  } else {
    // night above the far touchline
    float horizon = exp(-rd.y * 9.0);
    col = fog * (0.4 + 1.4 * horizon) + vec3(0.004, 0.011, 0.007) * horizon * horizon;
  }

  // figures of light standing where the players are
  for (int i = 0; i < P; i++) {
    if (i >= uPlCount) break;
    vec4 pl = uPl[i];
    vec3 pc = pl.z < 0.5 ? CYAN : (pl.z < 1.5 ? LIME : CHALK);
    col += pc * pl.w * figure(ro, rd, pl.xy, 2.0, 0.17, tHit) * 0.85;
  }
  // and one taller, warmer beam on you
  float beam = figure(ro, rd, uYou.xy, 9.0, 0.22, tHit);
  float halo = figure(ro, rd, uYou.xy, 6.0, 0.9, tHit);
  col += WARM * uYou.z * (beam * 1.25 + halo * 0.12);

  // floodlights: glare and a horizontal lens streak
  vec2 half_ = uField * 0.5;
  for (int i = 0; i < 4; i++) {
    vec3 lp = vec3((i < 2 ? -1.0 : 1.0) * (half_.x + 5.0), 13.0, ((i == 0 || i == 2) ? -1.0 : 1.0) * (half_.y + 5.0));
    vec3 toL = lp - ro;
    float dist = length(toL);
    vec3 v = toL / dist;
    float facing = step(0.0, dot(v, uFw));
    float seen = step(dist, tHit + 0.5);
    vec3 dlt = rd - v;
    float dx = dot(dlt, uRight), dy = dot(dlt, uUp);
    float r2 = dx * dx + dy * dy;
    float glare = 0.00010 / (r2 + 0.00006) + 0.0016 / (r2 * 30.0 + 0.04);
    float streak = exp(-dy * dy * 9000.0) * exp(-dx * dx * 16.0) * 0.16;
    float flicker = 0.93 + 0.07 * noise(vec2(uTime * 1.7, float(i) * 9.0));
    col += vec3(0.86, 1.0, 0.88) * (glare + streak * (1.0 - uScroll)) * facing * seen * flicker * (0.55 + 0.45 * uWide) * (1.0 - 0.6 * uScroll);
    // the mast under the lamp
    vec2 d2 = rd.xz;
    float s = clamp(dot(lp.xz - ro.xz, d2) / max(dot(d2, d2), 1e-5), 0.0, tHit);
    vec3 c = ro + rd * s;
    float off = length(c.xz - lp.xz);
    col = mix(col, vec3(0.0), (1.0 - smoothstep(0.08, 0.16, off)) * step(c.y, 13.0) * step(0.0, c.y) * 0.75);
  }

  // room for the headline, a vignette, film grain
  float reading = mix(1.0, smoothstep(-1.15, 0.25, ndc.x) * 0.72 + 0.28, uWide);
  reading = mix(reading, smoothstep(1.05, -0.2, ndc.y) * 0.55 + 0.45, 1.0 - uWide);
  col *= mix(reading, 1.0, uIgnite * 0.25);
  col *= 1.0 - 0.42 * dot(ndc, ndc) * 0.5;
  col = 1.0 - exp(-col * 1.55);
  col = pow(col, vec3(0.4545));
  col += (hash(gl_FragCoord.xy + fract(uTime) * 61.0) - 0.5) * 0.035;
  o = vec4(max(col, 0.0), 1.0);
}`;

function compile(gl, type, source) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    throw new Error(gl.getShaderInfoLog(shader) || 'shader did not compile');
  }
  return shader;
}

function link(gl, fragment) {
  const program = gl.createProgram();
  gl.attachShader(program, compile(gl, gl.VERTEX_SHADER, VERT));
  gl.attachShader(program, compile(gl, gl.FRAGMENT_SHADER, fragment));
  gl.bindAttribLocation(program, 0, 'aPos');
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    throw new Error(gl.getProgramInfoLog(program) || 'program did not link');
  }
  const uniforms = {};
  const count = gl.getProgramParameter(program, gl.ACTIVE_UNIFORMS);
  for (let i = 0; i < count; i += 1) {
    const name = gl.getActiveUniform(program, i).name.replace(/\[0\]$/, '');
    uniforms[name] = gl.getUniformLocation(program, name);
  }
  return { program, uniforms };
}

export class MemoryField {
  constructor(canvas, data, { hero = canvas.closest('[data-hero-story]') } = {}) {
    const gl = canvas.getContext('webgl2', { antialias: false, alpha: false, powerPreference: 'high-performance' });
    if (!gl) throw new Error('WebGL2 is not available');
    this.canvas = canvas;
    this.gl = gl;
    this.hero = hero;
    this.meta = data.meta;
    this.field = data.meta.field;
    this.players = data.players;
    this.ball = data.ball;

    this.reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    this.lite = window.matchMedia('(pointer: coarse)').matches;
    this.scale = this.lite ? 1 : Math.min(window.devicePixelRatio || 1, 1.5);
    this.slow = 0;

    this.sim = link(gl, SIM);
    this.draw = link(gl, DRAW);

    const quad = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, quad);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

    // half-float heat where the device can render to it, bytes otherwise
    const float = Boolean(gl.getExtension('EXT_color_buffer_float') || gl.getExtension('EXT_color_buffer_half_float'));
    this.simW = this.lite ? 192 : 320;
    this.simH = Math.round(this.simW * (this.field.width_m / this.field.length_m));
    this.targets = [0, 1].map(() => {
      const texture = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, texture);
      if (float) gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, this.simW, this.simH, 0, gl.RGBA, gl.HALF_FLOAT, null);
      else gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, this.simW, this.simH, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      const framebuffer = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0);
      if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) throw new Error('heat texture is not renderable');
      gl.clearColor(0, 0, 0, 1);
      gl.clear(gl.COLOR_BUFFER_BIT);
      return { texture, framebuffer };
    });
    this.front = 0;

    this.segments = new Float32Array(MAX_SEGMENTS * 4);
    this.segmentInfo = new Float32Array(MAX_SEGMENTS * 4);
    this.playerUniform = new Float32Array(MAX_PLAYERS * 4);
    this.last = new Map(); // gid -> last field position
    this.lastKf = -1;

    this.t = 8; // start a few seconds into the match, with everyone on the pitch
    this.clock = 0;
    this.lastTime = 0;
    this.raf = null;
    this.scroll = 0;
    this.pointer = { x: 0, y: 0, sx: 0, sy: 0, on: 0, seen: false, clientX: 0, clientY: 0, ground: null, lastField: null };
    this.rect = canvas.getBoundingClientRect();

    this.onPointer = (event) => {
      this.pointer.clientX = event.clientX;
      this.pointer.clientY = event.clientY;
      this.pointer.seen = true;
      this.pointer.lastMove = performance.now();
      if (!this.hero?.classList.contains('has-moved')) this.hero?.classList.add('has-moved');
    };
    this.onLeave = () => { this.pointer.seen = false; };
    this.onScroll = () => { this.measure(); if (this.reduced) this.render(0); };
    this.onLost = (event) => { event.preventDefault(); this.pause(); };
    window.addEventListener('pointermove', this.onPointer, { passive: true });
    window.addEventListener('pointerdown', this.onPointer, { passive: true });
    document.documentElement.addEventListener('pointerleave', this.onLeave, { passive: true });
    window.addEventListener('scroll', this.onScroll, { passive: true });
    canvas.addEventListener('webglcontextlost', this.onLost);

    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(canvas);
    this.io = new IntersectionObserver((entries) => {
      if (entries[0].isIntersecting) this.play();
      else this.pause();
    }, { threshold: 0.02 });
    this.io.observe(canvas);

    this.resize();
    // a still page still gets a pitch with a history on it
    this.warm(this.reduced ? 360 : 150);
    this.render(0);
  }

  measure() {
    this.rect = this.canvas.getBoundingClientRect();
    if (this.hero) {
      const travel = Math.max(this.hero.offsetHeight - window.innerHeight, 1);
      this.scroll = clamp(-this.hero.getBoundingClientRect().top / travel);
    }
  }

  resize() {
    this.measure();
    const w = Math.max(2, Math.round(this.rect.width * this.scale));
    const h = Math.max(2, Math.round(this.rect.height * this.scale));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
    if (!this.raf) this.render(0);
  }

  play() {
    if (this.raf || this.reduced || this.gl.isContextLost()) return;
    this.lastTime = performance.now();
    const tick = (now) => {
      this.raf = requestAnimationFrame(tick);
      const elapsed = now - this.lastTime;
      if (this.lite && elapsed < 30) return; // phones: 30 frames a second is plenty here
      const dt = Math.max(0, Math.min(elapsed / 1000, 0.05));
      this.lastTime = now;
      this.render(dt);
      this.watchSpeed(elapsed);
    };
    this.raf = requestAnimationFrame(tick);
  }

  pause() {
    if (this.raf) cancelAnimationFrame(this.raf);
    this.raf = null;
  }

  // If the machine cannot keep up, draw fewer pixels rather than drop frames.
  watchSpeed(elapsed) {
    if (this.lite || this.scale <= 0.6) return;
    this.slow = elapsed > 24 ? this.slow + 1 : Math.max(0, this.slow - 0.25);
    if (this.slow > 45) {
      this.slow = 0;
      this.scale = Math.max(0.6, this.scale * 0.8);
      this.resize();
    }
  }

  kfAt(t) {
    const f = Math.max(0, Math.min(t * this.meta.kf_hz, this.meta.n_kf - 1.001));
    const i0 = Math.floor(f);
    return { i0, i1: Math.min(i0 + 1, this.meta.n_kf - 1), u: smoothstep(f - i0) };
  }

  // Everyone's position now, written into the uniforms; returns how many trail segments.
  step(dt) {
    const previous = this.t;
    this.t = (this.t + dt) % this.meta.duration_s;
    if (this.t < previous) this.last.clear(); // the clip loops: nobody teleports a trail

    const { i0, i1, u } = this.kfAt(this.t);
    const next = new Map(this.players[i1].map((p) => [p[0], p]));
    const seen = new Set();
    let segments = 0;
    let count = 0;
    for (const p of this.players[i0]) {
      if (count >= MAX_PLAYERS) break;
      const q = next.get(p[0]);
      const ground = trackToGround(q ? lerp(p[2], q[2], u) : p[2], q ? lerp(p[3], q[3], u) : p[3], this.field);
      const at = groundToField(ground, this.field);
      const before = this.last.get(p[0]) || at;
      this.last.set(p[0], at);
      seen.add(p[0]);
      this.playerUniform.set([ground[0], ground[1], p[1], 1], count * 4);
      count += 1;
      if (segments < MAX_SEGMENTS - 1 && Math.hypot(at[0] - before[0], at[1] - before[1]) < 0.12) {
        this.segments.set([before[0], before[1], at[0], at[1]], segments * 4);
        // keepers barely move: let them glow less than the outfield players
        this.segmentInfo.set([p[1] === 0 ? 1 : 0, p[1] === 2 ? 0.7 : 1.9, 0.8, 0], segments * 4);
        segments += 1;
      }
    }
    for (const gid of this.last.keys()) if (!seen.has(gid)) this.last.delete(gid);
    this.playerCount = count;

    const b0 = this.ball[i0];
    const b1 = this.ball[i1];
    if (b0 || b1) {
      const b = b0 && b1 ? [lerp(b0[0], b1[0], u), lerp(b0[1], b1[1], u)] : b0 || b1;
      this.ballGround = [...trackToGround(b[0], b[1], this.field), 1];
    } else {
      this.ballGround = [0, 0, 0];
    }
    return segments;
  }

  // The visitor: where the pointer's ray meets the ground, and the trail it leaves.
  you(camera, aspect, dt, segments) {
    const pointer = this.pointer;
    const inside = pointer.seen
      && pointer.clientY >= this.rect.top && pointer.clientY <= this.rect.bottom
      && pointer.clientX >= this.rect.left && pointer.clientX <= this.rect.right;
    // a touch is a moment, not a hover: let the light linger, then leave
    const fresh = !this.lite || performance.now() - (pointer.lastMove || 0) < 900;
    let ground = null;
    if (inside && fresh && this.rect.width && this.rect.height) {
      const nx = ((pointer.clientX - this.rect.left) / this.rect.width) * 2 - 1;
      const ny = 1 - ((pointer.clientY - this.rect.top) / this.rect.height) * 2;
      pointer.x = nx;
      pointer.y = ny;
      ground = rayToGround(camera, fieldRay(camera, nx, ny, aspect), 90);
    }
    const ease = 1 - Math.exp(-dt * 6);
    pointer.on += ((ground ? 1 : 0) - pointer.on) * (dt ? ease : 1);
    if (!ground) {
      pointer.lastField = null;
      return segments;
    }
    pointer.ground = pointer.ground
      ? [lerp(pointer.ground[0], ground[0], dt ? 1 - Math.exp(-dt * 14) : 1), lerp(pointer.ground[1], ground[1], dt ? 1 - Math.exp(-dt * 14) : 1)]
      : ground;
    const at = groundToField(pointer.ground, this.field);
    const before = pointer.lastField || at;
    pointer.lastField = at;
    if (segments < MAX_SEGMENTS) {
      this.segments.set([before[0], before[1], at[0], at[1]], segments * 4);
      this.segmentInfo.set([2, 5.5, 0.75, 0], segments * 4);
      segments += 1;
    }
    return segments;
  }

  simulate(dt, segments) {
    const { gl, sim } = this;
    const source = this.targets[this.front];
    const target = this.targets[1 - this.front];
    gl.bindFramebuffer(gl.FRAMEBUFFER, target.framebuffer);
    gl.viewport(0, 0, this.simW, this.simH);
    gl.useProgram(sim.program);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, source.texture);
    gl.uniform1i(sim.uniforms.uPrev, 0);
    gl.uniform2f(sim.uniforms.uTexel, 1 / this.simW, 1 / this.simH);
    gl.uniform2f(sim.uniforms.uMetres, this.field.length_m * DOMAIN_SCALE, this.field.width_m * DOMAIN_SCALE);
    gl.uniform1f(sim.uniforms.uDt, dt);
    gl.uniform1f(sim.uniforms.uTime, this.clock);
    gl.uniform4fv(sim.uniforms.uSeg, this.segments);
    gl.uniform4fv(sim.uniforms.uSegInfo, this.segmentInfo);
    gl.uniform1i(sim.uniforms.uSegCount, segments);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    this.front = 1 - this.front;
  }

  // Run the match forward without drawing, so the pitch already has a history.
  warm(steps) {
    for (let i = 0; i < steps; i += 1) {
      this.clock += 1 / 30;
      this.simulate(1 / 30, this.step(1 / 30));
    }
  }

  render(dt) {
    const { gl, draw } = this;
    if (gl.isContextLost() || !this.canvas.width) return;
    this.clock += dt;
    const aspect = this.canvas.width / this.canvas.height;
    const pointer = this.pointer;
    pointer.sx += (pointer.x * pointer.on - pointer.sx) * (1 - Math.exp(-dt * 2.5));
    pointer.sy += (pointer.y * pointer.on - pointer.sy) * (1 - Math.exp(-dt * 2.5));
    const camera = fieldCamera({ p: this.scroll, aspect, time: this.clock, pointerX: pointer.sx, pointerY: pointer.sy });

    if (dt > 0) {
      let segments = this.step(dt);
      segments = this.you(camera, aspect, dt, segments);
      this.simulate(dt, segments);
    }

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.useProgram(draw.program);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.targets[this.front].texture);
    const u = draw.uniforms;
    gl.uniform1i(u.uHeat, 0);
    gl.uniform2f(u.uRes, this.canvas.width, this.canvas.height);
    gl.uniform2f(u.uField, this.field.length_m, this.field.width_m);
    gl.uniform1f(u.uTime, this.clock);
    gl.uniform1f(u.uScroll, this.scroll);
    gl.uniform1f(u.uIgnite, smoothstep((this.scroll - 0.72) / 0.18));
    gl.uniform1f(u.uWide, aspect >= 1 ? 1 : 0);
    gl.uniform3fv(u.uRo, camera.ro);
    gl.uniform3fv(u.uFw, camera.fw);
    gl.uniform3fv(u.uRight, camera.right);
    gl.uniform3fv(u.uUp, camera.up);
    gl.uniform1f(u.uFocal, camera.focal);
    gl.uniform1f(u.uLens, camera.lens);
    gl.uniform2fv(u.uShift, camera.shift);
    gl.uniform4fv(u.uPl, this.playerUniform);
    gl.uniform1i(u.uPlCount, this.playerCount || 0);
    gl.uniform3fv(u.uBall, this.ballGround || [0, 0, 0]);
    gl.uniform3f(u.uYou, pointer.ground?.[0] ?? 0, pointer.ground?.[1] ?? 0, pointer.on);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  destroy() {
    this.pause();
    this.io.disconnect();
    this.resizeObserver.disconnect();
    window.removeEventListener('pointermove', this.onPointer);
    window.removeEventListener('pointerdown', this.onPointer);
    document.documentElement.removeEventListener('pointerleave', this.onLeave);
    window.removeEventListener('scroll', this.onScroll);
    this.canvas.removeEventListener('webglcontextlost', this.onLost);
  }
}

// Mount the shader hero on the canvas. Returns the scene, or null when this browser
// cannot run it; the canvas is then swapped for a clean copy the 2D hero can use (a
// canvas that has handed out a WebGL context can never give a 2D one).
export function mountMemoryField(canvas, data) {
  const hero = canvas.closest('[data-hero-story]');
  try {
    const scene = new MemoryField(canvas, data, { hero });
    hero?.classList.add('hero-story--field');
    return scene;
  } catch (error) {
    console.warn('Skillytics: shader hero unavailable, using the drawing instead.', error);
    const clean = canvas.cloneNode(false);
    canvas.replaceWith(clean);
    return null;
  }
}
