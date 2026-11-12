import type { Field } from "../data/types";

// The light your game leaves on the turf.
//
// When Find yourself lays your whole game out on the pitch, the line alone says where you
// went. This layer says where you *were*: every second of the trail warms the ground under
// it, so the places you held glow and settle into contour rings (the same rings your
// Passport card is drawn from), while a sprint through leaves only a faint streak.
//
// It is one small WebGL2 pass on its own canvas, laid over the pitch with "screen" so it
// can only add light. It draws on demand (no loop of its own), and without WebGL2 it is
// simply not there: the arrival is the 2D drawing it always was.

const HEAT_W = 192;
/** how much one second on the same spot warms it (0..1 of a full-bright texel) */
const WARMTH_PER_S = 0.1;
/** the radius of ground one moment warms, metres */
const REACH_M = 2.3;

/** lime: you, on every pitch */
const YOU: [number, number, number] = [0.843, 1.0, 0.325];

const VERT = `#version 300 es
in vec2 aPos;
void main() { gl_Position = vec4(aPos, 0.0, 1.0); }`;

const FRAG = `#version 300 es
precision highp float;
uniform vec2 uRes;
uniform float uScale;   // canvas pixels per CSS pixel
uniform vec3 uView;     // pitch origin x, y and pixels per metre, CSS pixels
uniform vec2 uField;    // length, width in metres
uniform sampler2D uHeat;
uniform float uAmount;
uniform float uGain;
uniform vec3 uTint;
uniform float uRings;
uniform float uCurve;
out vec4 o;
void main() {
  vec2 px = vec2(gl_FragCoord.x, uRes.y - gl_FragCoord.y) / uScale;
  vec2 g = (px - uView.xy) / uView.z;
  vec2 lo = g, hi = uField - g;
  float edge = min(min(lo.x, lo.y), min(hi.x, hi.y));
  float inside = smoothstep(-0.2, 0.6, edge);
  float h = min(pow(texture(uHeat, g / uField).r, uCurve) * uGain, 1.5) * inside;
  vec3 col = uTint * h * (0.20 + 0.24 * h);
  float lv = h * 6.0 + 0.5;
  float ring = 1.0 - smoothstep(0.0, fwidth(lv) * 1.5 + 0.02, abs(fract(lv) - 0.5));
  col += uTint * ring * smoothstep(0.1, 0.3, h) * 0.36 * uRings;
  o = vec4(col * uAmount, 1.0);
}`;

/** How strongly one trail sample warms the ground: the same per second whatever the track's rate. */
export const stampAlpha = (hz: number) => Math.min(0.2, WARMTH_PER_S / Math.max(1, hz));

/**
 * The trail lays itself out from the found moment in both directions of time. Given what is
 * already warm (`done`, inclusive, or null) and what should be now, the stretches still to
 * paint; `restart` when the range shrank or moved and the ground must be wiped first.
 */
export function heatToPaint(done: [number, number] | null, lo: number, hi: number): { restart: boolean; spans: [number, number][] } {
  if (hi < lo) return { restart: done !== null, spans: [] };
  if (!done || lo > done[0] || hi < done[1]) return { restart: done !== null, spans: [[lo, hi]] };
  const spans: [number, number][] = [];
  if (lo < done[0]) spans.push([lo, done[0] - 1]);
  if (hi > done[1]) spans.push([done[1] + 1, hi]);
  return { restart: false, spans };
}

export interface TurfGlowFrame {
  w: number;
  h: number;
  dpr: number;
  /** where the pitch sits: origin and pixels per metre, CSS pixels */
  view: { ox: number; oy: number; s: number };
  field: Field;
  trail: { x: Float32Array; y: Float32Array };
  hz: number;
  /** the stretch of the trail laid out so far, inclusive sample indices */
  lo: number;
  hi: number;
  /** 0..1: the layer arrives once the pitch is flat */
  amount: number;
  /** changes when the trail is a different player's */
  id: string;
  /** the light's colour, 0..1 each; lime (you) when left out */
  tint?: [number, number, number];
  /** how quickly the ground brightens; 1.5 when left out */
  gain?: number;
  /** contour rings on the warm ground (your game's look); on when left out */
  rings?: boolean;
  /** the radius of ground one moment warms, metres; 2.3 when left out */
  reach?: number;
  /** how much warmer than usual each moment is (1 when left out), and the curve the warmth is read through
   * (below 1 lifts faint ground and flattens a spot where something rested): for things that pause a lot */
  warmth?: number;
  curve?: number;
}

export interface TurfGlow {
  draw(frame: TurfGlowFrame): void;
  destroy(): void;
}

function compile(gl: WebGL2RenderingContext, type: number, source: string): WebGLShader {
  const shader = gl.createShader(type);
  if (!shader) throw new Error("no shader");
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader) ?? "shader did not compile");
  return shader;
}

export function createTurfGlow(canvas: HTMLCanvasElement): TurfGlow | null {
  const gl = canvas.getContext("webgl2", { antialias: false, alpha: true, premultipliedAlpha: false });
  if (!gl) return null;
  let program: WebGLProgram;
  try {
    const made = gl.createProgram();
    if (!made) throw new Error("no program");
    program = made;
    gl.attachShader(program, compile(gl, gl.VERTEX_SHADER, VERT));
    gl.attachShader(program, compile(gl, gl.FRAGMENT_SHADER, FRAG));
    gl.bindAttribLocation(program, 0, "aPos");
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program) ?? "program did not link");
  } catch (error) {
    console.warn("Skillytics: turf glow unavailable, keeping the drawing.", error);
    return null;
  }
  gl.useProgram(program);
  const quad = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, quad);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
  const at = (name: string) => gl.getUniformLocation(program, name);
  const uniforms = { res: at("uRes"), scale: at("uScale"), view: at("uView"), field: at("uField"), heat: at("uHeat"), amount: at("uAmount"), gain: at("uGain"), tint: at("uTint"), rings: at("uRings"), curve: at("uCurve") };

  const texture = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, texture);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4));
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

  // the warm ground, painted on a small 2D canvas and handed to the shader as a texture
  const heat = document.createElement("canvas");
  const heatCtx = heat.getContext("2d");
  let heatFor = "";
  let done: [number, number] | null = null;
  let stamp: HTMLCanvasElement | null = null;
  let dirty = false;

  function paint(frame: TurfGlowFrame): void {
    if (!heatCtx) return;
    const perMetre = HEAT_W / frame.field.length_m;
    const reach = frame.reach ?? REACH_M;
    const key = `${frame.id}|${frame.field.length_m}x${frame.field.width_m}|${frame.hz}|${reach}|${frame.warmth ?? 1}`;
    if (key !== heatFor) {
      heatFor = key;
      heat.width = HEAT_W;
      heat.height = Math.max(2, Math.round(frame.field.width_m * perMetre));
      const r = Math.max(2, Math.round(reach * perMetre));
      stamp = document.createElement("canvas");
      stamp.width = stamp.height = r * 2;
      const sctx = stamp.getContext("2d");
      if (sctx) {
        const a = Math.min(0.5, stampAlpha(frame.hz) * (frame.warmth ?? 1));
        const gradient = sctx.createRadialGradient(r, r, 0, r, r, r);
        gradient.addColorStop(0, `rgba(255,255,255,${a})`);
        gradient.addColorStop(0.5, `rgba(255,255,255,${a * 0.35})`);
        gradient.addColorStop(1, "rgba(255,255,255,0)");
        sctx.fillStyle = gradient;
        sctx.fillRect(0, 0, r * 2, r * 2);
      }
      done = null;
      heatCtx.fillStyle = "#000";
      heatCtx.fillRect(0, 0, heat.width, heat.height);
      dirty = true;
    }
    const plan = heatToPaint(done, frame.lo, frame.hi);
    if (plan.restart) {
      heatCtx.globalCompositeOperation = "source-over";
      heatCtx.fillStyle = "#000";
      heatCtx.fillRect(0, 0, heat.width, heat.height);
      dirty = true;
    }
    if (!stamp || plan.spans.length === 0) {
      if (frame.hi < frame.lo) done = null;
      return;
    }
    heatCtx.globalCompositeOperation = "lighter";
    const half = stamp.width / 2;
    for (const [from, to] of plan.spans) {
      for (let i = from; i <= to; i++) {
        const x = frame.trail.x[i];
        const y = frame.trail.y[i];
        if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
        heatCtx.drawImage(stamp, x * perMetre - half, y * perMetre - half);
      }
    }
    heatCtx.globalCompositeOperation = "source-over";
    done = [frame.lo, frame.hi];
    dirty = true;
  }

  return {
    draw(frame) {
      if (gl.isContextLost() || frame.w <= 0 || frame.h <= 0) return;
      // soft light needs no retina detail: cap the scale to keep phones cool
      const scale = Math.min(frame.dpr || 1, 1.5);
      const cw = Math.max(2, Math.round(frame.w * scale));
      const ch = Math.max(2, Math.round(frame.h * scale));
      if (canvas.width !== cw || canvas.height !== ch) {
        canvas.width = cw;
        canvas.height = ch;
      }
      gl.viewport(0, 0, cw, ch);
      if (frame.amount <= 0.001) {
        gl.clearColor(0, 0, 0, 0);
        gl.clear(gl.COLOR_BUFFER_BIT);
        return;
      }
      paint(frame);
      gl.useProgram(program);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, texture);
      if (dirty && heat.width > 1) {
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, heat);
        dirty = false;
      }
      gl.uniform1i(uniforms.heat, 0);
      gl.uniform2f(uniforms.res, cw, ch);
      gl.uniform1f(uniforms.scale, cw / frame.w);
      gl.uniform3f(uniforms.view, frame.view.ox, frame.view.oy, frame.view.s);
      gl.uniform2f(uniforms.field, frame.field.length_m, frame.field.width_m);
      gl.uniform1f(uniforms.amount, frame.amount);
      gl.uniform1f(uniforms.gain, frame.gain ?? 1.5);
      gl.uniform3fv(uniforms.tint, frame.tint ?? YOU);
      gl.uniform1f(uniforms.rings, frame.rings === false ? 0 : 1);
      gl.uniform1f(uniforms.curve, frame.curve ?? 1);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    },
    destroy() {
      gl.getExtension("WEBGL_lose_context")?.loseContext();
    },
  };
}
