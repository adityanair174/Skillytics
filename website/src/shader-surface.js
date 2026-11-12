// A small host for one full-canvas fragment shader: it sizes the canvas, runs only while
// it is on screen, follows the pointer, and stays still for visitors who ask for less
// motion. The hero's memory field has its own two-pass host; everything else on the page
// that is drawn by a shader goes through this.

const VERT = `#version 300 es
in vec2 aPos;
out vec2 vUv;
void main() { vUv = aPos * 0.5 + 0.5; gl_Position = vec4(aPos, 0.0, 1.0); }`;

// Shared by the surface shaders: a hash, smooth noise, and four octaves of it.
export const NOISE = `
float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  f = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x),
             mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x), f.y);
}
float fbm(vec2 p) {
  float v = 0.0, a = 0.5;
  for (int i = 0; i < 4; i++) { v += a * noise(p); p = p * 2.03 + 17.1; a *= 0.5; }
  return v;
}`;

function compile(gl, type, source) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader) || 'shader did not compile');
  return shader;
}

// The pixel scale a surface draws at: phones draw soft things at 1x, nothing draws above `max`.
export function surfaceScale(devicePixelRatio = 1, lite = false, { max = 1.5, liteMax = 1 } = {}) {
  return Math.min(devicePixelRatio || 1, lite ? liteMax : max);
}

// Mount `fragment` on `canvas`. `uniforms(state)` is called every frame and returns
// { name: number | number[] }. Returns the surface, or null when WebGL2 is not available
// (the canvas is removed, so the CSS underneath shows as it always did).
export function mountSurface(canvas, fragment, { uniforms = () => ({}), onDraw = null, max = 1.5, liteMax = 1, liteFps = 30, pointerTarget = canvas } = {}) {
  const gl = canvas.getContext('webgl2', { antialias: false, alpha: true, premultipliedAlpha: false });
  let program;
  try {
    if (!gl) throw new Error('WebGL2 is not available');
    program = gl.createProgram();
    gl.attachShader(program, compile(gl, gl.VERTEX_SHADER, VERT));
    gl.attachShader(program, compile(gl, gl.FRAGMENT_SHADER, fragment));
    gl.bindAttribLocation(program, 0, 'aPos');
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program) || 'program did not link');
  } catch (error) {
    console.warn('Skillytics: a shader surface is unavailable.', error);
    canvas.remove();
    return null;
  }
  gl.useProgram(program);
  const quad = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, quad);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
  const locations = new Map();
  const at = (name) => {
    if (!locations.has(name)) locations.set(name, gl.getUniformLocation(program, name));
    return locations.get(name);
  };

  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const lite = window.matchMedia('(pointer: coarse)').matches;
  const scale = surfaceScale(window.devicePixelRatio, lite, { max, liteMax });
  const state = { time: 0, pointer: [0.5, 0.5], pointerOn: 0, lite, reduced, canvas };
  let target = null; // where the pointer is, 0..1 in the target's box, y up
  let raf = null;
  let last = 0;

  const resize = () => {
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(2, Math.round(rect.width * scale));
    const h = Math.max(2, Math.round(rect.height * scale));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    if (!raf) render(0);
  };

  function render(dt) {
    if (gl.isContextLost() || !canvas.width) return;
    state.time += dt;
    const ease = dt ? 1 - Math.exp(-dt * 5) : 1;
    state.pointerOn += ((target ? 1 : 0) - state.pointerOn) * ease;
    if (target) {
      state.pointer[0] += (target[0] - state.pointer[0]) * ease;
      state.pointer[1] += (target[1] - state.pointer[1]) * ease;
    }
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.uniform2f(at('uRes'), canvas.width, canvas.height);
    gl.uniform1f(at('uTime'), state.time);
    gl.uniform2f(at('uPointer'), state.pointer[0], state.pointer[1]);
    gl.uniform1f(at('uPointerOn'), state.pointerOn);
    // `uniforms` may return null: nothing to show this frame, so leave the canvas clear
    const extra = uniforms(state);
    if (!extra) {
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      return;
    }
    for (const [name, value] of Object.entries(extra)) {
      const location = at(name);
      if (location === null) continue;
      if (typeof value === 'number') gl.uniform1f(location, value);
      else if (value.length === 2) gl.uniform2fv(location, value);
      else if (value.length === 3) gl.uniform3fv(location, value);
      else gl.uniform4fv(location, value);
    }
    if (onDraw) onDraw(gl, at, state);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  const play = () => {
    if (raf || reduced) return;
    last = performance.now();
    const tick = (now) => {
      raf = requestAnimationFrame(tick);
      const elapsed = now - last;
      if (lite && elapsed < 1000 / liteFps - 3) return;
      last = now;
      render(Math.min(Math.max(elapsed, 0) / 1000, 0.05));
    };
    raf = requestAnimationFrame(tick);
  };
  const pause = () => {
    if (raf) cancelAnimationFrame(raf);
    raf = null;
  };

  const onMove = (event) => {
    if (event.pointerType === 'touch') return;
    const rect = pointerTarget.getBoundingClientRect();
    const u = (event.clientX - rect.left) / rect.width;
    const v = (event.clientY - rect.top) / rect.height;
    target = u >= 0 && u <= 1 && v >= 0 && v <= 1 ? [u, 1 - v] : null;
  };
  if (!reduced) window.addEventListener('pointermove', onMove, { passive: true });
  canvas.addEventListener('webglcontextlost', (event) => { event.preventDefault(); pause(); });

  new ResizeObserver(resize).observe(canvas);
  new IntersectionObserver((entries) => {
    if (entries[0].isIntersecting) play();
    else pause();
  }, { threshold: 0.01 }).observe(canvas);
  resize();
  render(0);
  return { render, play, pause, state, gl };
}
