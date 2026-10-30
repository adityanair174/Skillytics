// Territory hero — renders the real-match territory portrait (two team
// influence blankets meeting at a possession seam) from a compact JSON
// exported by product_pipeline/scripts/export_territory_portrait.py.
// Same visual language as the site minimap: lime/cyan on deep glass.

import { lerp, smoothstep } from './timeline.js';

const COL_A = [77, 232, 255]; // cyan — team A
const COL_B = [200, 255, 77]; // lime — team B
const COL_GK = [233, 255, 244];
const TEAM_RGB = { 0: COL_A, 1: COL_B, 2: COL_GK };
const LINE_COLOR = 'rgba(233, 255, 244, 0.16)';
const TRAIL_LEN = 16;

// The hero is atmospheric rather than a precision view. Keeping its backing canvas
// below full Retina resolution saves a large amount of fill work without changing
// its displayed size.
export function territoryPixelRatio(devicePixelRatio = 1, lite = false) {
  return lite ? 1 : Math.min(devicePixelRatio || 1, 1.5);
}

export function shouldDrawTerritoryFrame({ lite, now, lastDraw }) {
  return !lite || now - lastDraw >= 33;
}

function decodeGrids(list) {
  return list.map((b64) => Uint8Array.from(atob(b64), (c) => c.charCodeAt(0)));
}

export class TerritoryScene {
  constructor(canvas, data, { onFrame = null } = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.onFrame = onFrame;

    this.meta = data.meta;
    this.nx = this.meta.grid.nx;
    this.ny = this.meta.grid.ny;
    this.cell = this.meta.grid.cell_m;
    this.L = this.meta.field.length_m;
    this.W = this.meta.field.width_m;
    this.nkf = this.meta.n_kf;
    this.kfHz = this.meta.kf_hz;
    this.dur = this.meta.duration_s;
    this.controlKF = decodeGrids(data.control_b64);
    this.densityKF = decodeGrids(data.density_b64);
    this.players = data.players;
    this.ball = data.ball;
    this.territoryA = data.territory_a || [];

    this.ctrl = new Float32Array(this.nx * this.ny);
    this.dens = new Float32Array(this.nx * this.ny);
    this.gridCanvas = document.createElement('canvas');
    this.gridCanvas.width = this.nx;
    this.gridCanvas.height = this.ny;
    this.gridCtx = this.gridCanvas.getContext('2d');
    this.gridImage = this.gridCtx.createImageData(this.nx, this.ny);
    this.trails = new Map();

    this.t = 0;
    this.lastTime = 0;
    this.raf = null;
    this.lastKf = -1;
    this.reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    // Phones get a lighter hero. It remains fluid while scrolling, but the soft
    // background only needs to draw at 1x and at most 30 times a second.
    this.lite = window.matchMedia('(pointer: coarse)').matches;
    this.dpr = territoryPixelRatio(window.devicePixelRatio, this.lite);
    this.lastDraw = 0;
    if (this.reduced) this.t = this.dur / 3;

    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(canvas);
    this.io = new IntersectionObserver(
      (entries) => {
        if (entries[0].isIntersecting) this.play();
        else this.pause();
      },
      { threshold: 0.1 },
    );
    this.io.observe(canvas);

    this.resize();
  }

  resize() {
    const rect = this.canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    this.canvas.width = Math.round(rect.width * this.dpr);
    this.canvas.height = Math.round(rect.height * this.dpr);
    this.trails.clear();
    this.render();
  }

  play() {
    if (this.raf || this.reduced) return;
    this.lastTime = performance.now();
    const tick = (now) => {
      this.raf = requestAnimationFrame(tick);
      // a frame's timestamp can be a hair earlier than the moment play() began: never step backwards
      const dt = Math.max(0, Math.min((now - this.lastTime) / 1000, 0.1));
      this.lastTime = now;
      this.t = (this.t + dt) % this.dur;
      if (!shouldDrawTerritoryFrame({ lite: this.lite, now, lastDraw: this.lastDraw })) return;
      this.lastDraw = now;
      this.render();
    };
    this.raf = requestAnimationFrame(tick);
  }

  pause() {
    if (this.raf) cancelAnimationFrame(this.raf);
    this.raf = null;
  }

  /* ------------------------------- sampling ------------------------------- */

  kfAt(t) {
    const f = Math.max(0, Math.min(t * this.kfHz, this.nkf - 1.001));
    const i0 = Math.floor(f);
    return { i0, i1: Math.min(i0 + 1, this.nkf - 1), u: smoothstep(f - i0) };
  }

  sampleGrids(t) {
    const { i0, i1, u } = this.kfAt(t);
    const c0 = this.controlKF[i0];
    const c1 = this.controlKF[i1];
    const d0 = this.densityKF[i0];
    const d1 = this.densityKF[i1];
    for (let i = 0; i < this.nx * this.ny; i += 1) {
      this.ctrl[i] = lerp(c0[i], c1[i], u) / 127.5 - 1.0;
      this.dens[i] = lerp(d0[i], d1[i], u) / 255.0;
    }
  }

  /* ------------------------------- rendering ------------------------------ */

  render() {
    const { ctx } = this;
    const w = this.canvas.width / this.dpr;
    const h = this.canvas.height / this.dpr;
    if (!w || !h) return;
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const pad = 10;
    const s = Math.min((w - 2 * pad) / this.L, (h - 2 * pad) / this.W);
    const ox = (w - this.L * s) / 2;
    const oy = (h - this.W * s) / 2;
    const fx = (xm) => ox + xm * s;
    const fy = (ym) => oy + ym * s;

    this.sampleGrids(this.t);
    this.drawBlanket(ctx, fx(0), fy(0), this.L * s, this.W * s);
    this.drawSeam(ctx, fx, fy);
    this.drawPitchLines(ctx, fx, fy, s);
    this.drawPlayers(ctx, fx, fy);
    this.drawBall(ctx, fx, fy);

    const kf = Math.min(Math.round(this.t * this.kfHz), this.nkf - 1);
    if (kf !== this.lastKf) {
      this.lastKf = kf;
      if (this.onFrame) {
        this.onFrame({ time: this.t, territoryA: this.territoryA[kf] ?? 0.5 });
      }
    }
  }

  drawBlanket(ctx, x0, y0, w, h) {
    const px = this.gridImage.data;
    for (let i = 0; i < this.nx * this.ny; i += 1) {
      const c = this.ctrl[i];
      const d = this.dens[i];
      const team = c >= 0 ? COL_A : COL_B;
      const sat = Math.min(1, Math.abs(c));
      const alpha = d * (0.2 + 0.8 * Math.pow(sat, 0.75)) * 0.62;
      const o = i * 4;
      px[o] = team[0];
      px[o + 1] = team[1];
      px[o + 2] = team[2];
      px[o + 3] = Math.round(255 * Math.min(1, alpha));
    }
    this.gridCtx.putImageData(this.gridImage, 0, 0);
    ctx.save();
    ctx.beginPath();
    ctx.rect(x0, y0, w, h);
    ctx.clip();
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    const blur = Math.max(8, w / 46);
    ctx.filter = `blur(${blur}px)`;
    ctx.globalAlpha = 0.85;
    ctx.drawImage(this.gridCanvas, x0, y0, w, h);
    ctx.filter = 'none';
    ctx.globalAlpha = 1;
    ctx.restore();
  }

  drawSeam(ctx, fx, fy) {
    const at = (ix, iy) => this.ctrl[iy * this.nx + ix];
    const dAt = (ix, iy) => this.dens[iy * this.nx + ix];
    const X = (ix) => fx((ix + 0.5) * this.cell);
    const Y = (iy) => fy((iy + 0.5) * this.cell);
    ctx.save();
    ctx.strokeStyle = 'rgba(233, 255, 244, 0.7)';
    ctx.lineWidth = 1.4;
    ctx.lineCap = 'round';
    ctx.shadowColor = 'rgba(233, 255, 244, 0.9)';
    ctx.shadowBlur = 8;
    ctx.beginPath();
    for (let iy = 0; iy < this.ny - 1; iy += 1) {
      for (let ix = 0; ix < this.nx - 1; ix += 1) {
        const v00 = at(ix, iy);
        const v10 = at(ix + 1, iy);
        const v01 = at(ix, iy + 1);
        const v11 = at(ix + 1, iy + 1);
        const dAvg = (dAt(ix, iy) + dAt(ix + 1, iy) + dAt(ix, iy + 1) + dAt(ix + 1, iy + 1)) / 4;
        if (dAvg < 0.13) continue;
        const pts = [];
        const cross = (a, b, xa, ya, xb, yb) => {
          if (a >= 0 !== b >= 0) {
            const u = a / (a - b);
            pts.push([lerp(xa, xb, u), lerp(ya, yb, u)]);
          }
        };
        cross(v00, v10, X(ix), Y(iy), X(ix + 1), Y(iy));
        cross(v10, v11, X(ix + 1), Y(iy), X(ix + 1), Y(iy + 1));
        cross(v01, v11, X(ix), Y(iy + 1), X(ix + 1), Y(iy + 1));
        cross(v00, v01, X(ix), Y(iy), X(ix), Y(iy + 1));
        if (pts.length >= 2) {
          ctx.moveTo(pts[0][0], pts[0][1]);
          ctx.lineTo(pts[1][0], pts[1][1]);
        }
      }
    }
    ctx.stroke();
    ctx.restore();
  }

  drawPitchLines(ctx, fx, fy, s) {
    ctx.save();
    ctx.strokeStyle = LINE_COLOR;
    ctx.lineWidth = 1;
    ctx.strokeRect(fx(0), fy(0), this.L * s, this.W * s);
    ctx.beginPath();
    ctx.moveTo(fx(this.L / 2), fy(0));
    ctx.lineTo(fx(this.L / 2), fy(this.W));
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(fx(this.L / 2), fy(this.W / 2), 4 * s, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
  }

  drawPlayers(ctx, fx, fy) {
    const { i0, i1, u } = this.kfAt(this.t);
    const next = new Map(this.players[i1].map((p) => [p[0], p]));
    const seen = new Set();
    for (const p of this.players[i0]) {
      const q = next.get(p[0]);
      const xm = q ? lerp(p[2], q[2], u) : p[2];
      const ym = q ? lerp(p[3], q[3], u) : p[3];
      const x = fx(xm);
      const y = fy(ym);
      seen.add(p[0]);
      let trail = this.trails.get(p[0]);
      if (!trail) {
        trail = [];
        this.trails.set(p[0], trail);
      }
      trail.push([x, y]);
      if (trail.length > TRAIL_LEN) trail.shift();
      const rgb = TEAM_RGB[p[1]] || COL_GK;
      ctx.save();
      for (let i = 1; i < trail.length; i += 1) {
        ctx.strokeStyle = `rgba(${rgb[0]},${rgb[1]},${rgb[2]},${(0.25 * i) / trail.length})`;
        ctx.lineWidth = (1.8 * i) / trail.length;
        ctx.beginPath();
        ctx.moveTo(trail[i - 1][0], trail[i - 1][1]);
        ctx.lineTo(trail[i][0], trail[i][1]);
        ctx.stroke();
      }
      ctx.shadowColor = `rgba(${rgb[0]},${rgb[1]},${rgb[2]},0.9)`;
      ctx.shadowBlur = 9;
      ctx.fillStyle = `rgb(${rgb[0]},${rgb[1]},${rgb[2]})`;
      ctx.beginPath();
      ctx.arc(x, y, p[1] === 2 ? 2.6 : 3.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }
    for (const gid of this.trails.keys()) {
      if (!seen.has(gid)) this.trails.delete(gid);
    }
  }

  drawBall(ctx, fx, fy) {
    const { i0, i1, u } = this.kfAt(this.t);
    const b0 = this.ball[i0];
    const b1 = this.ball[i1];
    if (!b0 && !b1) return;
    const b = b0 && b1 ? [lerp(b0[0], b1[0], u), lerp(b0[1], b1[1], u)] : b0 || b1;
    ctx.save();
    ctx.shadowColor = 'rgba(255,255,255,0.95)';
    ctx.shadowBlur = 12;
    ctx.fillStyle = '#ffffff';
    ctx.beginPath();
    ctx.arc(fx(b[0]), fy(b[1]), 2.6, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }
}

// Fetch the exported portrait JSON and mount the scene; resolves to the scene
// or null so the caller can fall back to the synthetic replay.
export async function mountTerritoryHero(canvas, url, { onFrame = null } = {}) {
  try {
    const res = await fetch(url);
    if (!res.ok) return null;
    const data = await res.json();
    if (!data?.meta?.n_kf) return null;
    return new TerritoryScene(canvas, data, { onFrame });
  } catch {
    return null;
  }
}
