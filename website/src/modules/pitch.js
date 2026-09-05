// Canvas replay engine — renders stored tracking timeline data as a living
// minimap with three views: live replay, full trails, and a building heatmap.

const TEAM_COLORS = { 0: '#4de8ff', 1: '#c8ff4d' };
const LINE_COLOR = 'rgba(233, 255, 244, 0.16)';
const HEAT_W = 210;
const HEAT_H = 136;
const SAMPLES_PER_SECOND = 13;

function buildHeatLUT() {
  const stops = [
    [0.0, [8, 20, 16, 0]],
    [0.25, [10, 80, 110, 90]],
    [0.5, [53, 224, 200, 150]],
    [0.75, [200, 255, 77, 195]],
    [1.0, [226, 255, 122, 225]],
  ];
  const lut = new Uint8ClampedArray(256 * 4);
  for (let i = 0; i < 256; i += 1) {
    const t = i / 255;
    let a = stops[0];
    let b = stops[stops.length - 1];
    for (let s = 0; s < stops.length - 1; s += 1) {
      if (t >= stops[s][0] && t <= stops[s + 1][0]) {
        a = stops[s];
        b = stops[s + 1];
        break;
      }
    }
    const f = (t - a[0]) / Math.max(b[0] - a[0], 1e-6);
    for (let c = 0; c < 4; c += 1) {
      lut[i * 4 + c] = Math.round(a[1][c] + (b[1][c] - a[1][c]) * f);
    }
  }
  return lut;
}

const HEAT_LUT = buildHeatLUT();

export class PitchScene {
  constructor(canvas, timeline, { mode = 'live', onFrame = null } = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.frames = timeline.frames;
    this.field = timeline.field;
    this.mode = mode;
    this.onFrame = onFrame;

    this.t = 0;
    this.lastTime = 0;
    this.raf = null;
    this.visible = false;
    this.reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    this.dpr = Math.min(window.devicePixelRatio || 1, 2);

    this.heatGrid = new Float32Array(HEAT_W * HEAT_H);
    this.heatColor = document.createElement('canvas');
    this.heatColor.width = HEAT_W;
    this.heatColor.height = HEAT_H;
    this.heatColorCtx = this.heatColor.getContext('2d');
    this.heatSample = -1;

    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(canvas);

    this.io = new IntersectionObserver(
      (entries) => {
        this.visible = entries[0].isIntersecting;
        if (this.visible) this.play();
        else this.pause();
      },
      { threshold: 0.1 },
    );
    this.io.observe(canvas);

    this.resize();
    this.renderStatic();
  }

  resize() {
    const rect = this.canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    this.canvas.width = Math.round(rect.width * this.dpr);
    this.canvas.height = Math.round(rect.height * this.dpr);
    this.renderStatic();
  }

  setMode(mode) {
    this.mode = mode;
    if (mode === 'heat') this.rebuildHeat();
    this.renderStatic();
  }

  play() {
    if (this.raf || this.reduced) return;
    this.lastTime = performance.now();
    const tick = (now) => {
      this.raf = requestAnimationFrame(tick);
      const dt = Math.min((now - this.lastTime) / 1000, 0.1);
      this.lastTime = now;
      this.advance(dt);
      this.render();
    };
    this.raf = requestAnimationFrame(tick);
  }

  pause() {
    if (this.raf) cancelAnimationFrame(this.raf);
    this.raf = null;
  }

  advance(dt) {
    const prev = Math.floor(this.t);
    this.t += dt * SAMPLES_PER_SECOND;
    if (this.t >= this.frames.length) {
      this.t = 0;
      this.clearHeat();
    }
    const cur = Math.floor(this.t);
    if (cur !== prev) {
      this.splatHeat(cur);
      if (this.onFrame) this.onFrame(this.frames[cur]);
    }
  }

  /* ------------------------------ Heat buffer ------------------------------ */

  clearHeat() {
    this.heatGrid.fill(0);
    this.heatSample = -1;
  }

  splatHeat(sample) {
    if (sample === this.heatSample) return;
    this.heatSample = sample;
    const frame = this.frames[sample];
    const R = 13;
    const sigma2 = 2 * 5.6 * 5.6;
    for (const player of frame.players) {
      const hx = (player.x / this.field.lengthM) * HEAT_W;
      const hy = (player.y / this.field.widthM) * HEAT_H;
      const x0 = Math.max(Math.round(hx) - R, 0);
      const x1 = Math.min(Math.round(hx) + R, HEAT_W - 1);
      const y0 = Math.max(Math.round(hy) - R, 0);
      const y1 = Math.min(Math.round(hy) + R, HEAT_H - 1);
      for (let y = y0; y <= y1; y += 1) {
        for (let x = x0; x <= x1; x += 1) {
          const d2 = (x - hx) ** 2 + (y - hy) ** 2;
          this.heatGrid[y * HEAT_W + x] += Math.exp(-d2 / sigma2);
        }
      }
    }
  }

  rebuildHeat() {
    this.clearHeat();
    const upTo = Math.max(Math.floor(this.t), 1);
    for (let s = 0; s < upTo; s += 1) this.splatHeat(s);
  }

  colorizeHeat() {
    // Normalize against the current hottest cell so the palette always spans
    // the full ramp, however long the replay has been building.
    const grid = this.heatGrid;
    let max = 0;
    for (let i = 0; i < grid.length; i += 1) {
      if (grid[i] > max) max = grid[i];
    }
    if (max <= 0) max = 1;
    const out = this.heatColorCtx.createImageData(HEAT_W, HEAT_H);
    for (let i = 0; i < grid.length; i += 1) {
      const idx = Math.round(255 * Math.pow(grid[i] / max, 0.8));
      out.data[i * 4] = HEAT_LUT[idx * 4];
      out.data[i * 4 + 1] = HEAT_LUT[idx * 4 + 1];
      out.data[i * 4 + 2] = HEAT_LUT[idx * 4 + 2];
      out.data[i * 4 + 3] = HEAT_LUT[idx * 4 + 3];
    }
    this.heatColorCtx.putImageData(out, 0, 0);
  }

  /* ------------------------------- Geometry -------------------------------- */

  metrics() {
    const w = this.canvas.width;
    const h = this.canvas.height;
    const margin = Math.round(Math.min(w, h) * 0.07);
    return {
      w,
      h,
      margin,
      innerW: w - margin * 2,
      innerH: h - margin * 2,
    };
  }

  toCanvas(x, y, m) {
    return [
      m.margin + (x / this.field.lengthM) * m.innerW,
      m.margin + (y / this.field.widthM) * m.innerH,
    ];
  }

  samplePlayers(t) {
    const n = this.frames.length;
    const i0 = Math.floor(t) % n;
    const i1 = (i0 + 1) % n;
    const f = i1 > i0 ? t - Math.floor(t) : 0; // snap across the loop seam
    const a = this.frames[i0];
    const b = this.frames[i1];
    const players = a.players.map((p, idx) => {
      const q = b.players[idx];
      return {
        id: p.id,
        team: p.team,
        x: p.x + (q.x - p.x) * f,
        y: p.y + (q.y - p.y) * f,
      };
    });
    const ball = {
      x: a.ball.x + (b.ball.x - a.ball.x) * f,
      y: a.ball.y + (b.ball.y - a.ball.y) * f,
    };
    return { players, ball, frame: a };
  }

  /* -------------------------------- Drawing -------------------------------- */

  drawPitch(m) {
    const ctx = this.ctx;
    const s = Math.max(m.w / 900, 1);
    ctx.strokeStyle = LINE_COLOR;
    ctx.lineWidth = 1.2 * s;

    const [x0, y0] = this.toCanvas(0, 0, m);
    const [x1, y1] = this.toCanvas(this.field.lengthM, this.field.widthM, m);
    ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);

    // Halfway line + centre circle
    const [cx, cy] = this.toCanvas(this.field.lengthM / 2, this.field.widthM / 2, m);
    ctx.beginPath();
    ctx.moveTo(cx, y0);
    ctx.lineTo(cx, y1);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(cx, cy, (9.15 / this.field.lengthM) * m.innerW, 0, Math.PI * 2);
    ctx.stroke();

    // Penalty areas
    const boxW = (16.5 / this.field.lengthM) * m.innerW;
    const boxH = (40.3 / this.field.widthM) * m.innerH;
    ctx.strokeRect(x0, cy - boxH / 2, boxW, boxH);
    ctx.strokeRect(x1 - boxW, cy - boxH / 2, boxW, boxH);
  }

  drawTrail(points, color, maxAlpha, m, width) {
    const ctx = this.ctx;
    for (let i = 1; i < points.length; i += 1) {
      const alpha = (i / points.length) * maxAlpha;
      const [ax, ay] = this.toCanvas(points[i - 1].x, points[i - 1].y, m);
      const [bx, by] = this.toCanvas(points[i].x, points[i].y, m);
      ctx.strokeStyle = color;
      ctx.globalAlpha = alpha;
      ctx.lineWidth = width;
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(ax, ay);
      ctx.lineTo(bx, by);
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
  }

  drawDot(x, y, color, r, glow) {
    const ctx = this.ctx;
    ctx.save();
    ctx.shadowColor = color;
    ctx.shadowBlur = glow;
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
    ctx.strokeStyle = 'rgba(4, 10, 8, 0.55)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.stroke();
  }

  render() {
    const m = this.metrics();
    if (!m.w || !m.h) return;
    const ctx = this.ctx;
    ctx.clearRect(0, 0, m.w, m.h);

    if (this.mode === 'heat') {
      this.colorizeHeat();
      ctx.save();
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = 'high';
      ctx.globalAlpha = 0.95;
      ctx.drawImage(
        this.heatColor,
        m.margin,
        m.margin,
        m.innerW,
        m.innerH,
      );
      ctx.restore();
      this.drawPitch(m);
      return;
    }

    this.drawPitch(m);

    const s = Math.max(m.w / 900, 0.8);
    const dotR = 4.6 * s;
    const { players, ball } = this.samplePlayers(this.t);
    const cur = Math.floor(this.t);

    if (this.mode === 'trails') {
      // Full paths from kickoff to the current sample
      players.forEach((p, idx) => {
        const path = [];
        for (let f = 0; f <= cur; f += 2) path.push(this.frames[f].players[idx]);
        path.push(p);
        this.drawTrail(path, TEAM_COLORS[p.team], 0.4, m, 1.1 * s);
      });
    } else {
      // Short comet trails
      players.forEach((p, idx) => {
        const path = [];
        for (let f = Math.max(cur - 14, 0); f <= cur; f += 1) {
          path.push(this.frames[f].players[idx]);
        }
        path.push(p);
        this.drawTrail(path, TEAM_COLORS[p.team], 0.35, m, 1.6 * s);
      });
    }

    // Player dots
    let carrier = null;
    let carrierDist = Infinity;
    for (const p of players) {
      const d = (p.x - ball.x) ** 2 + (p.y - ball.y) ** 2;
      if (d < carrierDist) {
        carrierDist = d;
        carrier = p;
      }
      const [px, py] = this.toCanvas(p.x, p.y, m);
      this.drawDot(px, py, TEAM_COLORS[p.team], dotR, 8 * s);
    }

    // Possession ring
    if (carrier) {
      const [px, py] = this.toCanvas(carrier.x, carrier.y, m);
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.75)';
      ctx.lineWidth = 1.2 * s;
      ctx.beginPath();
      ctx.arc(px, py, dotR + 4 * s, 0, Math.PI * 2);
      ctx.stroke();
    }

    // Ball
    const [bx, by] = this.toCanvas(ball.x, ball.y, m);
    const pulse = 1 + Math.sin(this.t * 0.9) * 0.12;
    this.drawDot(bx, by, '#ffffff', 3 * s * pulse, 14 * s);
  }

  renderStatic() {
    // First paint (and reduced-motion fallback): a single readable frame.
    if (this.reduced && this.mode === 'heat' && this.heatSample < 0) {
      this.t = this.frames.length - 1;
      this.rebuildHeat();
    }
    if (this.reduced && this.t === 0) this.t = 80;
    this.render();
  }

  destroy() {
    this.pause();
    this.resizeObserver.disconnect();
    this.io.disconnect();
  }
}
