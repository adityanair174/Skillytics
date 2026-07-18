// Real-data work-rate card — draws one player's occupancy heat and run/sprint
// bursts from the exported player portrait JSON. Static render, site palette:
// lime heat, cyan run strokes, white-hot sprints.

const LIME = [200, 255, 77];
const CYAN = [77, 232, 255];
const LINE_COLOR = 'rgba(233, 255, 244, 0.16)';

export class WorkrateCard {
  constructor(canvas, data, player) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.meta = data.meta;
    this.player = player;
    this.nx = this.meta.grid.nx;
    this.ny = this.meta.grid.ny;
    this.L = this.meta.field.length_m;
    this.W = this.meta.field.width_m;
    this.heat = Uint8Array.from(atob(player.heat_b64), (c) => c.charCodeAt(0));
    this.dpr = Math.min(window.devicePixelRatio || 1, 2);

    this.heatCanvas = document.createElement('canvas');
    this.heatCanvas.width = this.nx;
    this.heatCanvas.height = this.ny;
    const hctx = this.heatCanvas.getContext('2d');
    const img = hctx.createImageData(this.nx, this.ny);
    for (let i = 0; i < this.nx * this.ny; i += 1) {
      const v = Math.pow(this.heat[i] / 255, 0.82);
      const o = i * 4;
      img.data[o] = LIME[0];
      img.data[o + 1] = LIME[1];
      img.data[o + 2] = LIME[2];
      img.data[o + 3] = Math.round(215 * v);
    }
    hctx.putImageData(img, 0, 0);

    this.resizeObserver = new ResizeObserver(() => this.render());
    this.resizeObserver.observe(canvas);
    this.render();
  }

  render() {
    const rect = this.canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    this.canvas.width = Math.round(rect.width * this.dpr);
    this.canvas.height = Math.round(rect.height * this.dpr);
    const { ctx } = this;
    const w = rect.width;
    const h = rect.height;
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const pad = 8;
    const s = Math.min((w - 2 * pad) / this.L, (h - 2 * pad) / this.W);
    const ox = (w - this.L * s) / 2;
    const oy = (h - this.W * s) / 2;
    const fx = (xm) => ox + xm * s;
    const fy = (ym) => oy + ym * s;

    // heat blanket
    ctx.save();
    ctx.beginPath();
    ctx.rect(fx(0), fy(0), this.L * s, this.W * s);
    ctx.clip();
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    const blur = Math.max(5, w / 52);
    ctx.filter = `blur(${blur}px)`;
    ctx.globalAlpha = 0.95;
    ctx.drawImage(this.heatCanvas, fx(0), fy(0), this.L * s, this.W * s);
    ctx.filter = `blur(${blur / 3}px)`;
    ctx.globalAlpha = 0.6;
    ctx.drawImage(this.heatCanvas, fx(0), fy(0), this.L * s, this.W * s);
    ctx.filter = 'none';
    ctx.globalAlpha = 1;
    ctx.restore();

    // pitch lines
    ctx.strokeStyle = LINE_COLOR;
    ctx.lineWidth = 1.2;
    ctx.strokeRect(fx(0), fy(0), this.L * s, this.W * s);
    ctx.beginPath();
    ctx.moveTo(fx(this.L / 2), fy(0));
    ctx.lineTo(fx(this.L / 2), fy(this.W));
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(fx(this.L / 2), fy(this.W / 2), 4 * s, 0, Math.PI * 2);
    ctx.stroke();

    // run / sprint bursts where they happened
    for (const burst of this.player.bursts) {
      const sprint = burst.zone === 'sprint';
      const rgb = sprint ? [255, 255, 255] : CYAN;
      ctx.save();
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.shadowColor = sprint ? 'rgba(200,255,77,0.85)' : 'rgba(77,232,255,0.7)';
      ctx.shadowBlur = sprint ? 8 : 5;
      ctx.strokeStyle = `rgba(${rgb[0]},${rgb[1]},${rgb[2]},${sprint ? 0.95 : 0.75})`;
      ctx.lineWidth = sprint ? 2 : 1.4;
      ctx.beginPath();
      burst.path.forEach(([xm, ym], i) =>
        i === 0 ? ctx.moveTo(fx(xm), fy(ym)) : ctx.lineTo(fx(xm), fy(ym)),
      );
      ctx.stroke();
      const end = burst.path[burst.path.length - 1];
      ctx.fillStyle = sprint ? '#ffffff' : `rgb(${CYAN.join(',')})`;
      ctx.beginPath();
      ctx.arc(fx(end[0]), fy(end[1]), sprint ? 2.4 : 1.8, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }
  }
}

// Mount the busiest player's card; resolves true when real data rendered.
export async function mountWorkrate(canvas, url) {
  try {
    const res = await fetch(url);
    if (!res.ok) return false;
    const data = await res.json();
    const players = data?.players || [];
    if (!players.length) return false;
    const busiest = players.reduce((a, b) =>
      (b.metrics?.distance_m || 0) > (a.metrics?.distance_m || 0) ? b : a,
    );
    return Boolean(new WorkrateCard(canvas, data, busiest));
  } catch {
    return false;
  }
}
