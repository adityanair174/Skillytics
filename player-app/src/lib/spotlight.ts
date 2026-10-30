// The light finding you in real footage: everything else steps back, a lime ring at your
// feet, your name above. Shared by the Living Replay and the Proof reveal.

export interface FrameRect {
  x: number;
  y: number;
  w: number;
  h: number;
}

/** Where a w x h video frame sits when contained in a box of size bw x bh. */
export function containRect(fw: number, fh: number, bw: number, bh: number): FrameRect & { scale: number } {
  const scale = Math.min(bw / fw, bh / fh);
  return { x: (bw - fw * scale) / 2, y: (bh - fh * scale) / 2, w: fw * scale, h: fh * scale, scale };
}

/** `box` is the player's box on screen; `a` fades the whole light in and out. */
export function paintSpotlight(ctx: CanvasRenderingContext2D, frame: FrameRect, box: [number, number, number, number], a: number, name: string | null): void {
  const [x0, y0, x1, y1] = box;
  const bw = x1 - x0;
  const bh = y1 - y0;
  const cx = (x0 + x1) / 2;
  const cy = (y0 + y1) / 2;
  ctx.fillStyle = `rgba(6,9,11,${0.36 * a})`;
  ctx.fillRect(frame.x, frame.y, frame.w, frame.h);
  ctx.globalCompositeOperation = "destination-out";
  const r = Math.max(bh * 1.6, 44);
  const glow = ctx.createRadialGradient(cx, cy, 0, cx, cy, r);
  glow.addColorStop(0, "rgba(0,0,0,1)");
  glow.addColorStop(0.55, "rgba(0,0,0,0.9)");
  glow.addColorStop(1, "rgba(0,0,0,0)");
  ctx.fillStyle = glow;
  ctx.beginPath();
  ctx.arc(cx, cy, r, 0, Math.PI * 2);
  ctx.fill();
  ctx.globalCompositeOperation = "source-over";
  ctx.save();
  ctx.strokeStyle = `rgba(215,255,83,${0.95 * a})`;
  ctx.lineWidth = 2.5;
  ctx.shadowColor = "rgba(215,255,83,0.7)";
  ctx.shadowBlur = 10;
  ctx.beginPath();
  ctx.ellipse(cx, y1, Math.max(bw * 0.7, 10), Math.max(bw * 0.22, 4), 0, 0, Math.PI * 2);
  ctx.stroke();
  ctx.restore();
  if (name) {
    ctx.save();
    ctx.font = "600 12px 'Geist Variable', system-ui, sans-serif";
    const w = ctx.measureText(name).width + 16;
    const ty = Math.max(frame.y + 12, y0 - 14);
    ctx.globalAlpha = a;
    ctx.fillStyle = "#D7FF53";
    ctx.beginPath();
    ctx.roundRect(cx - w / 2, ty - 11, w, 20, 10);
    ctx.fill();
    ctx.fillStyle = "#20242B";
    ctx.textAlign = "center";
    ctx.fillText(name, cx, ty + 3);
    ctx.restore();
  }
}
