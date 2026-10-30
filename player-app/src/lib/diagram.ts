import { bandSpan } from "../data/analysis";
import type { NextEdge } from "../data/edge";
import type { Overlay } from "../data/insights";
import type { Field } from "../data/types";
import { drawMatchDay, runTarget, targetStrips } from "./matchday";
import { COLORS, type PitchView, drawPitch, fitPitch, lightPool, px, py, youMark } from "./pitch";

// The edge as a clean pitch diagram: where you were, where the next edge wants you to go.
// The same drawing is the story's edge frame, the promise frame and the mission card,
// so the motif carries from match to plan to proof.

export interface DiagramOptions {
  field: Field;
  edge: NextEdge;
  avg: { x: number; y: number } | null;
  overlay: Overlay;
  /** 0..1 how much of the arrow has been drawn */
  progress: number;
  /** promise style: dashed arrow and a question at the end */
  ghost?: boolean;
  pad?: number;
  pulse?: number;
  /** false when the caller has already painted the ground (the match film) */
  background?: boolean;
}

export function arrowTarget(edge: NextEdge, field: Field, avg: { x: number; y: number }): { x: number; y: number } | null {
  const third = field.width_m / 3;
  switch (edge.id) {
    case "show-for-ball": {
      const [from, to] = bandSpan(edge.side ?? "near", field);
      return { x: avg.x + 2.5, y: (from + to) / 2 };
    }
    case "through-middle":
      return { x: avg.x + 3, y: field.width_m / 2 };
    case "wide-angle":
      return { x: avg.x + 2, y: avg.y >= field.width_m / 2 ? 2.5 * third + 1 : 0.5 * third - 1 };
    case "other-end":
      return { x: avg.x < field.length_m / 2 ? avg.x + 10 : avg.x - 10, y: avg.y };
    default:
      return null;
  }
}

function drawBandWash(ctx: CanvasRenderingContext2D, v: PitchView, overlay: Overlay, strength: number) {
  const ranges = overlay.kind === "band" ? [[overlay.from, overlay.to] as [number, number]] : overlay.kind === "bands" ? overlay.ranges : [];
  const axis = overlay.kind === "band" || overlay.kind === "bands" ? overlay.axis : "y";
  for (const [from, to] of ranges) {
    const x0 = axis === "x" ? px(v, from) : v.ox;
    const x1 = axis === "x" ? px(v, to) : v.ox + v.w;
    const y0 = axis === "y" ? py(v, from) : v.oy;
    const y1 = axis === "y" ? py(v, to) : v.oy + v.h;
    ctx.save();
    ctx.fillStyle = `rgba(215,255,83,${0.06 + 0.05 * strength})`;
    ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
    ctx.setLineDash([4, 6]);
    ctx.strokeStyle = `rgba(215,255,83,${0.3 + 0.2 * strength})`;
    ctx.lineWidth = 1;
    ctx.strokeRect(x0 + 0.5, y0 + 0.5, x1 - x0 - 1, y1 - y0 - 1);
    ctx.restore();
  }
}

export function drawEdgeDiagram(ctx: CanvasRenderingContext2D, w: number, h: number, o: DiagramOptions): void {
  const v = fitPitch(w, h, o.field, o.pad ?? 18);
  if (o.background !== false) {
    ctx.fillStyle = COLORS.dusk;
    ctx.fillRect(0, 0, w, h);
  }
  drawPitch(ctx, v, o.field, { grass: 0.7, lines: 0.16 });
  drawBandWash(ctx, v, o.overlay, o.pulse ?? 0.5);
  if (!o.avg) return;
  const from = { x: px(v, o.avg.x), y: py(v, o.avg.y) };
  const target = arrowTarget(o.edge, o.field, o.avg);
  lightPool(ctx, from.x, from.y, v.s * 4.5, 0.75);

  if (o.edge.id === "hold-the-outlet" || !target) {
    ctx.save();
    ctx.strokeStyle = o.ghost ? "rgba(215,255,83,0.45)" : COLORS.you;
    ctx.lineWidth = 2;
    if (o.ghost) ctx.setLineDash([3, 5]);
    ctx.beginPath();
    ctx.arc(from.x, from.y, v.s * (1.6 + 1.2 * o.progress), 0, Math.PI * 2 * Math.min(1, o.progress * 1.2));
    ctx.stroke();
    ctx.restore();
    youMark(ctx, from.x, from.y, Math.max(4, v.s * 0.34));
    return;
  }

  const to = { x: px(v, target.x), y: py(v, target.y) };
  const p = Math.max(0, Math.min(1, o.progress));
  const tip = { x: from.x + (to.x - from.x) * p, y: from.y + (to.y - from.y) * p };
  ctx.save();
  ctx.lineCap = "round";
  ctx.strokeStyle = o.ghost ? "rgba(215,255,83,0.5)" : COLORS.you;
  ctx.lineWidth = Math.max(2, v.s * 0.18);
  if (o.ghost) ctx.setLineDash([Math.max(3, v.s * 0.3), Math.max(5, v.s * 0.5)]);
  ctx.shadowColor = "rgba(215,255,83,0.5)";
  ctx.shadowBlur = o.ghost ? 0 : 14;
  ctx.beginPath();
  ctx.moveTo(from.x, from.y);
  ctx.lineTo(tip.x, tip.y);
  ctx.stroke();
  if (p > 0.92) {
    const ang = Math.atan2(to.y - from.y, to.x - from.x);
    const head = Math.max(8, v.s * 0.75);
    ctx.setLineDash([]);
    ctx.beginPath();
    ctx.moveTo(to.x - head * Math.cos(ang - 0.45), to.y - head * Math.sin(ang - 0.45));
    ctx.lineTo(to.x, to.y);
    ctx.lineTo(to.x - head * Math.cos(ang + 0.45), to.y - head * Math.sin(ang + 0.45));
    ctx.stroke();
  }
  ctx.restore();
  if (o.ghost && p > 0.92) {
    ctx.save();
    ctx.fillStyle = "rgba(232,237,240,0.55)";
    ctx.font = `400 ${Math.round(v.s * 2.2)}px 'Fraunces Variable', Georgia, serif`;
    ctx.textAlign = "center";
    ctx.fillText("?", to.x + v.s * 1.8, to.y + v.s * 0.8);
    ctx.restore();
  }
  youMark(ctx, from.x, from.y, Math.max(4, v.s * 0.34));
}

/** The mission as a phone-screen image: something to keep where you'll see it before the game. */
export async function missionImage(o: Omit<DiagramOptions, "progress" | "ghost">, mission: string, note: string, matchTitle: string): Promise<Blob | null> {
  await document.fonts.ready;
  const W = 1080;
  const H = 1920;
  const canvas = document.createElement("canvas");
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  ctx.fillStyle = COLORS.dusk;
  ctx.fillRect(0, 0, W, H);
  // the plan on the 3D pitch, finished: the cameras on, the strip lit, the run drawn (as in the app)
  const strips = targetStrips(o.overlay);
  const panel = { x: 60, y: 270, w: W - 120, h: 900 };
  ctx.save();
  ctx.beginPath();
  ctx.roundRect(panel.x, panel.y, panel.w, panel.h, 44);
  ctx.clip();
  ctx.translate(panel.x, panel.y);
  drawMatchDay(ctx, panel.w, panel.h, o.field, { strips, you: o.avg, target: runTarget(o.avg, strips, o.field), lit: 1, glow: 1, run: 1, tilt: 0.88, figure: 1.7 });
  ctx.restore();

  const wrap = (text: string, x: number, y: number, max: number, lh: number) => {
    const words = text.split(" ");
    let line = "";
    let yy = y;
    for (const word of words) {
      const test = line ? `${line} ${word}` : word;
      if (ctx.measureText(test).width > max && line) {
        ctx.fillText(line, x, yy);
        line = word;
        yy += lh;
      } else line = test;
    }
    ctx.fillText(line, x, yy);
    return yy;
  };

  ctx.fillStyle = "#E8EDF0";
  ctx.font = "italic 400 52px 'Fraunces Variable', Georgia, serif";
  ctx.fillText("skillytics", 90, 190);
  ctx.fillStyle = "rgba(215,255,83,0.8)";
  ctx.font = "600 28px 'Geist Variable', system-ui, sans-serif";
  ctx.fillText("NEXT MATCH MISSION", 90, 1240);
  ctx.fillStyle = COLORS.you;
  ctx.font = "italic 400 76px 'Fraunces Variable', Georgia, serif";
  const end = wrap(`“${mission}”`, 90, 1340, W - 180, 92);
  ctx.fillStyle = "#8A9AA3";
  ctx.font = "400 34px 'Geist Variable', system-ui, sans-serif";
  wrap(note, 90, end + 90, W - 180, 48);
  ctx.strokeStyle = "rgba(232,237,240,0.14)";
  ctx.beginPath();
  ctx.moveTo(90, H - 170);
  ctx.lineTo(W - 90, H - 170);
  ctx.stroke();
  ctx.fillStyle = "#8A9AA3";
  ctx.font = "600 26px 'Geist Variable', system-ui, sans-serif";
  ctx.fillText(`FROM ${matchTitle.toUpperCase()}`, 90, H - 110);
  ctx.textAlign = "right";
  ctx.fillText("PATTERN TO REVIEW · ESTIMATED", W - 90, H - 110);
  return new Promise((resolve) => canvas.toBlob((b) => resolve(b), "image/png"));
}

/** Saves or shares a generated image; returns a status line for the UI. */
export async function saveImage(blob: Blob | null, filename: string, title: string): Promise<string> {
  if (!blob) return "We couldn't make the image on this device.";
  return shareOrSave(blob, filename, title);
}

/** The share sheet where the device has one (so it can go straight to a chat), else a download. */
export async function shareOrSave(blob: Blob, filename: string, title: string): Promise<string> {
  const file = new File([blob], filename, { type: blob.type || "image/png" });
  const nav = navigator as Navigator & { canShare?: (d: ShareData) => boolean };
  if (nav.canShare?.({ files: [file] }) && nav.share) {
    try {
      await nav.share({ files: [file], title });
      return "Sent. It only went where you chose.";
    } catch {
      // closed the share sheet: save instead
    }
  }
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 4000);
  return "Saved to this device.";
}
