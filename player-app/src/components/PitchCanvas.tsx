import { type Ref, useEffect, useImperativeHandle, useMemo, useRef } from "react";
import type { Span } from "../data/analysis";
import type { Overlay } from "../data/insights";
import { positionAt } from "../data/load";
import type { MatchData, TeamId, Track } from "../data/types";
import { prepare, supportsCanvasFilter, useElementSize } from "../lib/canvas";
import { type HeatGrid, accumulate, emptyHeat, heatFor, paintHeat } from "../lib/heat";
import { follow, reducedMotionNow, useFrame, useInView } from "../lib/motion";
import { COLORS, type PitchView, drawPitch, fitPitch, kitColor, lightPool, px, py, vignette, youMark } from "../lib/pitch";

export interface PitchHandle {
  seek: (t: number) => void;
  play: () => void;
  pause: () => void;
  isPlaying: () => boolean;
  time: () => number;
}

interface Props {
  data: MatchData;
  focusKey: string | null;
  mode: "replay" | "heat";
  overlay?: Overlay;
  /** Play only this span, then hold on its last frame. */
  window?: Span | null;
  others?: "all" | "dim";
  showBall?: boolean;
  speed?: number;
  /** Seconds range the heat is built from. */
  heatRange?: Span | null;
  /** Colours the trail by pace (walk -> sprint). */
  focusSpeed?: Float32Array | null;
  autoPlay?: boolean;
  initialTime?: number;
  trailSeconds?: number;
  /** draw the whole of the player's path faintly under the trail, so it can be tapped */
  fullPath?: boolean;
  pad?: number;
  ariaLabel: string;
  className?: string;
  onTime?: (t: number, playing: boolean) => void;
  onEnded?: () => void;
  ref?: Ref<PitchHandle>;
}

const PACE = [
  { max: 2, color: [190, 215, 150, 0.35] },
  { max: 4, color: [205, 240, 110, 0.7] },
  { max: 6, color: [215, 255, 83, 0.9] },
  { max: 99, color: [240, 255, 200, 1] },
];

export function PitchCanvas({
  data,
  focusKey,
  mode,
  overlay = { kind: "none" },
  window: span = null,
  others = "all",
  showBall = true,
  speed = 1,
  heatRange = null,
  focusSpeed = null,
  autoPlay = false,
  initialTime = 0,
  trailSeconds = 6,
  fullPath = false,
  pad = 22,
  ariaLabel,
  className,
  onTime,
  onEnded,
  ref,
}: Props) {
  const wrapRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const size = useElementSize(wrapRef);
  const visible = useInView(wrapRef, "120px");

  const field = data.bundle.match.field;
  const duration = data.bundle.match.duration_s;
  const focus = focusKey ? (data.byKey.get(focusKey) ?? null) : null;
  const focusTeam: TeamId | null = focus?.team ?? data.bundle.players.find((p) => p.key === focusKey)?.team ?? null;

  const clock = useRef({ t: initialTime, playing: autoPlay, lastReport: -1, ended: false });
  const light = useRef<{ x: number; y: number; a: number } | null>(null);
  const bg = useRef<{ canvas: HTMLCanvasElement; key: string } | null>(null);
  const heat = useRef<{ grid: HeatGrid; small: HTMLCanvasElement; target: number; built: number; max: number; key: string } | null>(null);
  const dirty = useRef(true);
  const callbacks = useRef({ onTime, onEnded });
  callbacks.current = { onTime, onEnded };

  const speedRef = useRef(speed);
  speedRef.current = speed;

  const view: PitchView | null = useMemo(
    () => (size.w > 0 && size.h > 0 ? fitPitch(size.w, size.h, field, pad) : null),
    [size.w, size.h, field, pad],
  );

  useImperativeHandle(
    ref,
    () => ({
      seek: (t: number) => {
        clock.current.t = Math.max(0, Math.min(duration, t));
        clock.current.ended = false;
        dirty.current = true;
      },
      play: () => {
        if (clock.current.t >= duration - 0.05) clock.current.t = 0;
        clock.current.playing = true;
        clock.current.ended = false;
        dirty.current = true;
      },
      pause: () => {
        clock.current.playing = false;
        dirty.current = true;
      },
      isPlaying: () => clock.current.playing,
      time: () => clock.current.t,
    }),
    [duration],
  );

  // A new evidence window: jump to it and play it through once.
  useEffect(() => {
    if (!span) return;
    clock.current.t = span.start;
    clock.current.playing = !reducedMotionNow();
    clock.current.ended = false;
    if (!clock.current.playing) clock.current.t = span.end;
    dirty.current = true;
  }, [span?.start, span?.end]); // eslint-disable-line react-hooks/exhaustive-deps

  // Heat develops like a long exposure whenever its source changes.
  const heatKey = `${focusKey}:${heatRange?.start ?? 0}:${heatRange?.end ?? duration}`;
  useEffect(() => {
    if (mode !== "heat" || !focus) return;
    const from = Math.floor((heatRange?.start ?? 0) * data.hz);
    const to = Math.ceil((heatRange?.end ?? duration) * data.hz);
    const full = heatFor(focus, field, from, to);
    const reduced = reducedMotionNow();
    const grid = reduced ? full : emptyHeat(field);
    heat.current = {
      grid,
      small: heat.current?.small ?? document.createElement("canvas"),
      target: to,
      built: reduced ? to : from,
      max: full.max,
      key: heatKey,
    };
    paintHeat(grid, heat.current.small, full.max);
    dirty.current = true;
  }, [mode, heatKey]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    dirty.current = true;
  }, [view, overlay, others, showBall, mode, focusKey, size.dpr, fullPath]);

  const animating = visible && view !== null;

  useFrame((dt) => {
    const canvas = canvasRef.current;
    if (!canvas || !view) return;
    const c = clock.current;

    if (c.playing) {
      c.t += dt * speedRef.current;
      const end = span ? span.end : duration;
      if (c.t >= end) {
        c.t = end;
        c.playing = false;
        c.ended = true;
        callbacks.current.onEnded?.();
      }
      dirty.current = true;
    }

    // Develop the heat a little each frame (Progress: it accumulates, it never loops).
    const h = heat.current;
    if (mode === "heat" && h && focus && h.built < h.target) {
      const stepSamples = Math.max(1, Math.ceil(((h.target - (heatRange ? heatRange.start * data.hz : 0)) * dt) / 1.5));
      const next = Math.min(h.target, h.built + stepSamples);
      accumulate(h.grid, focus, h.built, next);
      h.built = next;
      paintHeat(h.grid, h.small, h.max);
      dirty.current = true;
    }

    // The light trails the player: follows, never snaps (Track).
    let target: { x: number; y: number; seen: boolean } | null = null;
    if (focus && mode === "replay") {
      const p = positionAt(focus, c.t, data.hz);
      if (p) target = { x: px(view, p[0]), y: py(view, p[1]), seen: true };
      else if (light.current) target = { x: light.current.x, y: light.current.y, seen: false };
    }
    if (target) {
      if (!light.current) light.current = { x: target.x, y: target.y, a: 0 };
      const k = follow(0.14, dt);
      const L = light.current;
      const nx = L.x + (target.x - L.x) * k;
      const ny = L.y + (target.y - L.y) * k;
      const na = L.a + ((target.seen ? 1 : 0.28) - L.a) * follow(0.08, dt);
      if (Math.abs(nx - L.x) + Math.abs(ny - L.y) + Math.abs(na - L.a) > 0.05) dirty.current = true;
      light.current = { x: nx, y: ny, a: na };
    }

    if (callbacks.current.onTime && (Math.abs(c.t - c.lastReport) >= 0.1 || dirty.current)) {
      c.lastReport = c.t;
      callbacks.current.onTime(c.t, c.playing);
    }

    if (!dirty.current) return;
    dirty.current = false;
    draw(canvas, view, c.t);
  }, animating);

  function background(view: PitchView): HTMLCanvasElement {
    const key = `${size.w}x${size.h}@${size.dpr}`;
    if (bg.current?.key === key) return bg.current.canvas;
    const canvas = bg.current?.canvas ?? document.createElement("canvas");
    const ctx = prepare(canvas, size);
    if (ctx) {
      ctx.fillStyle = COLORS.dusk;
      ctx.fillRect(0, 0, size.w, size.h);
      drawPitch(ctx, view, field, { grass: 0.9, lines: 0.17 });
    }
    bg.current = { canvas, key };
    return canvas;
  }

  function draw(canvas: HTMLCanvasElement, v: PitchView, t: number) {
    const ctx = prepare(canvas, size);
    if (!ctx) return;
    ctx.clearRect(0, 0, size.w, size.h);
    ctx.drawImage(background(v), 0, 0, size.w, size.h);

    if (overlay.kind === "band") drawBand(ctx, v, overlay);
    if (overlay.kind === "bands") for (const [from, to] of overlay.ranges) drawBand(ctx, v, { kind: "band", axis: overlay.axis, from, to });

    if (mode === "heat") {
      // Mute the field, keep the player's light.
      ctx.fillStyle = "rgba(14,20,24,0.45)";
      ctx.fillRect(v.ox, v.oy, v.w, v.h);
      const h = heat.current;
      if (h && h.key === heatKey) {
        ctx.save();
        ctx.imageSmoothingEnabled = true;
        ctx.imageSmoothingQuality = "high";
        if (supportsCanvasFilter(ctx)) {
          ctx.globalCompositeOperation = "lighter";
          ctx.globalAlpha = 0.55;
          ctx.filter = `blur(${Math.max(6, v.s * 0.9)}px)`;
          ctx.drawImage(h.small, v.ox, v.oy, v.w, v.h);
          ctx.filter = "none";
          ctx.globalAlpha = 1;
          ctx.globalCompositeOperation = "source-over";
        }
        ctx.drawImage(h.small, v.ox, v.oy, v.w, v.h);
        ctx.restore();
      }
    } else {
      drawOthers(ctx, v, t);
      if (showBall) drawBall(ctx, v, t);
      if (overlay.kind === "window" && focus) drawPath(ctx, v, focus, overlay.span, 0.38);
    }

    vignette(ctx, size.w, size.h, 0.5);

    if (mode === "replay" && focus && fullPath) drawWholePath(ctx, v, focus);

    if (mode === "replay" && focus) {
      const L = light.current;
      if (L) lightPool(ctx, L.x, L.y, Math.max(26, v.s * 3.6), L.a);
      drawTrail(ctx, v, focus, t);
      const p = positionAt(focus, t, data.hz);
      if (p) youMark(ctx, px(v, p[0]), py(v, p[1]), Math.max(4, v.s * 0.32));
      else if (L) {
        ctx.save();
        ctx.font = "500 10px 'Geist Mono Variable', ui-monospace, monospace";
        ctx.fillStyle = "rgba(232,237,240,0.55)";
        ctx.textAlign = "center";
        ctx.fillText("OUT OF VIEW", L.x, L.y - Math.max(14, v.s * 1.2));
        ctx.restore();
      }
    }
  }

  function drawBand(ctx: CanvasRenderingContext2D, v: PitchView, o: Extract<Overlay, { kind: "band" }>) {
    const x0 = o.axis === "x" ? px(v, o.from) : v.ox;
    const x1 = o.axis === "x" ? px(v, o.to) : v.ox + v.w;
    const y0 = o.axis === "y" ? py(v, o.from) : v.oy;
    const y1 = o.axis === "y" ? py(v, o.to) : v.oy + v.h;
    ctx.save();
    const g = o.axis === "y" ? ctx.createLinearGradient(0, y0, 0, y1) : ctx.createLinearGradient(x0, 0, x1, 0);
    g.addColorStop(0, "rgba(215,255,83,0.02)");
    g.addColorStop(0.5, "rgba(215,255,83,0.08)");
    g.addColorStop(1, "rgba(215,255,83,0.02)");
    ctx.fillStyle = g;
    ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
    ctx.setLineDash([4, 6]);
    ctx.strokeStyle = "rgba(215,255,83,0.4)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    if (o.axis === "y") {
      ctx.moveTo(x0, y0);
      ctx.lineTo(x1, y0);
      ctx.moveTo(x0, y1);
      ctx.lineTo(x1, y1);
    } else {
      ctx.moveTo(x0, y0);
      ctx.lineTo(x0, y1);
      ctx.moveTo(x1, y0);
      ctx.lineTo(x1, y1);
    }
    ctx.stroke();
    ctx.restore();
  }

  function drawOthers(ctx: CanvasRenderingContext2D, v: PitchView, t: number) {
    const dim = others === "dim" ? 0.3 : 1;
    const r = Math.max(3.4, v.s * 0.3);
    for (const tr of data.tracks) {
      if (tr.key === focusKey) continue;
      const p = positionAt(tr, t, data.hz);
      if (!p) continue;
      const x = px(v, p[0]);
      const y = py(v, p[1]);
      ctx.save();
      if (tr.role === "official") {
        ctx.globalAlpha = 0.35 * dim;
        ctx.fillStyle = COLORS.neutral;
        ctx.beginPath();
        ctx.arc(x, y, r * 0.6, 0, Math.PI * 2);
        ctx.fill();
      } else if (tr.team) {
        const color = kitColor(data.bundle.teams[tr.team]?.kit);
        const mine = focusTeam !== null && tr.team === focusTeam;
        ctx.globalAlpha = (mine ? 0.95 : 0.9) * dim;
        ctx.beginPath();
        ctx.arc(x, y, r, 0, Math.PI * 2);
        if (mine) {
          ctx.fillStyle = color;
          ctx.fill();
        } else {
          ctx.strokeStyle = color;
          ctx.lineWidth = Math.max(1.4, r * 0.38);
          ctx.stroke();
        }
      } else {
        // Keepers rotate and some labels are under review: drawn without a team claim.
        ctx.globalAlpha = 0.55 * dim;
        ctx.strokeStyle = COLORS.chalkDim;
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        if (tr.role === "keeper") {
          ctx.rect(x - r * 0.8, y - r * 0.8, r * 1.6, r * 1.6);
        } else {
          ctx.arc(x, y, r * 0.8, 0, Math.PI * 2);
        }
        ctx.stroke();
      }
      ctx.restore();
    }
  }

  function drawBall(ctx: CanvasRenderingContext2D, v: PitchView, t: number) {
    const i = Math.round(t * data.hz);
    const x = data.ball.x[i];
    if (!Number.isFinite(x)) return;
    const bx = px(v, x);
    const by = py(v, data.ball.y[i]);
    const r = Math.max(2.2, v.s * 0.16);
    ctx.save();
    if (data.ball.measured[i]) {
      ctx.fillStyle = "rgba(232,237,240,0.95)";
      ctx.shadowColor = "rgba(232,237,240,0.7)";
      ctx.shadowBlur = 8;
      ctx.beginPath();
      ctx.arc(bx, by, r, 0, Math.PI * 2);
      ctx.fill();
    } else {
      ctx.strokeStyle = "rgba(232,237,240,0.55)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(bx, by, r, 0, Math.PI * 2);
      ctx.stroke();
    }
    ctx.restore();
  }

  function paceColor(i: number, alpha: number): string {
    const sp = focusSpeed?.[i];
    if (sp === undefined || !Number.isFinite(sp)) return `rgba(215,255,83,${alpha})`;
    const band = PACE.find((b) => sp < b.max) ?? PACE[PACE.length - 1];
    const [r, g, b, a] = band.color;
    return `rgba(${r},${g},${b},${a * alpha})`;
  }

  function drawTrail(ctx: CanvasRenderingContext2D, v: PitchView, tr: Track, t: number) {
    const end = Math.floor(t * data.hz);
    const start = Math.max(0, end - Math.round(trailSeconds * data.hz));
    ctx.save();
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    for (let i = start + 1; i <= end; i++) {
      const x0 = tr.x[i - 1];
      const x1 = tr.x[i];
      if (!Number.isFinite(x0) || !Number.isFinite(x1)) continue;
      const age = (end - i) / Math.max(1, end - start);
      const alpha = (1 - age) ** 1.6;
      ctx.strokeStyle = overlay.kind === "pace" ? paceColor(i, alpha) : `rgba(215,255,83,${0.9 * alpha})`;
      ctx.lineWidth = Math.max(1.5, v.s * 0.2) * (0.45 + 0.55 * (1 - age));
      ctx.beginPath();
      ctx.moveTo(px(v, x0), py(v, tr.y[i - 1]));
      ctx.lineTo(px(v, x1), py(v, tr.y[i]));
      ctx.stroke();
    }
    ctx.restore();
  }

  function drawWholePath(ctx: CanvasRenderingContext2D, v: PitchView, tr: Track) {
    ctx.save();
    ctx.strokeStyle = "rgba(215,255,83,0.16)";
    ctx.lineWidth = Math.max(1.2, v.s * 0.12);
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.beginPath();
    let pen = false;
    for (let i = 0; i < tr.x.length; i += 2) {
      const x = tr.x[i];
      if (!Number.isFinite(x)) {
        pen = false;
        continue;
      }
      if (pen) ctx.lineTo(px(v, x), py(v, tr.y[i]));
      else ctx.moveTo(px(v, x), py(v, tr.y[i]));
      pen = true;
    }
    ctx.stroke();
    ctx.restore();
  }

  function drawPath(ctx: CanvasRenderingContext2D, v: PitchView, tr: Track, s: Span, alpha: number) {
    const from = Math.floor(s.start * data.hz);
    const to = Math.min(tr.x.length - 1, Math.ceil(s.end * data.hz));
    ctx.save();
    ctx.strokeStyle = `rgba(215,255,83,${alpha})`;
    ctx.lineWidth = Math.max(1.2, v.s * 0.12);
    ctx.setLineDash([2, 5]);
    ctx.lineCap = "round";
    ctx.beginPath();
    let pen = false;
    for (let i = from; i <= to; i++) {
      const x = tr.x[i];
      if (!Number.isFinite(x)) {
        pen = false;
        continue;
      }
      const X = px(v, x);
      const Y = py(v, tr.y[i]);
      if (pen) ctx.lineTo(X, Y);
      else ctx.moveTo(X, Y);
      pen = true;
    }
    ctx.stroke();
    ctx.restore();
  }

  return (
    <div ref={wrapRef} className={`pitch ${className ?? ""}`}>
      <canvas ref={canvasRef} role="img" aria-label={ariaLabel} />
    </div>
  );
}
