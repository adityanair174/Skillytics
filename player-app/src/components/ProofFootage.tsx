import { useEffect, useMemo, useRef, useState } from "react";
import type { Span } from "../data/analysis";
import { smoothForDisplay } from "../data/load";
import { type Cam, type Footage, type ReplayDoc, boxAt, fitCamera, footageFrom, loadReplayDoc } from "../data/replay";
import type { MatchData } from "../data/types";
import { prepare, useElementSize } from "../lib/canvas";
import { type Fit, project } from "../lib/homography";
import { easeInOutCubic, useFrame } from "../lib/motion";
import { containRect, paintSpotlight } from "../lib/spotlight";

// The moment, on the real footage: the light finds you, the play runs, then it freezes and
// your path through it draws itself on the frame in lime. "There."

interface Props {
  data: MatchData;
  playerKey: string;
  moment: Span;
  name: string | null;
  onDone: () => void;
  /** no footage on this device: the reveal carries on without it */
  onUnavailable: () => void;
}

const LEAD_S = 1;
const TAIL_S = 0.4;
const DRAW_S = 1.3;

export function ProofFootage({ data, playerKey, moment, name, onDone, onUnavailable }: Props) {
  const [doc, setDoc] = useState<ReplayDoc | null>(null);
  const [ready, setReady] = useState(false);
  const [frozen, setFrozen] = useState<number | null>(null);
  const video = useRef<HTMLVideoElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const wrap = useRef<HTMLDivElement>(null);
  const size = useElementSize(wrap);
  const done = useRef(false);

  useEffect(() => {
    let alive = true;
    loadReplayDoc(data.base).then((d) => {
      if (!alive) return;
      if (!d || !d.players[playerKey]) onUnavailable();
      else setDoc(d);
    });
    return () => {
      alive = false;
    };
  }, [data.base, playerKey]); // eslint-disable-line react-hooks/exhaustive-deps

  const footage: Footage | null = useMemo(() => (doc ? footageFrom(doc, data.base, playerKey) : null), [doc, data.base, playerKey]);
  // one camera for the whole moment: the one that saw you most of it
  const cam: Cam = useMemo(() => {
    if (!footage) return "right";
    const votes = { left: 0, right: 0 };
    for (let i = Math.floor(moment.start * footage.hz); i <= Math.ceil(moment.end * footage.hz); i++) {
      const c = footage.auto[i];
      if (c) votes[c] += 1;
    }
    return votes.left > votes.right ? "left" : "right";
  }, [footage, moment]);
  const fit: Fit | null = useMemo(() => (doc ? fitCamera(doc, data, cam, moment.start, moment.end) : null), [doc, data, cam, moment]);
  const trail = useMemo(() => {
    const track = data.byKey.get(playerKey);
    return track ? smoothForDisplay(track, 2) : null;
  }, [data, playerKey]);

  useEffect(() => {
    const v = video.current;
    if (!v || !ready) return;
    v.currentTime = Math.max(0, moment.start - LEAD_S);
    v.play().catch(() => {});
  }, [ready, moment.start]);

  useFrame(
    (_dt, now) => {
      const v = video.current;
      const c = canvas.current;
      if (!v || !c || !footage || size.w === 0) return;
      const time = v.currentTime;
      if (frozen === null && time >= moment.end + TAIL_S) {
        v.pause();
        setFrozen(now);
      }
      const ctx = prepare(c, size);
      if (!ctx) return;
      ctx.clearRect(0, 0, size.w, size.h);
      const [fw, fh] = footage.frame;
      const r = containRect(fw, fh, size.w, size.h);
      const b = boxAt(footage.boxes[cam], Math.min(time, moment.end + TAIL_S), footage.hz);
      if (b) paintSpotlight(ctx, r, [r.x + b[0] * r.scale, r.y + b[1] * r.scale, r.x + b[2] * r.scale, r.y + b[3] * r.scale], 1, name);
      if (frozen === null) return;
      const p = easeInOutCubic(Math.min(1, (now - frozen) / 1000 / DRAW_S));
      ctx.fillStyle = `rgba(6,9,11,${0.25 * p})`;
      ctx.fillRect(r.x, r.y, r.w, r.h);
      let end: { x: number; y: number } | null = b ? { x: r.x + ((b[0] + b[2]) / 2) * r.scale, y: r.y + b[3] * r.scale } : null;
      if (fit && trail) {
        const i0 = Math.floor(moment.start * data.hz);
        const i1 = Math.min(trail.x.length - 1, Math.ceil(moment.end * data.hz));
        const last = i0 + Math.floor((i1 - i0) * p);
        ctx.save();
        ctx.strokeStyle = "#D7FF53";
        ctx.lineWidth = 4;
        ctx.lineCap = "round";
        ctx.lineJoin = "round";
        ctx.shadowColor = "rgba(215,255,83,0.8)";
        ctx.shadowBlur = 12;
        ctx.beginPath();
        let pen = false;
        for (let i = i0; i <= last; i++) {
          const q = Number.isFinite(trail.x[i]) ? project(fit.inv, { x: trail.x[i], y: trail.y[i] }) : null;
          if (!q) {
            pen = false;
            continue;
          }
          const sx = r.x + q.x * r.scale;
          const sy = r.y + q.y * r.scale;
          if (pen) ctx.lineTo(sx, sy);
          else ctx.moveTo(sx, sy);
          pen = true;
          end = { x: sx, y: sy };
        }
        ctx.stroke();
        ctx.restore();
      }
      if (p >= 1 && end) {
        ctx.save();
        ctx.font = "italic 400 26px 'Fraunces Variable', Georgia, serif";
        const w = ctx.measureText("There.").width + 28;
        // below and to the right of your feet, clear of the name above your head
        const x = Math.min(r.x + r.w - w - 8, Math.max(r.x + 8, end.x + 14));
        const y = Math.min(r.y + r.h - 24, end.y + 38);
        ctx.fillStyle = "#D7FF53";
        ctx.beginPath();
        ctx.roundRect(x, y - 22, w, 40, 20);
        ctx.fill();
        ctx.fillStyle = "#20242B";
        ctx.fillText("There.", x + 14, y + 6);
        ctx.restore();
        if (!done.current && now - frozen > (DRAW_S + 1.4) * 1000) {
          done.current = true;
          onDone();
        }
      }
    },
    !!footage && ready,
  );

  return (
    <div className="pf-footage" ref={wrap}>
      {footage && (
        <video
          ref={video}
          src={footage.src[cam]}
          muted
          playsInline
          preload="auto"
          onLoadedData={() => setReady(true)}
          aria-label={`${footage.label[cam]} footage of the moment`}
        />
      )}
      <canvas ref={canvas} aria-hidden="true" />
      {!ready && <span className="lr-loading">Finding the moment…</span>}
    </div>
  );
}
