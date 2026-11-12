import { type CSSProperties, useEffect, useRef } from "react";
import type { Span } from "../../data/analysis";
import { type BallCloseness, NEAR_M } from "../../data/ballClose";
import { formatClock, roundTo } from "../../data/trust";
import type { Ball, Field } from "../../data/types";
import { prepare, useElementSize } from "../../lib/canvas";
import { drawPitch, fitPitch, px, py } from "../../lib/pitch";
import { type TurfGlow, createTurfGlow } from "../../lib/turfGlow";
import { LightBadge } from "../LightBadge";

// You and the ball: what the cameras can say today without knowing who touched it.
// A night card, like Your pace: the pitch with the ball's light on it (where the ball
// spent the match) and your line across it, then one bar a second for how close you
// were, and how long you were near it.

/** a bar is full height at the ball and flat at this many metres from it */
const FAR_M = 30;
const BASE = 49.5;
/** the ball's light: floodlight white, so it never reads as you (lime) */
const BALL_TINT: [number, number, number] = [0.93, 0.96, 1.0];

function BallMap({ field, ball, track, hz, id }: { field: Field; ball: Ball; track: { x: Float32Array; y: Float32Array }; hz: number; id: string }) {
  const box = useRef<HTMLDivElement>(null);
  const pitch = useRef<HTMLCanvasElement>(null);
  const light = useRef<HTMLCanvasElement>(null);
  const glow = useRef<TurfGlow | null | undefined>(undefined);
  const size = useElementSize(box);

  useEffect(() => {
    const canvas = pitch.current;
    if (!canvas || size.w === 0) return;
    const ctx = prepare(canvas, size);
    if (!ctx) return;
    const v = fitPitch(size.w, size.h, field, 8);
    ctx.clearRect(0, 0, size.w, size.h);
    drawPitch(ctx, v, field, { grass: 0.8, lines: 0.18 });
    // where you were: one thin lime line, broken wherever the cameras lost you
    ctx.strokeStyle = "rgba(215,255,83,0.78)";
    ctx.lineWidth = 1.4;
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    ctx.beginPath();
    let pen = false;
    for (let i = 0; i < track.x.length; i++) {
      if (!Number.isFinite(track.x[i]) || !Number.isFinite(track.y[i])) {
        pen = false;
        continue;
      }
      if (pen) ctx.lineTo(px(v, track.x[i]), py(v, track.y[i]));
      else ctx.moveTo(px(v, track.x[i]), py(v, track.y[i]));
      pen = true;
    }
    ctx.stroke();
    // where the ball was: light on the turf (a shader layer; without WebGL2, small dots)
    if (light.current && glow.current === undefined) glow.current = createTurfGlow(light.current);
    if (glow.current) {
      glow.current.draw({ w: size.w, h: size.h, dpr: size.dpr, view: v, field, trail: ball, hz, lo: 0, hi: ball.x.length - 1, amount: 1, id: `ball-${id}`, tint: BALL_TINT, gain: 1.1, rings: false, reach: 3.6, warmth: 2.5, curve: 0.6 });
    } else {
      ctx.fillStyle = "rgba(236,244,255,0.16)";
      for (let i = 0; i < ball.x.length; i += 2) {
        if (!Number.isFinite(ball.x[i])) continue;
        ctx.beginPath();
        ctx.arc(px(v, ball.x[i]), py(v, ball.y[i]), 2.2, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }, [size, field, ball, track, hz, id]);

  useEffect(() => () => glow.current?.destroy(), []);

  return (
    <div className="mg-ballmap" ref={box} style={{ aspectRatio: `${field.length_m} / ${field.width_m}` }}>
      <canvas ref={pitch} role="img" aria-label="The pitch from above: light where the ball spent the match, and a lime line where you were." />
      <canvas ref={light} className="mg-ballmap-light" aria-hidden="true" />
    </div>
  );
}

export function BallCard({
  close,
  field,
  ball,
  track,
  hz,
  id,
  duration,
  onWatch,
}: {
  close: BallCloseness;
  field: Field;
  ball: Ball;
  track: { x: Float32Array; y: Float32Array };
  hz: number;
  id: string;
  duration: number;
  onWatch: (span: Span, label: string) => void;
}) {
  const at = (t: number) => `${(t / duration) * 100}%`;
  const height = (dist: number) => Math.max(1.5, Math.min(1, 1 - dist / FAR_M) * 46);
  const near = roundTo(close.nearS, 5);
  const closest = close.closest;

  return (
    <div className="mg-pace mg-ballcard night night-card">
      <div className="mg-card-head">
        <p className="t-label warm">You and the ball</p>
        <LightBadge light="soft" />
      </div>
      <BallMap field={field} ball={ball} track={track} hz={hz} id={id} />
      <p className="mg-ballcard-key">
        <span>
          <i className="mg-ballcard-ball" aria-hidden="true" />
          Where the ball spent the match
        </span>
        <span>
          <i className="mg-ballcard-you" aria-hidden="true" />
          Where you were
        </span>
      </p>
      <p className="mg-ballcard-line">
        {near > 0 ? (
          <>
            Near the ball for <em>about {near} s</em>
          </>
        ) : (
          <>
            You stayed <em>away from the ball</em>
          </>
        )}
      </p>
      <p className="mg-ballcard-note">
        Within {NEAR_M} m of it, out of the {close.bothSeenS} s we could see you and the ball together.
      </p>
      <div className="mg-strip">
        <div className="mg-strip-plot">
          <svg viewBox={`0 0 ${duration} 50`} preserveAspectRatio="none" role="img" aria-label={`How close you were to the ball over the ${Math.round(duration)} seconds, one bar per second: taller is closer, gaps are where the cameras lost you or the ball.`}>
            <line x1={0} x2={duration} y1={BASE} y2={BASE} className="mg-strip-base" />
            {close.seconds.map((s, i) =>
              s.dist === null ? (
                <rect key={s.t} x={s.t + 0.3} y={BASE - 1.2} width={0.4} height={1.2} className="mg-strip-gap" />
              ) : (
                <rect key={s.t} x={s.t + 0.12} y={BASE - height(s.dist)} width={0.76} height={height(s.dist)} className={`mg-strip-bar ${s.dist <= NEAR_M ? "mg-pace--run" : "mg-pace--walk"}`} style={{ "--i": i } as CSSProperties} />
              ),
            )}
          </svg>
        </div>
        <div className="mg-strip-axis" aria-hidden="true">
          {[0, 30, 60, 90]
            .filter((s) => s <= duration)
            .map((s) => (
              <span key={s} style={{ left: at(s) }}>
                {formatClock(s)}
              </span>
            ))}
        </div>
        {closest && (
          <div className="mg-strip-keys">
            <button type="button" className="mg-key-chip" onClick={() => onWatch({ start: Math.max(0, closest.t - 3), end: Math.min(duration, closest.t + 4) }, "Closest to the ball")}>
              <i className="mg-key-fast" aria-hidden="true" />
              Closest · {formatClock(closest.t)}
              <span className="play-glyph" aria-hidden="true" />
            </button>
          </div>
        )}
      </div>
      <p className="mg-ballcard-foot">Taller bars are closer. This is distance, not touches: who touched the ball stays held back.</p>
    </div>
  );
}
