import type { CSSProperties } from "react";
import type { Span } from "../../data/analysis";
import type { PaceSecond } from "../../data/numbers";
import { clockTicks } from "../../data/duration";
import { formatClock } from "../../data/trust";

// Your pace one bar at a time (a second each in a short sample, about ten seconds in a whole
// match), coloured walk / jog / run / sprint, a gap wherever the cameras lost you. Your
// busiest stretch is boxed and your fastest second marked, and both open the real footage.

const TOP_MPS = 7;
const BASE = 49.5;

export function PaceStrip({
  seconds,
  duration,
  busiest,
  fastest,
  fastestLabel,
  label,
  onWatch,
}: {
  seconds: PaceSecond[];
  duration: number;
  busiest: Span | null;
  fastest: number | null;
  fastestLabel: string | null;
  label: string;
  onWatch: (span: Span, label: string) => void;
}) {
  const at = (t: number) => `${(t / duration) * 100}%`;
  // One-second bars share a fixed scale. Wider bars average several seconds, so they never get near
  // a sprint: they scale to the strip's own peak, and the colours still say walk, jog, run or sprint.
  const binned = seconds.some((s) => s.dur > 1);
  const top = binned ? Math.max(3, ...seconds.map((s) => s.speed ?? 0)) * 1.1 : TOP_MPS;
  const height = (speed: number) => Math.max(1.5, Math.min(1, speed / top) * 46);
  const fastSpeed = fastest !== null ? seconds.find((s) => fastest >= s.t && fastest < s.t + s.dur)?.speed ?? null : null;
  const fastTop = fastSpeed ? ((BASE - height(fastSpeed)) / 50) * 100 : null;

  return (
    <div className="mg-strip">
      <div className="mg-strip-plot">
        <svg viewBox={`0 0 ${duration} 50`} preserveAspectRatio="none" role="img" aria-label={label}>
          <line x1={0} x2={duration} y1={BASE} y2={BASE} className="mg-strip-base" />
          {seconds.map((s, i) =>
            s.speed === null ? (
              <rect key={s.t} x={s.t + s.dur * 0.3} y={BASE - 1.2} width={s.dur * 0.4} height={1.2} className="mg-strip-gap" />
            ) : (
              <rect
                key={s.t}
                x={s.t + s.dur * 0.12}
                y={BASE - height(s.speed)}
                width={s.dur * 0.76}
                height={height(s.speed)}
                className={`mg-strip-bar mg-pace--${s.pace}`}
                style={{ "--i": i } as CSSProperties}
              />
            ),
          )}
        </svg>
        {busiest && <span className="mg-strip-busy" style={{ left: at(busiest.start), width: `calc(${at(busiest.end)} - ${at(busiest.start)})` }} aria-hidden="true" />}
        {fastest !== null && fastTop !== null && <span className="mg-strip-fast" style={{ left: at(fastest), top: `${fastTop}%` }} aria-hidden="true" />}
      </div>
      <div className="mg-strip-axis" aria-hidden="true">
        {clockTicks(duration).map((s) => (
          <span key={s} style={{ left: at(s) }}>
            {formatClock(s)}
          </span>
        ))}
      </div>
      {(busiest || (fastest !== null && fastestLabel)) && (
        <div className="mg-strip-keys">
          {busiest && (
            <button type="button" className="mg-key-chip" onClick={() => onWatch(busiest, "Your busiest 15 seconds")}>
              <i className="mg-key-busy" aria-hidden="true" />
              Busiest 15 s · {formatClock(busiest.start)}–{formatClock(busiest.end)}
              <span className="play-glyph" aria-hidden="true" />
            </button>
          )}
          {fastest !== null && fastestLabel && (
            <button type="button" className="mg-key-chip" onClick={() => onWatch({ start: Math.max(0, fastest - 3), end: Math.min(duration, fastest + 3) }, "Your fastest second")}>
              <i className="mg-key-fast" aria-hidden="true" />
              Fastest · {fastestLabel} · {formatClock(fastest)}
              <span className="play-glyph" aria-hidden="true" />
            </button>
          )}
        </div>
      )}
    </div>
  );
}
