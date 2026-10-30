import type { CSSProperties } from "react";
import { ZONE_KMH } from "../../data/numbers";

// A number on a line: where it sits on a scale that means something and, once you've
// found yourself in another match, where the same number sat then. As it arrives the
// dot travels from then to now; the words beside it say whether that gap is real.

const SPEED_ZONES = [
  { id: "walk", label: "Walk", from: 0, to: ZONE_KMH.jog },
  { id: "jog", label: "Jog", from: ZONE_KMH.jog, to: ZONE_KMH.run },
  { id: "run", label: "Run", from: ZONE_KMH.run, to: ZONE_KMH.sprint },
  { id: "sprint", label: "Sprint", from: ZONE_KMH.sprint, to: ZONE_KMH.max },
] as const;

export function Ruler({ now, then = null, max, zones = false, unit, label }: { now: number; then?: number | null; max: number; zones?: boolean; unit: string; label: string }) {
  const at = (v: number) => `${Math.max(0, Math.min(100, (v / max) * 100))}%`;
  const style = { "--now": at(now), "--from": at(then ?? 0) } as CSSProperties;
  return (
    <div className={`mg-ruler ${then !== null ? "has-then" : ""}`} role="img" aria-label={label} style={style}>
      <span className="mg-ruler-track">
        {zones && SPEED_ZONES.map((z) => <i key={z.id} className={`mg-ruler-zone mg-ruler-zone--${z.id}`} style={{ left: at(z.from), width: `calc(${at(z.to)} - ${at(z.from)})` }} />)}
      </span>
      {then !== null && <span className="mg-ruler-then" style={{ left: at(then) }} />}
      <span className="mg-ruler-now" />
      <span className="mg-ruler-scale" aria-hidden="true">
        {zones ? (
          SPEED_ZONES.map((z) => (
            <span key={z.id} style={{ left: at((z.from + z.to) / 2) }}>
              {z.label}
            </span>
          ))
        ) : (
          <>
            <span className="is-start">0</span>
            <span className="is-end">
              {max} {unit}
            </span>
          </>
        )}
      </span>
    </div>
  );
}
