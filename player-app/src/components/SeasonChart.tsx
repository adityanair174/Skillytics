import { useRef } from "react";
import type { SeasonPoint } from "../data/season";
import { useInView } from "../lib/motion";

// The shape of getting better. Only match 1 is real; the rest are illustrative and drawn
// hollow and dashed so they can never be mistaken for the player's data.

export function SeasonChart({ points, unit }: { points: SeasonPoint[]; unit: string }) {
  const ref = useRef<SVGSVGElement>(null);
  const seen = useInView(ref, "0px", true);
  const W = 640;
  const H = 240;
  const pad = { l: 36, r: 16, t: 20, b: 34 };
  const values = points.map((p) => p.value);
  const lo = Math.floor((Math.min(...values) - 6) / 10) * 10;
  const hi = Math.ceil((Math.max(...values) + 6) / 10) * 10;
  const x = (m: number) => pad.l + ((m - 1) / (points.length - 1)) * (W - pad.l - pad.r);
  const y = (v: number) => pad.t + (1 - (v - lo) / (hi - lo)) * (H - pad.t - pad.b);
  const path = points.map((p, i) => `${i ? "L" : "M"}${x(p.match).toFixed(1)},${y(p.value).toFixed(1)}`).join(" ");
  const ticks = [lo, (lo + hi) / 2, hi];
  const real = points.filter((p) => !p.illustrative);

  return (
    <svg ref={ref} className={`season ${seen ? "is-in" : ""}`} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Illustrative season of ${points.length} matches. Only match 1 is your real data; the rest show what the chart will look like.`}>
      {ticks.map((t) => (
        <g key={t}>
          <line x1={pad.l} x2={W - pad.r} y1={y(t)} y2={y(t)} className="season-grid" />
          <text x={pad.l - 8} y={y(t) + 4} textAnchor="end" className="season-tick">
            {Math.round(t)}
          </text>
        </g>
      ))}
      <text x={W - pad.r} y={pad.t + 4} textAnchor="end" className="season-watermark">
        ILLUSTRATIVE · NOT YOUR DATA
      </text>
      <path d={path} className="season-line" pathLength={1} />
      {points.map((p) =>
        p.illustrative ? (
          <circle key={p.match} cx={x(p.match)} cy={y(p.value)} r={3.2} className="season-dot season-dot--ill" />
        ) : null,
      )}
      {real.map((p) => (
        <g key={`real-${p.match}`}>
          <circle cx={x(p.match)} cy={y(p.value)} r={11} className="season-halo" />
          <circle cx={x(p.match)} cy={y(p.value)} r={5} className="season-dot season-dot--real" />
        </g>
      ))}
      {[1, 5, 10, 15, 20].filter((m) => m <= points.length).map((m) => (
        <text key={m} x={x(m)} y={H - 10} textAnchor="middle" className="season-tick">
          {m === 1 ? "Match 1" : m}
        </text>
      ))}
      <text x={pad.l} y={12} className="season-tick">
        {unit}
      </text>
    </svg>
  );
}
