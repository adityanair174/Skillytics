import type { MetricSpec, SeasonPoint } from "../data/season";

// Your season as one line: a point per match you've played, in order, across the season's slots,
// then the next match waiting. A match where the number is held back is a hollow ring with no line
// through it: gaps stay gaps.

const W = 320;
const H = 132;
const PAD_X = 16;
const TOP = 30;
const BOTTOM = 26;

export function SeasonChart({ points, spec, slots = 12 }: { points: SeasonPoint[]; spec: MetricSpec; slots?: number }) {
  const count = Math.max(slots, points.length + 1);
  const x = (i: number) => PAD_X + (i * (W - 2 * PAD_X)) / (count - 1);
  const values = points.map((p) => p.value).filter((v): v is number => v !== null);
  const lo = values.length ? Math.min(...values) : 0;
  const hi = values.length ? Math.max(...values) : 1;
  const span = hi - lo || Math.max(1, hi * 0.2);
  const mid = (lo + hi) / 2;
  const y = (v: number) => {
    const t = values.length > 1 && hi > lo ? (v - lo) / span : 0.5 + (v - mid) / (span * 2);
    // a little room above the axis, so the lowest match never sits on it
    return TOP + (1 - t) * (H - TOP - BOTTOM - 12);
  };
  const latest = [...points].reverse().find((p) => p.value !== null) ?? null;
  const latestIndex = latest ? points.indexOf(latest) : -1;
  // the latest value reads beside its dot: to the right, unless that would run off the edge
  const labelRight = latestIndex >= 0 && x(latestIndex) + 10 + 78 <= W;

  // the line breaks wherever a match's number is held back
  const runs: string[] = [];
  let d = "";
  points.forEach((p, i) => {
    if (p.value === null) {
      if (d) runs.push(d);
      d = "";
      return;
    }
    d += `${d ? "L" : "M"}${x(i).toFixed(1)} ${y(p.value).toFixed(1)}`;
  });
  if (d) runs.push(d);

  return (
    <svg
      className="season-chart"
      viewBox={`0 0 ${W} ${H}`}
      role="img"
      aria-label={`${spec.label} across your season: ${points.map((p) => `${p.title} ${p.value === null ? "held back" : `${spec.shown(p.value)} ${spec.unit(p.value)}`}`).join(", ")}.`}
    >
      <line x1={PAD_X} x2={W - PAD_X} y1={H - BOTTOM + 8} y2={H - BOTTOM + 8} className="season-axis" />
      {Array.from({ length: count }, (_, i) => (
        <circle key={i} cx={x(i)} cy={H - BOTTOM + 8} r={i < points.length ? 2.2 : 1.6} className={i < points.length ? "season-tick is-played" : "season-tick"} />
      ))}
      {runs.map((path) => (
        <path key={path} d={path} className="season-line" />
      ))}
      {points.map((p, i) =>
        p.value === null ? (
          <circle key={p.id} cx={x(i)} cy={(TOP + H - BOTTOM) / 2} r={5} className="season-held" />
        ) : (
          <circle key={p.id} cx={x(i)} cy={y(p.value)} r={i === latestIndex ? 6 : 4.5} className={i === latestIndex ? "season-dot is-latest" : "season-dot"} />
        ),
      )}
      {/* the next match: the next slot on the axis, waiting */}
      <circle cx={x(points.length)} cy={H - BOTTOM + 8} r={5} className="season-next" />
      {latest && latest.value !== null && (
        <>
          <text x={labelRight ? x(latestIndex) + 10 : x(latestIndex) - 10} y={y(latest.value) + 4} className="season-value" textAnchor={labelRight ? "start" : "end"}>
            {spec.shown(latest.value)} {spec.unit(latest.value)}
          </text>
          <text x={latestIndex === 0 ? x(0) : x(latestIndex)} y={H - 4} className="season-label" textAnchor={latestIndex === 0 ? "start" : "end"}>
            {latest.title}
          </text>
        </>
      )}
    </svg>
  );
}
