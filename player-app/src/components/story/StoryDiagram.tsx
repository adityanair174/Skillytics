import { type ReactNode, useId, useMemo } from "react";
import { type Band, bandSpan } from "../../data/analysis";
import { type Session, sessionMinutes } from "../../data/edge";
import { speedWave } from "../../data/game";
import type { Overlay } from "../../data/insights";
import { positionAt, smoothForDisplay } from "../../data/load";
import type { PlayerView } from "../../data/match";
import type { Frame } from "../../data/story";
import { formatClock } from "../../data/trust";
import type { Field, MatchData } from "../../data/types";
import { arrowTarget } from "../../lib/diagram";
import { COLORS, kitColor } from "../../lib/pitch";

// The story drawn as clean diagrams: flat, legible at card size, every mark from real
// data. Lines draw themselves (.draw) and marks arrive as lock-ons (.pop) once `live`.

const W = 400;
const H = 290;
const BALL = "#E8EDF0";
const LIME = COLORS.you;
const CHALK = "#E8EDF0";

interface Geom {
  ox: number;
  oy: number;
  s: number;
  w: number;
  h: number;
}

function geom(field: Field, pad = 10): Geom {
  const s = Math.min((W - 2 * pad) / field.length_m, (H - 2 * pad) / field.width_m);
  const w = field.length_m * s;
  const h = field.width_m * s;
  return { ox: (W - w) / 2, oy: (H - h) / 2, s, w, h };
}

const X = (g: Geom, x: number) => g.ox + x * g.s;
const Y = (g: Geom, y: number) => g.oy + y * g.s;

function bandsOf(overlay: Overlay): { axis: "x" | "y"; ranges: [number, number][] } | null {
  if (overlay.kind === "band") return { axis: overlay.axis, ranges: [[overlay.from, overlay.to]] };
  if (overlay.kind === "bands") return { axis: overlay.axis, ranges: overlay.ranges };
  return null;
}

function Pitch({ g, field, bands, strong = false }: { g: Geom; field: Field; bands?: { axis: "x" | "y"; ranges: [number, number][] } | null; strong?: boolean }) {
  const stripe = field.length_m / 10;
  const mid = X(g, field.halfway_x_m);
  const goalTop = Y(g, field.goal_centre_y_m - field.goal_width_m / 2);
  const goalH = field.goal_width_m * g.s;
  const depth = Math.max(4, 0.9 * g.s);
  return (
    <g>
      <rect x={g.ox} y={g.oy} width={g.w} height={g.h} rx={3} fill="#17221C" />
      {Array.from({ length: 5 }, (_, k) => (
        <rect key={k} x={X(g, (2 * k + 1) * stripe)} y={g.oy} width={stripe * g.s} height={g.h} fill="#E8EDF0" fillOpacity={0.022} />
      ))}
      {bands?.ranges.map(([from, to]) => {
        const edge = bands.axis === "y" ? [Y(g, from), Y(g, to)] : [X(g, from), X(g, to)];
        const inner = edge.filter((v) => Math.abs(v - (bands.axis === "y" ? g.oy : g.ox)) > 1 && Math.abs(v - (bands.axis === "y" ? g.oy + g.h : g.ox + g.w)) > 1);
        return (
          <g key={`${from}-${to}`} className="pop">
            {bands.axis === "y" ? (
              <rect x={g.ox} y={edge[0]} width={g.w} height={edge[1] - edge[0]} fill={LIME} fillOpacity={strong ? 0.075 : 0.05} />
            ) : (
              <rect x={edge[0]} y={g.oy} width={edge[1] - edge[0]} height={g.h} fill={LIME} fillOpacity={strong ? 0.075 : 0.05} />
            )}
            {inner.map((v) =>
              bands.axis === "y" ? (
                <line key={v} x1={g.ox} x2={g.ox + g.w} y1={v} y2={v} stroke={LIME} strokeOpacity={0.55} strokeWidth={1.2} strokeDasharray="5 6" />
              ) : (
                <line key={v} x1={v} x2={v} y1={g.oy} y2={g.oy + g.h} stroke={LIME} strokeOpacity={0.55} strokeWidth={1.2} strokeDasharray="5 6" />
              ),
            )}
          </g>
        );
      })}
      <g fill="none" stroke={CHALK} strokeOpacity={0.26} strokeWidth={1.2}>
        <rect x={g.ox} y={g.oy} width={g.w} height={g.h} rx={3} />
        <line x1={mid} x2={mid} y1={g.oy} y2={g.oy + g.h} />
        <circle cx={mid} cy={Y(g, field.goal_centre_y_m)} r={3 * g.s} />
        <rect x={g.ox - depth} y={goalTop} width={depth} height={goalH} strokeOpacity={0.4} />
        <rect x={g.ox + g.w} y={goalTop} width={depth} height={goalH} strokeOpacity={0.4} />
      </g>
      <circle cx={mid} cy={Y(g, field.goal_centre_y_m)} r={2} fill={CHALK} fillOpacity={0.35} />
    </g>
  );
}

function You({ x, y, delay = 0.2, glow = true }: { x: number; y: number; delay?: number; glow?: boolean }) {
  return (
    <g className="pop" style={{ ["--d" as string]: `${delay}s` }}>
      {glow && <circle cx={x} cy={y} r={30} fill={LIME} opacity={0.07} />}
      {glow && <circle cx={x} cy={y} r={16} fill={LIME} opacity={0.14} />}
      <circle cx={x} cy={y} r={6.5} fill={LIME} stroke={COLORS.dusk} strokeWidth={2} />
    </g>
  );
}

/** Quadratic curves through segment midpoints: a calm line that still passes near every point. */
function curve(points: [number, number][]): string {
  if (points.length < 2) return "";
  let d = `M${points[0][0].toFixed(1)},${points[0][1].toFixed(1)}`;
  for (let i = 1; i < points.length - 1; i++) {
    const [x, y] = points[i];
    const [nx, ny] = points[i + 1];
    d += ` Q${x.toFixed(1)},${y.toFixed(1)} ${((x + nx) / 2).toFixed(1)},${((y + ny) / 2).toFixed(1)}`;
  }
  const last = points[points.length - 1];
  return `${d} L${last[0].toFixed(1)},${last[1].toFixed(1)}`;
}

function mean(xs: Float32Array, ys: Float32Array, from: number, to: number): { x: number; y: number } | null {
  let sx = 0;
  let sy = 0;
  let n = 0;
  for (let i = Math.max(0, from); i < Math.min(xs.length, to); i++) {
    if (!Number.isFinite(xs[i])) continue;
    sx += xs[i];
    sy += ys[i];
    n += 1;
  }
  return n ? { x: sx / n, y: sy / n } : null;
}

// ---------------------------------------------------------------- frames

function OpenDiagram({ data, view }: { data: MatchData; view: PlayerView }) {
  const field = data.bundle.match.field;
  const g = geom(field);
  const firstSeen = view.track.x.findIndex((v) => Number.isFinite(v)) / data.hz;
  const t = positionAt(view.track, data.bundle.claim.t, data.hz) ? data.bundle.claim.t : firstSeen;
  const me = positionAt(view.track, t, data.hz);
  return (
    <>
      <rect x={g.ox} y={g.oy} width={g.w} height={g.h} rx={6} fill="#10171B" />
      {data.tracks.map((tr, i) => {
        if (tr.key === view.report.key || tr.role === "official") return null;
        const p = positionAt(tr, t, data.hz);
        return p ? <circle key={tr.key} className="pop" style={{ ["--d" as string]: `${0.05 * i}s` }} cx={X(g, p[0])} cy={Y(g, p[1])} r={4} fill="#56656D" /> : null;
      })}
      {me && <You x={X(g, me[0])} y={Y(g, me[1])} delay={0.9} />}
    </>
  );
}

function GameDiagram({ data, view, uid }: { data: MatchData; view: PlayerView; uid: string }) {
  const arc = view.context.arc;
  const total = data.bundle.match.duration_s;
  const mine = kitColor(data.bundle.teams[view.report.team].kit);
  const theirs = kitColor(data.bundle.teams[view.report.team === "team_a" ? "team_b" : "team_a"].kit);
  const top = 22;
  const mid = 132;
  const n = arc.share.length;
  const step = Math.max(1, Math.ceil(n / 140));
  const pts: string[] = [];
  for (let i = 0; i < n; i += step) {
    const y = Math.max(top, Math.min(2 * mid - top, mid - (arc.share[i] - 0.5) * 2 * (mid - top)));
    pts.push(`${((i / (n - 1)) * W).toFixed(1)},${y.toFixed(1)}`);
  }
  const area = `M0,${mid} L${pts.join(" L")} L${W},${mid} Z`;
  const turnX = arc.turn !== null ? (arc.turn / total) * W : null;
  return (
    <>
      <defs>
        <clipPath id={`${uid}a`}>
          <rect x={0} y={0} width={W} height={mid} />
        </clipPath>
        <clipPath id={`${uid}b`}>
          <rect x={0} y={mid} width={W} height={H} />
        </clipPath>
      </defs>
      <g className="reveal">
        <path d={area} fill={mine} opacity={0.85} clipPath={`url(#${uid}a)`} />
        <path d={area} fill={theirs} opacity={0.6} clipPath={`url(#${uid}b)`} />
      </g>
      <line x1={0} x2={W} y1={mid} y2={mid} stroke="#56656D" strokeWidth={1} />
      {turnX !== null && (
        <g className="pop" style={{ ["--d" as string]: "1.2s" }}>
          <line x1={turnX} x2={turnX} y1={8} y2={H - 26} stroke={CHALK} strokeOpacity={0.7} strokeWidth={1.6} strokeDasharray="5 5" />
          <text x={turnX + (turnX > W * 0.7 ? -8 : 8)} y={H - 32} textAnchor={turnX > W * 0.7 ? "end" : "start"} className="sd-text sd-text--strong">
            the turn · {formatClock(arc.turn ?? 0)}
          </text>
        </g>
      )}
      <text x={0} y={H - 6} className="sd-text">
        0:00
      </text>
      <text x={W} y={H - 6} textAnchor="end" className="sd-text">
        {formatClock(total)}
      </text>
      <text x={6} y={top - 6} className="sd-text">
        your team's ground
      </text>
    </>
  );
}

function WhereDiagram({ data, view }: { data: MatchData; view: PlayerView }) {
  const field = data.bundle.match.field;
  const g = geom(field);
  const band = (Object.entries(view.analysis.bands) as [Band, number][]).reduce((a, b) => (b[1] > a[1] ? b : a))[0];
  const me = view.analysis.avg;
  const partner = view.context.partner && view.context.partner.share >= 0.4 ? data.byKey.get(view.context.partner.key) : null;
  const pm = partner ? mean(partner.x, partner.y, 0, partner.x.length) : null;
  const kit = kitColor(data.bundle.teams[view.report.team].kit);
  return (
    <>
      <Pitch g={g} field={field} bands={{ axis: "y", ranges: [bandSpan(band, field)] }} strong />
      {me && pm && (
        <line className="pop" style={{ ["--d" as string]: "0.9s" }} x1={X(g, me.x)} y1={Y(g, me.y)} x2={X(g, pm.x)} y2={Y(g, pm.y)} stroke={CHALK} strokeOpacity={0.5} strokeWidth={1.6} strokeDasharray="4 5" />
      )}
      {pm && <circle className="pop" style={{ ["--d" as string]: "0.7s" }} cx={X(g, pm.x)} cy={Y(g, pm.y)} r={6} fill={kit} />}
      {me && <You x={X(g, me.x)} y={Y(g, me.y)} />}
    </>
  );
}

function MomentDiagram({ data, view, frame }: { data: MatchData; view: PlayerView; frame: Frame }) {
  const field = data.bundle.match.field;
  const g = geom(field);
  const drawn = useMemo(() => smoothForDisplay(view.track, 6), [view.track]);
  const span = frame.clips[0];
  const from = Math.floor(span.start * data.hz);
  const to = Math.min(drawn.x.length - 1, Math.ceil(span.end * data.hz));
  const parts: [number, number][][] = [];
  let run: [number, number][] = [];
  for (let i = from; i <= to; i += 2) {
    const x = drawn.x[i];
    if (!Number.isFinite(x)) {
      if (run.length) parts.push(run);
      run = [];
      continue;
    }
    run.push([X(g, x), Y(g, drawn.y[i])]);
  }
  if (run.length) parts.push(run);
  const d = parts.map(curve).join(" ");
  const first = parts[0]?.[0] ?? null;
  const lastPart = parts[parts.length - 1];
  const last = lastPart ? lastPart[lastPart.length - 1] : null;
  return (
    <>
      <Pitch g={g} field={field} />
      {first && <circle className="pop" cx={first[0]} cy={first[1]} r={4} fill="none" stroke={LIME} strokeOpacity={0.6} strokeWidth={1.5} />}
      <path className="draw" pathLength={1} d={d} fill="none" stroke={LIME} strokeWidth={3.2} strokeLinecap="round" strokeLinejoin="round" />
      {last && <You x={last[0]} y={last[1]} delay={1.5} />}
    </>
  );
}

function RhythmDiagram({ data, view }: { data: MatchData; view: PlayerView }) {
  const wave = useMemo(() => speedWave(view.analysis.speed, data.hz), [view.analysis.speed, data.hz]);
  const total = data.bundle.match.duration_s;
  const base = H - 34;
  const px = (t: number) => (t / total) * W;
  const py = (v: number) => base - (Math.min(v, 7) / 7) * (base - 20);
  const segs: string[] = [];
  const areas: string[] = [];
  let cur: [number, number][] = [];
  const flush = () => {
    if (cur.length > 1) {
      const line = curve(cur);
      segs.push(line);
      areas.push(`${line} L${cur[cur.length - 1][0].toFixed(1)},${base} L${cur[0][0].toFixed(1)},${base} Z`);
    }
    cur = [];
  };
  const half = Math.round(1.5 * data.hz);
  for (let i = 0; i < wave.length; i += Math.round(data.hz / 2)) {
    if (!Number.isFinite(wave[i])) {
      flush();
      continue;
    }
    let sum = 0;
    let n = 0;
    for (let k = i - half; k <= i + half; k++) {
      if (Number.isFinite(wave[k])) {
        sum += wave[k];
        n += 1;
      }
    }
    cur.push([px(i / data.hz), py(sum / n)]);
  }
  flush();
  const fastest = view.context.fastest;
  let peakV = Number.NaN;
  if (fastest !== null) {
    const c = Math.round(fastest * data.hz);
    let sum = 0;
    let n = 0;
    for (let k = c - half; k <= c + half; k++) {
      if (Number.isFinite(wave[k])) {
        sum += wave[k];
        n += 1;
      }
    }
    peakV = n ? sum / n : Number.NaN;
  }
  return (
    <>
      {[2, 4, 6].map((v, k) => (
        <g key={v}>
          <line x1={0} x2={W - 40} y1={py(v)} y2={py(v)} stroke="#56656D" strokeOpacity={0.4} strokeDasharray="2 5" />
          <text x={W} y={py(v) + 4} textAnchor="end" className="sd-text">
            {["jog", "run", "sprint"][k]}
          </text>
        </g>
      ))}
      <g className="reveal">
        {areas.map((a, i) => (
          <path key={`a${i}`} d={a} fill={LIME} opacity={0.14} />
        ))}
      </g>
      {segs.map((s, i) => (
        <path key={`s${i}`} className="draw" pathLength={1} d={s} fill="none" stroke={LIME} strokeWidth={2.2} strokeLinejoin="round" />
      ))}
      <line x1={0} x2={W - 40} y1={base + 4} y2={base + 4} stroke="#56656D" strokeOpacity={0.6} />
      {fastest !== null && Number.isFinite(peakV) && (
        <g className="pop" style={{ ["--d" as string]: "1.5s" }}>
          <circle cx={px(fastest)} cy={py(peakV)} r={6} fill={LIME} stroke={COLORS.dusk} strokeWidth={2} />
          <text x={px(fastest) + (px(fastest) > W * 0.6 ? -10 : 10)} y={py(peakV) - 8} textAnchor={px(fastest) > W * 0.6 ? "end" : "start"} className="sd-text sd-text--warm">
            fastest · {formatClock(fastest)}
          </text>
        </g>
      )}
      <text x={0} y={H - 6} className="sd-text">
        0:00
      </text>
      <text x={W - 40} y={H - 6} textAnchor="end" className="sd-text">
        {formatClock(total)}
      </text>
    </>
  );
}

function PatternDiagram({ data, view, frame }: { data: MatchData; view: PlayerView; frame: Frame }) {
  const field = data.bundle.match.field;
  const g = geom(field);
  const spells = frame.clips;
  return (
    <>
      <Pitch g={g} field={field} bands={bandsOf(frame.overlay)} strong />
      {spells.map((spell, i) => {
        const from = Math.floor(spell.start * data.hz);
        const to = Math.ceil(spell.end * data.hz);
        const b = mean(data.ball.x, data.ball.y, from, to);
        const me = mean(view.track.x, view.track.y, from, to);
        if (!b || !me) return null;
        const d = 0.3 + i * 0.45;
        return (
          <g key={spell.start}>
            <line className="pop" style={{ ["--d" as string]: `${d + 0.2}s` }} x1={X(g, me.x)} y1={Y(g, me.y)} x2={X(g, b.x)} y2={Y(g, b.y)} stroke={CHALK} strokeOpacity={0.35} strokeDasharray="3 5" />
            <circle className="pop" style={{ ["--d" as string]: `${d}s` }} cx={X(g, b.x)} cy={Y(g, b.y)} r={5} fill={BALL} />
            <circle className="pop" style={{ ["--d" as string]: `${d + 0.1}s` }} cx={X(g, me.x)} cy={Y(g, me.y)} r={6.5} fill={LIME} stroke={COLORS.dusk} strokeWidth={2} />
            <text className="pop sd-text sd-text--warm" style={{ ["--d" as string]: `${d + 0.1}s` }} x={X(g, me.x) + 10} y={Y(g, me.y) - 8}>
              {i + 1}
            </text>
          </g>
        );
      })}
      <g className="pop" style={{ ["--d" as string]: "1.8s" }}>
        <circle cx={g.ox + 12} cy={H - 4} r={4} fill={BALL} />
        <text x={g.ox + 22} y={H} className="sd-text">
          ball
        </text>
        <circle cx={g.ox + 64} cy={H - 4} r={4.5} fill={LIME} />
        <text x={g.ox + 74} y={H} className="sd-text">
          you, at the same moments
        </text>
      </g>
    </>
  );
}

function EdgeDiagram({ data, view, frame, ghost }: { data: MatchData; view: PlayerView; frame: Frame; ghost: boolean }) {
  const field = data.bundle.match.field;
  const g = geom(field);
  const me = view.analysis.avg;
  const target = me ? arrowTarget(view.edge, field, me) : null;
  if (!me) return <Pitch g={g} field={field} />;
  const fx = X(g, me.x);
  const fy = Y(g, me.y);
  if (!target) {
    return (
      <>
        <Pitch g={g} field={field} bands={bandsOf(frame.overlay)} />
        <circle className={ghost ? "pop" : "draw"} pathLength={ghost ? undefined : 1} cx={fx} cy={fy} r={26} fill="none" stroke={LIME} strokeWidth={2} strokeDasharray={ghost ? "5 6" : undefined} />
        <You x={fx} y={fy} />
      </>
    );
  }
  const tx = X(g, target.x);
  const ty = Y(g, target.y);
  const ang = Math.atan2(ty - fy, tx - fx);
  const head = 12;
  const showBall = view.edge.id === "show-for-ball" && !ghost;
  return (
    <>
      <Pitch g={g} field={field} bands={bandsOf(frame.overlay)} strong />
      {showBall && <circle className="pop" style={{ ["--d" as string]: "0.3s" }} cx={tx + 3 * g.s} cy={ty + 1.5 * g.s} r={5} fill={BALL} fillOpacity={ghost ? 0.5 : 1} />}
      {ghost ? (
        <line className="pop" style={{ ["--d" as string]: "0.6s" }} x1={fx} y1={fy} x2={tx} y2={ty} stroke={LIME} strokeOpacity={0.6} strokeWidth={2.4} strokeDasharray="5 7" strokeLinecap="round" />
      ) : (
        <line className="draw" pathLength={1} x1={fx} y1={fy} x2={tx} y2={ty} stroke={LIME} strokeWidth={3} strokeLinecap="round" />
      )}
      <path
        className="pop"
        style={{ ["--d" as string]: ghost ? "0.9s" : "1.4s" }}
        d={`M${tx - head * Math.cos(ang - 0.45)},${ty - head * Math.sin(ang - 0.45)} L${tx},${ty} L${tx - head * Math.cos(ang + 0.45)},${ty - head * Math.sin(ang + 0.45)}`}
        fill="none"
        stroke={LIME}
        strokeOpacity={ghost ? 0.6 : 1}
        strokeWidth={3}
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      {ghost && (
        <text className="pop sd-q" style={{ ["--d" as string]: "1.2s" }} x={tx + 18} y={ty + 8}>
          ?
        </text>
      )}
      <You x={fx} y={fy} glow={!ghost} />
    </>
  );
}

// ---------------------------------------------------------------- public

export function WeekTiles({ sessions }: { sessions: Session[] }) {
  const day = (offset: number) => {
    const d = new Date();
    d.setDate(d.getDate() + offset);
    return new Intl.DateTimeFormat(undefined, { weekday: "short" }).format(d);
  };
  const training = sessions.filter((s) => s.id !== "primer");
  return (
    <div className="sd-week">
      {training.map((s, i) => (
        <div key={s.id} className="sd-week-day">
          <span>{day(1 + i * 2)}</span>
          <strong>{sessionMinutes(s)}m</strong>
        </div>
      ))}
      <div className="sd-week-day sd-week-day--match">
        <span>Match day</span>
        <strong>Mission</strong>
      </div>
    </div>
  );
}

export function StoryDiagram({ frame, data, view, live, className = "" }: { frame: Frame; data: MatchData; view: PlayerView; live: boolean; className?: string }) {
  const uid = useId().replace(/[^a-zA-Z0-9_-]/g, "");
  let body: ReactNode = null;
  let height = H;
  switch (frame.kind) {
    case "open":
      body = <OpenDiagram data={data} view={view} />;
      break;
    case "game":
      body = <GameDiagram data={data} view={view} uid={uid} />;
      break;
    case "where":
      body = <WhereDiagram data={data} view={view} />;
      break;
    case "moment":
      body = <MomentDiagram data={data} view={view} frame={frame} />;
      break;
    case "rhythm":
      body = <RhythmDiagram data={data} view={view} />;
      break;
    case "pattern":
      body = <PatternDiagram data={data} view={view} frame={frame} />;
      height = H + 12;
      break;
    case "edge":
      body = <EdgeDiagram data={data} view={view} frame={frame} ghost={false} />;
      break;
    case "promise":
      body = <EdgeDiagram data={data} view={view} frame={frame} ghost />;
      break;
    case "week":
      return <WeekTiles sessions={view.edge.sessions} />;
    default:
      return null;
  }
  return (
    <svg className={`sd ${live ? "is-live" : ""} ${className}`} viewBox={`0 0 ${W} ${height}`} role="img" aria-label={`${frame.lead} ${frame.lit}`}>
      {body}
    </svg>
  );
}
