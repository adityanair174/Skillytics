import { useMemo } from "react";
import { paceBinS } from "../../data/duration";
import { engineFigures, engineRead } from "../../data/engine";
import type { PlayerView } from "../../data/match";
import { paceBars } from "../../data/numbers";
import type { Frame } from "../../data/story";
import { formatClock, movementShown } from "../../data/trust";
import type { MatchData } from "../../data/types";
import { Link } from "../../router";
import { LightBadge } from "../LightBadge";

// Your engine, on the match page: one line about how you ran, your pace across the match (with
// your first- and second-half levels when they differ, or your busiest spell marked), and three
// numbers. Everything else about your running folds away under it.

const W = 300;
const H = 64;

export function EngineCard({ data, view, frames }: { data: MatchData; view: PlayerView; frames: Frame[] }) {
  const duration = data.bundle.match.duration_s;
  const read = useMemo(() => engineRead(view, duration, frames), [view, duration, frames]);
  const figures = useMemo(() => engineFigures(view), [view]);
  const bars = useMemo(
    () => (movementShown(view.report) ? paceBars(view.analysis.speed, data.hz, duration, paceBinS(duration)) : []),
    [view, data.hz, duration],
  );
  const peak = Math.max(0.5, ...bars.map((b) => b.speed ?? 0), read.levels ? Math.max(read.levels.first, read.levels.last) : 0);
  const bw = bars.length ? W / bars.length : 0;
  const y = (mps: number) => H - Math.min(1, mps / peak) * (H - 2);
  const yourFocus = read.focus && read.focus === view.edge.id;

  return (
    <div className="engine night night-card">
      <div className="engine-head">
        <LightBadge light={read.light} />
      </div>
      <p className="engine-line">
        {read.lead} <em>{read.lit}</em>
      </p>
      <p className="engine-sub">{read.sub}</p>

      {bars.length > 0 && (
        <>
          <svg
            className="engine-strip"
            viewBox={`0 0 ${W} ${H}`}
            preserveAspectRatio="none"
            role="img"
            aria-label={
              read.levels
                ? `Your pace across the match: about ${Math.round((100 * read.levels.last) / read.levels.first)}% as quick in the second half as in the first.`
                : "Your pace across the match, bar by bar."
            }
          >
            {read.busiest && (
              <rect className="engine-busy" x={(read.busiest.start / duration) * W} y={0} width={Math.max(2, ((read.busiest.end - read.busiest.start) / duration) * W)} height={H} />
            )}
            {bars.map((b, i) => {
              const h = b.speed === null ? 2 : Math.max(2, H - y(b.speed));
              return <rect key={b.t} className={b.speed === null ? "engine-bar is-gap" : "engine-bar"} x={i * bw + bw * 0.1} width={Math.max(0.6, bw * 0.8)} y={H - h} height={h} />;
            })}
            {read.levels && (
              <>
                <line className="engine-level" x1={0} x2={W / 2} y1={y(read.levels.first)} y2={y(read.levels.first)} vectorEffect="non-scaling-stroke" />
                <line className="engine-level engine-level--late" x1={W / 2} x2={W} y1={y(read.levels.last)} y2={y(read.levels.last)} vectorEffect="non-scaling-stroke" />
              </>
            )}
          </svg>
          <div className="engine-axis" aria-hidden="true">
            <span>0:00</span>
            <span>{read.levels ? "First half · Second half" : read.busiest ? `Busiest ${formatClock(read.busiest.start)}` : ""}</span>
            <span>{formatClock(duration)}</span>
          </div>
        </>
      )}

      <dl className="engine-figures">
        {figures.map((f) => (
          <div key={f.label}>
            <dt>{f.label}</dt>
            <dd>
              {f.value ? (
                <>
                  {f.value}
                  <small> {f.unit}</small>
                </>
              ) : (
                <span className="engine-held">Held back</span>
              )}
            </dd>
          </div>
        ))}
      </dl>

      {read.kind === "held" ? (
        <Link to="/follow" className="btn btn-cta btn-sm engine-cta">
          A few quick taps
        </Link>
      ) : (
        yourFocus && (
          <Link to="/train" className="btn-text engine-focus">
            That's your focus: {view.edge.short} <span className="arrow">→</span>
          </Link>
        )
      )}
    </div>
  );
}
