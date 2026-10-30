import { bandSpan } from "../../data/analysis";
import { positionAt } from "../../data/load";
import type { PlayerView } from "../../data/match";
import type { KeyMoment } from "../../data/moments";
import { formatClock } from "../../data/trust";
import type { MatchData } from "../../data/types";

// The moments worth going back to, each with a real camera crop of you when we have
// one, or a tiny map of where you and the ball were.

export function MiniPitch({ data, view, moment }: { data: MatchData; view: PlayerView; moment: KeyMoment }) {
  const f = data.bundle.match.field;
  const me = positionAt(view.track, moment.at, data.hz);
  const i = Math.round(moment.at * data.hz);
  const bx = data.ball.x[i];
  const by = data.ball.y[i];
  const band = moment.side ? bandSpan(moment.side, f) : null;
  return (
    <svg className="mm-mini" viewBox={`-1 -1 ${f.length_m + 2} ${f.width_m + 2}`} aria-hidden="true">
      <rect x={0} y={0} width={f.length_m} height={f.width_m} rx={0.8} className="mm-grass" />
      {band && <rect x={0} y={band[0]} width={f.length_m} height={band[1] - band[0]} className="mm-band" />}
      <line x1={f.halfway_x_m} x2={f.halfway_x_m} y1={0} y2={f.width_m} className="mm-line" />
      {Number.isFinite(bx) && <circle cx={bx} cy={by} r={0.9} className="mm-ball" />}
      {me && <circle cx={me[0]} cy={me[1]} r={1.5} className="mm-you" />}
    </svg>
  );
}

function BookmarkIcon({ on }: { on: boolean }) {
  return (
    <svg viewBox="0 0 16 16" fill={on ? "currentColor" : "none"} stroke="currentColor" strokeWidth="1.7" strokeLinejoin="round" aria-hidden="true">
      <path d="M4 2.5h8v11l-4-2.8-4 2.8z" />
    </svg>
  );
}

export function MomentList({
  data,
  view,
  moments,
  activeId,
  saved,
  onPlay,
  onSave,
}: {
  data: MatchData;
  view: PlayerView;
  moments: KeyMoment[];
  activeId: string | null;
  saved: string[];
  onPlay: (m: KeyMoment) => void;
  onSave: (id: string) => void;
}) {
  return (
    <ol className="gm-moments">
      {moments.map((m) => {
        const isSaved = saved.includes(m.id);
        return (
          <li key={m.id} className={`gm-moment ${m.id === activeId ? "is-active" : ""} ${m.edge ? "is-edge" : ""}`}>
            <button type="button" className="gm-moment-main" onClick={() => onPlay(m)} aria-label={`Play ${m.title} at ${formatClock(m.at)}`}>
              <span className="gm-moment-visual night">
                {m.photo ? <img src={`${data.base}${m.photo}`} alt="" loading="lazy" /> : <MiniPitch data={data} view={view} moment={m} />}
                <span className="gm-moment-play" aria-hidden="true">
                  <span className="play-glyph" />
                </span>
              </span>
              <span className="gm-moment-text">
                <span className="gm-moment-time">
                  {m.kind === "busiest" ? `${formatClock(m.start)}–${formatClock(m.end)}` : formatClock(m.at)}
                  {m.edge && <span className="gm-moment-tag">Your edge</span>}
                </span>
                <strong>{m.title}</strong>
                <span className="gm-moment-detail">{m.detail}</span>
              </span>
            </button>
            <button type="button" className={`gm-moment-save ${isSaved ? "is-on" : ""}`} onClick={() => onSave(m.id)} aria-pressed={isSaved} aria-label={isSaved ? `Remove ${m.title} from saved` : `Save ${m.title}`}>
              <BookmarkIcon on={isSaved} />
            </button>
          </li>
        );
      })}
    </ol>
  );
}
