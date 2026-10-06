import { bandSpan } from "../../data/analysis";
import { positionAt } from "../../data/load";
import type { PlayerView } from "../../data/match";
import type { KeyMoment, MomentGroup } from "../../data/moments";
import { formatClock, numberWord, timesWord } from "../../data/trust";
import type { MatchData } from "../../data/types";

// The moments worth going back to, as a row of cards: each with a real camera crop of
// you when we have one, or a tiny map of where you and the ball were. A pattern that
// came back several times is one card that plays every time it happened.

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

/** When a card happened: one time, a stretch, or every time the pattern came back. */
function when(group: MomentGroup): string {
  const [first] = group.moments;
  if (group.moments.length > 1) return `${cap(timesWord(group.moments.length))} · ${group.moments.map((m) => formatClock(m.at)).join(", ")}`;
  return first.kind === "busiest" ? `${formatClock(first.start)}–${formatClock(first.end)}` : formatClock(first.at);
}

const cap = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);

export function MomentRow({
  data,
  view,
  groups,
  saved,
  onOpen,
  onSave,
}: {
  data: MatchData;
  view: PlayerView;
  groups: MomentGroup[];
  saved: string[];
  onOpen: (group: MomentGroup) => void;
  onSave: (group: MomentGroup) => void;
}) {
  return (
    <ol className="mg-moments">
      {groups.map((g) => {
        const count = g.moments.length;
        const isSaved = g.moments.every((m) => saved.includes(m.id));
        const photo = g.moments.find((m) => m.photo)?.photo ?? null;
        return (
          <li key={g.id} className={`mg-moment ${g.edge ? "is-edge" : ""} ${count > 1 ? "is-stack" : ""}`}>
            <button type="button" className="mg-moment-main" onClick={() => onOpen(g)} aria-label={`Watch ${g.title}${count > 1 ? `, all ${numberWord(count)}` : ""}, ${when(g)}`}>
              <span className="mg-moment-visual night">
                {photo ? <img src={`${data.base}${photo}`} alt="" loading="lazy" /> : <MiniPitch data={data} view={view} moment={g.moments[0]} />}
                {g.edge && <span className="mg-moment-tag">Your edge</span>}
                {count > 1 && <span className="mg-moment-count">×{count}</span>}
                <span className="mg-moment-play" aria-hidden="true">
                  <span className="play-glyph" />
                </span>
              </span>
              <span className="mg-moment-text">
                <span className="mg-moment-when">{when(g)}</span>
                <strong>{g.title}</strong>
                <span className="mg-moment-detail">{g.detail}</span>
              </span>
            </button>
            <button type="button" className={`mg-moment-save ${isSaved ? "is-on" : ""}`} onClick={() => onSave(g)} aria-pressed={isSaved} aria-label={isSaved ? `Remove ${g.title} from saved` : `Save ${g.title}`}>
              <BookmarkIcon on={isSaved} />
            </button>
          </li>
        );
      })}
    </ol>
  );
}
