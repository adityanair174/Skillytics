import type { StripSegment } from "../data/trust";
import type { TeamInfo } from "../data/types";

// Who had more of the ball, 5 minutes at a time: one block per stretch, in the colour of the team that had more,
// grey when it was even, open where the ball was barely in play (a break). Never by how much.

const minute = (s: number) => `${Math.round(s / 60)}'`;

export function BallStrip({ segments, mine, theirs }: { segments: StripSegment[]; mine: TeamInfo; theirs: TeamInfo }) {
  const said = (seg: StripSegment) =>
    seg.kind === "yours" ? `${mine.name} had more` : seg.kind === "theirs" ? `${theirs.name} had more` : seg.kind === "even" ? "even" : "barely in play";
  const label = segments.map((seg) => `${minute(seg.start_s)} to ${minute(seg.end_s)}: ${said(seg)}`).join("; ");
  const kinds = new Set(segments.map((seg) => seg.kind));
  return (
    <figure className="ball-strip">
      <div className="ball-strip-bar" role="img" aria-label={`Who had more of the ball. ${label}.`}>
        {segments.map((seg) => (
          <span
            key={seg.start_s}
            className={`ball-seg ball-seg--${seg.kind}${seg.kit ? ` ball-seg--${seg.kit}` : ""}`}
            style={{ flexGrow: seg.end_s - seg.start_s }}
            title={`${minute(seg.start_s)}–${minute(seg.end_s)}: ${said(seg)}`}
          />
        ))}
      </div>
      <div className="ball-strip-axis" aria-hidden="true">
        {segments.map((seg) => (
          <span key={seg.start_s} style={{ flexGrow: seg.end_s - seg.start_s }}>
            {minute(seg.start_s)}
          </span>
        ))}
        <span className="ball-strip-end">{minute(segments[segments.length - 1].end_s)}</span>
      </div>
      <figcaption className="ball-strip-key">
        <span>
          <i className={`ball-key ball-seg--yours${mine.kit ? ` ball-seg--${mine.kit}` : ""}`} /> {mine.name} (yours)
        </span>
        <span>
          <i className={`ball-key ball-seg--theirs${theirs.kit ? ` ball-seg--${theirs.kit}` : ""}`} /> {theirs.name}
        </span>
        <span>
          <i className="ball-key ball-seg--even" /> Even
        </span>
        {kinds.has("none") && (
          <span>
            <i className="ball-key ball-seg--none" /> Barely in play
          </span>
        )}
      </figcaption>
    </figure>
  );
}
