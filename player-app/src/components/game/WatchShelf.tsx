import type { PlayerView } from "../../data/match";
import type { Frame } from "../../data/story";
import { movementShown } from "../../data/trust";
import type { MatchData } from "../../data/types";
import { Link } from "../../router";
import { isWholeMatch } from "../../data/duration";

// Watch: the three ways to see your game, side by side. The story is the big one (new
// until you've watched it), the film is the one you send, and the full match story is
// the one you read. Each tile shows what it is before you open it: the story its
// chapters, the film your real path drawing itself across the pitch.

/** Your path, broken where the cameras lost you: two points a second for a sample, one every two seconds for a whole match. */
function trailPath(view: PlayerView, hz: number, whole: boolean): string {
  const { x, y } = view.track;
  const step = Math.max(1, Math.round(whole ? hz * 2 : hz / 2));
  let d = "";
  let pen = false;
  for (let i = 0; i < x.length; i += step) {
    if (!Number.isFinite(x[i]) || !Number.isFinite(y[i])) {
      pen = false;
      continue;
    }
    d += `${pen ? "L" : "M"}${x[i].toFixed(1)} ${y[i].toFixed(1)}`;
    pen = true;
  }
  return d;
}

function FilmArt({ data, view }: { data: MatchData; view: PlayerView }) {
  const f = data.bundle.match.field;
  // the trail is a movement picture, so it stands or falls with the movement map's gate
  const whole = isWholeMatch(data.bundle.match.duration_s);
  const trail = movementShown(view.report) ? trailPath(view, data.hz, whole) : "";
  return (
    // a whole match is a long exposure: a finer, fainter line, so it reads as texture rather than a blot
    <svg className={`mg-film-art${whole ? " is-long" : ""}`} viewBox={`-1.5 -1.5 ${f.length_m + 3} ${f.width_m + 3}`} aria-hidden="true">
      <rect x={0} y={0} width={f.length_m} height={f.width_m} rx={1.2} className="mg-film-grass" />
      <line x1={f.halfway_x_m} x2={f.halfway_x_m} y1={0} y2={f.width_m} className="mg-film-line" />
      <circle cx={f.halfway_x_m} cy={f.width_m / 2} r={3.2} className="mg-film-line" />
      {trail && <path d={trail} pathLength={1} className="mg-film-trail" />}
    </svg>
  );
}

export function WatchShelf({ data, view, frames, watched, length }: { data: MatchData; view: PlayerView; frames: Frame[]; watched: boolean; length: string }) {
  const match = data.bundle.match;
  const chapters = frames.filter((f) => f.kind !== "end");
  const game = frames.find((f) => f.kind === "game");
  const storyChapters = view.findings.length + 3;

  return (
    <div className="mg-watch">
      <Link to={`/story/${match.id}`} className={`mg-story night ${watched ? "is-watched" : ""}`} style={{ viewTransitionName: "story-cover" }} aria-label={`${watched ? "Watch again" : "Watch"}: your ${match.title} story, ${length}`}>
        <img className="mg-story-art" src={`${data.base}${data.bundle.claim.image}`} alt="" />
        <span className="mg-story-bars" aria-hidden="true">
          {chapters.map((f, i) => (
            <i key={`${f.kind}-${i}`} />
          ))}
        </span>
        <span className="mg-story-body">
          <span className="mg-story-tag">{watched ? "Your story" : "New · your story"}</span>
          {game && (
            <span className="mg-story-line">
              <span className="mg-story-long">
                {game.lead} <em>{game.lit}</em>
              </span>
              <em className="mg-story-short">{game.short}.</em>
            </span>
          )}
          <span className="mg-story-cta">
            <span className="mg-play" aria-hidden="true">
              <span className="play-glyph" />
            </span>
            {watched ? "Watch again" : "Watch"} · {length}
          </span>
        </span>
      </Link>

      <Link to={`/film/${match.id}`} className="mg-tile night">
        <FilmArt data={data} view={view} />
        <span className="mg-tile-text">
          <strong>Your match film</strong>
          <span>A short video to send</span>
        </span>
      </Link>

      <Link to={`/game/${match.id}`} className="mg-tile night">
        <span className="mg-toc" aria-hidden="true">
          {Array.from({ length: Math.min(4, storyChapters) }, (_, i) => (
            <span key={i}>
              <b>0{i + 1}</b>
              <i style={{ width: `${[78, 54, 66, 42][i]}%` }} />
            </span>
          ))}
        </span>
        <span className="mg-tile-text">
          <strong>The full match story</strong>
          <span>{storyChapters} chapters, and the game around you</span>
        </span>
      </Link>
    </div>
  );
}
