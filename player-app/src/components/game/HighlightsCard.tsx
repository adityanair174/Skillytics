import { useMemo } from "react";
import type { PlayerView } from "../../data/match";
import { allMoments } from "../../data/moments";
import { reelItems } from "../../data/reel";
import type { MatchData } from "../../data/types";
import { Link } from "../../router";

// Your highlights, on the match page: the frame you found yourself in, zoomed onto you, and
// the way into your moments in the real footage. It shows only when there are moments to play.

export function HighlightsCard({ data, view, watched }: { data: MatchData; view: PlayerView; watched: boolean }) {
  const any = useMemo(() => reelItems(allMoments(data, view), null, data.bundle.match.duration_s).length > 0, [data, view]);
  if (!any) return null;
  const claim = data.bundle.claim;
  const me = claim.people.find((p) => p.key === view.report.key);
  // you, in the middle of the still: where your box sits in the claim frame
  const focus = me ? { x: ((me.box[0] + me.box[2]) / 2 / claim.width) * 100, y: ((me.box[1] + me.box[3]) / 2 / claim.height) * 100 } : null;
  const at = focus ? `${focus.x.toFixed(1)}% ${focus.y.toFixed(1)}%` : undefined;

  return (
    <Link
      to={`/reel/${data.bundle.match.id}`}
      className={`mg-reel night ${watched ? "is-watched" : ""}`}
      aria-label={`${watched ? "Watch again" : "Watch"}: your highlights, in the real footage with the camera on you`}
    >
      <img className="mg-reel-art" src={`${data.base}${claim.image}`} alt="" data-zoom={focus ? "" : undefined} style={at ? { objectPosition: at, transformOrigin: at } : undefined} />
      <span className="mg-reel-body">
        <span className="mg-story-tag">{watched ? "Your highlights" : "New · your highlights"}</span>
        <span className="mg-reel-title">
          You, in the real footage. <em>The camera follows you.</em>
        </span>
        <span className="mg-story-cta">
          <span className="mg-play" aria-hidden="true">
            <span className="play-glyph" />
          </span>
          {watched ? "Watch again" : "Watch"} · your moments
        </span>
      </span>
    </Link>
  );
}
