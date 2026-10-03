import { useMemo } from "react";
import { GhostPitch } from "../components/GhostPitch";
import { LightBadge } from "../components/LightBadge";
import { useIdentity } from "../data/identity";
import { OTHER_MATCHES, useLinks } from "../data/links";
import { playerView, useMatch, useMatchData, usePlayer } from "../data/match";
import { replayHref } from "../data/replay";
import { ghostRows } from "../lib/ghost";
import { Link, useRouter } from "../router";

// You vs you. Two of your games on one pitch, and the same questions asked of both. The
// other match comes from the same day, so there's no training between them: this is how
// the same player played two different games, never a before-and-after.

export function Ghost() {
  const data = useMatch();
  const view = usePlayer();
  const { claim } = useIdentity();
  const { navigate } = useRouter();
  const other = OTHER_MATCHES[0];
  const { links, unlink } = useLinks(claim ? `${claim.matchId}:${claim.playerKey}` : null);
  const linked = links[other.id];
  const { data: otherData, error } = useMatchData(other.id);
  const thenView = useMemo(() => (otherData && linked ? playerView(otherData, linked.playerKey) : null), [otherData, linked]);
  const match = data.bundle.match;
  const rows = useMemo(
    () => (view && thenView && otherData ? ghostRows({ view: thenView, title: other.title, duration: otherData.bundle.match.duration_s }, { view, title: match.title, duration: match.duration_s }) : []),
    [view, thenView, otherData, other.title, match],
  );
  const back = () => (window.history.length > 1 ? window.history.back() : navigate("/journey"));

  if (!view) return null;

  return (
    <main className="ghost">
      <header className="lr-top">
        <button type="button" className="lr-back" onClick={back} aria-label="Back">
          ←
        </button>
        <span className="lr-title">
          <strong>You vs you</strong>
          <span>
            {other.title} · {match.title}
          </span>
        </span>
      </header>

      {error ? (
        <p className="t-small">{other.title} isn't on this device yet.</p>
      ) : !linked ? (
        <section className="gh-intro">
          {otherData && <img className="gh-intro-frame" src={`${otherData.base}${otherData.bundle.claim.image}`} alt="" />}
          <div className="gh-intro-copy">
            <p className="t-label">{other.when}</p>
            <h1 className="gh-title">
              Your team played {other.title} too. <em>Find yourself in it.</em>
            </h1>
            <p className="gh-note">Then we'll put the two of you on one pitch. Telling players apart across two games is the hard part, so we ask you rather than guess.</p>
            <Link to={`/ghost/find/${other.id}`} className="btn btn-cta">
              Find yourself in {other.title}
            </Link>
          </div>
        </section>
      ) : !otherData || !thenView ? (
        <p className="t-small">{otherData ? `We couldn't find that player in ${other.title}.` : "Loading…"}</p>
      ) : (
        <>
          <section className="gh-hero">
            <p className="t-label">You, twice</p>
            <h1 className="gh-title">
              Two games, one pitch. <em>The faint one is you, earlier.</em>
            </h1>
            <p className="gh-note">
              {other.when}: same pitch, same cameras, different opponents. There was no training in between, so this isn't progress. It's how you played two different games.
            </p>
          </section>

          <GhostPitch
            field={match.field}
            now={{ track: view.track, hz: data.hz, duration: match.duration_s, label: `You in ${match.title}` }}
            then={{ track: thenView.track, hz: otherData.hz, duration: otherData.bundle.match.duration_s, label: `You in ${other.title}` }}
          />
          <p className="gh-caption t-small">The same clock for both, not the same moments. Teams can switch ends between games.</p>

          <section className="gh-rows" aria-label="The same questions, both games">
            {rows.map((row) => (
              <article key={row.id} className="gh-row card night-card">
                <div className="gh-row-head">
                  <h2>{row.title}</h2>
                  <LightBadge light={row.light} />
                </div>
                <div className="gh-pair">
                  <div className="gh-then">
                    <span>{other.title}</span>
                    <strong>{row.then}</strong>
                  </div>
                  <div className="gh-now">
                    <span>{match.title}</span>
                    <strong>{row.now}</strong>
                  </div>
                </div>
                <p className="gh-verdict">{row.verdict}</p>
                {row.clips && (row.clips.then.length > 0 || row.clips.now.length > 0) && (
                  <span className="gh-watch">
                    {row.clips.then.length > 0 && (
                      <Link to={replayHref(other.id, { windows: row.clips.then, label: `${other.title}: ${row.title.toLowerCase()}` })} className="btn btn-ghost btn-sm">
                        <span className="play-glyph" aria-hidden="true" />
                        {other.title}
                      </Link>
                    )}
                    {row.clips.now.length > 0 && (
                      <Link to={replayHref(match.id, { windows: row.clips.now, label: `${match.title}: ${row.title.toLowerCase()}` })} className="btn btn-cta btn-sm">
                        <span className="play-glyph" aria-hidden="true" />
                        {match.title}
                      </Link>
                    )}
                  </span>
                )}
              </article>
            ))}
          </section>

          <p className="gh-relink t-small">
            Not you in {other.title}?{" "}
            <button
              type="button"
              className="btn-text"
              onClick={() => {
                unlink(other.id);
                navigate(`/ghost/find/${other.id}`);
              }}
            >
              Find yourself again
            </button>
          </p>
        </>
      )}
    </main>
  );
}
