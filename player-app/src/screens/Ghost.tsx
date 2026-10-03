import { useMemo } from "react";
import { GhostPitch } from "../components/GhostPitch";
import { LightBadge } from "../components/LightBadge";
import { useHistory } from "../data/history";
import { playerView, useMatch, useMatchData, usePlayer } from "../data/match";
import { replayHref } from "../data/replay";
import { ghostRows } from "../lib/ghost";
import { Link, useRouter } from "../router";

// You vs you. Two of your games on one pitch, and the same questions asked of both. When
// the other match came before your block began there was no training between them, and the
// screen says so: this is how the same player played two different games, never a
// before-and-after. (Whether your mission showed up is Proof's question, not this one.)

export function Ghost() {
  const data = useMatch();
  const view = usePlayer();
  const { navigate } = useRouter();
  const history = useHistory();
  // the most recent other match you've found yourself in, else one you haven't yet
  const others = history.matches.filter((m) => m.role !== "set");
  const linked = others[others.length - 1] ?? null;
  const other = linked ?? history.unfound[0] ?? null;
  const { data: otherData, error } = useMatchData(other?.id ?? null);
  const otherView = useMemo(() => (otherData && linked ? playerView(otherData, linked.playerKey) : null), [otherData, linked]);
  const match = data.bundle.match;
  // the earlier game is the ghost
  const otherFirst = !!other && !!history.set && other.order < history.set.order;
  const rows = useMemo(() => {
    if (!view || !otherView || !otherData || !other) return [];
    const mine = { view, title: match.title, duration: match.duration_s };
    const theirs = { view: otherView, title: other.title, duration: otherData.bundle.match.duration_s };
    return otherFirst ? ghostRows(theirs, mine) : ghostRows(mine, theirs);
  }, [view, otherView, otherData, other, match, otherFirst]);
  const back = () => (window.history.length > 1 ? window.history.back() : navigate("/journey"));

  if (!view) return null;
  if (!other) {
    return (
      <main className="ghost">
        <p className="t-small">There's no other match of yours here yet.</p>
      </main>
    );
  }
  const earlier = otherFirst ? other.title : match.title;
  const later = otherFirst ? match.title : other.title;

  return (
    <main className="ghost">
      <header className="lr-top">
        <button type="button" className="lr-back" onClick={back} aria-label="Back">
          ←
        </button>
        <span className="lr-title">
          <strong>You vs you</strong>
          <span>
            {earlier} · {later}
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
      ) : !otherData || !otherView ? (
        <p className="t-small">{otherData ? `We couldn't find that player in ${other.title}.` : "Loading…"}</p>
      ) : (
        <>
          <section className="gh-hero">
            <p className="t-label">You, twice</p>
            <h1 className="gh-title">
              Two games, one pitch. <em>The faint one is you, earlier.</em>
            </h1>
            <p className="gh-note">
              {linked?.role === "before"
                ? `${other.when}: same pitch, same cameras, different opponents. There was no training in between, so this isn't progress. It's how you played two different games.`
                : "Your block of work came between these games. Whether your mission showed up is in The answer; this is the bigger picture of how you played."}
            </p>
          </section>

          <GhostPitch
            field={match.field}
            now={otherFirst ? { track: view.track, hz: data.hz, duration: match.duration_s, label: `You in ${match.title}` } : { track: otherView.track, hz: otherData.hz, duration: otherData.bundle.match.duration_s, label: `You in ${other.title}` }}
            then={otherFirst ? { track: otherView.track, hz: otherData.hz, duration: otherData.bundle.match.duration_s, label: `You in ${other.title}` } : { track: view.track, hz: data.hz, duration: match.duration_s, label: `You in ${match.title}` }}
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
                    <span>{earlier}</span>
                    <strong>{row.then}</strong>
                  </div>
                  <div className="gh-now">
                    <span>{later}</span>
                    <strong>{row.now}</strong>
                  </div>
                </div>
                <p className="gh-verdict">{row.verdict}</p>
                {row.clips && (row.clips.then.length > 0 || row.clips.now.length > 0) && (
                  <span className="gh-watch">
                    {row.clips.then.length > 0 && (
                      <Link to={replayHref(otherFirst ? other.id : match.id, { windows: row.clips.then, label: `${earlier}: ${row.title.toLowerCase()}` })} className="btn btn-ghost btn-sm">
                        <span className="play-glyph" aria-hidden="true" />
                        {earlier}
                      </Link>
                    )}
                    {row.clips.now.length > 0 && (
                      <Link to={replayHref(otherFirst ? match.id : other.id, { windows: row.clips.now, label: `${later}: ${row.title.toLowerCase()}` })} className="btn btn-cta btn-sm">
                        <span className="play-glyph" aria-hidden="true" />
                        {later}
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
                history.unlink(other.id);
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
