import { useMemo, useState } from "react";
import { Exposure } from "../components/Exposure";
import { LightBadge } from "../components/LightBadge";
import { Reveal } from "../components/Reveal";
import { SeasonChart } from "../components/SeasonChart";
import { MiniPitch } from "../components/game/Moments";
import { ProofLoop } from "../components/journey/ProofLoop";
import { useHistory } from "../data/history";
import { PROFILE_MATCHES, traits } from "../data/journey";
import { useMatch, useMatchData, usePlayer } from "../data/match";
import { keyMoments } from "../data/moments";
import { dayLabel } from "../data/plan";
import { useSavedMoments } from "../data/saved";
import { illustrativeSeason } from "../data/season";
import { replayHref } from "../data/replay";
import { useTraining } from "../data/training";
import { formatClock, movementShown, withheldReason } from "../data/trust";
import { Link } from "../router";
import { spanWords } from "../data/duration";

// Journey answers: am I getting better? With one match the honest answer is "here's how
// we'll know": the proof loop, the first lines of who you're becoming, the moments you
// kept, and the season that's about to fill in.

/** The lines in "Who you're becoming" are read from your main match only, so linking another
 *  match doesn't firm them up. It counts here once traits are read across matches. */
const TRAIT_MATCHES = 1;
const SEASON_SLOTS = 12;

const cap = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);

export function Journey() {
  const data = useMatch();
  const view = usePlayer();
  const match = data.bundle.match;
  const t = useTraining(match.id, view);
  const saved = useSavedMoments(match.id, view?.report.key);
  const moments = useMemo(() => (view ? keyMoments(data, view) : []), [data, view]);
  const profile = useMemo(() => (view ? traits(data, view) : []), [data, view]);
  const [preview, setPreview] = useState(false);
  const [replay, setReplay] = useState(0);
  const history = useHistory();
  const played = Math.max(1, history.count);
  // You vs you: the most recent other match you're in, else one you haven't found yourself in
  const others = history.matches.filter((m) => m.role !== "set");
  const linkedOther = others[others.length - 1] ?? null;
  const other = linkedOther ?? history.unfound[0] ?? null;
  const otherMatch = useMatchData(other?.id ?? null);
  // a match after the one that set your block: the test of your mission
  const answer = history.tests[history.tests.length - 1] ?? null;
  if (!view) return null;

  const { report, analysis } = view;
  const real = report.metrics.work_rate.status !== "withheld" ? (report.metrics.work_rate.value ?? null) : null;
  const season = illustrativeSeason(report.key, real);
  const kept = moments.filter((m) => saved.ids.includes(m.id));
  // The moments behind a trait, so every line about how you play can be checked.
  const showMe = (traitId: string): string[] => {
    if (traitId === "big-moments") return moments.filter((m) => m.kind === "busiest").map((m) => m.id);
    if (traitId === "ball") return moments.filter((m) => m.kind === "ball").map((m) => m.id);
    if (traitId.startsWith("ball-")) {
      const side = traitId.slice(5);
      return moments.filter((m) => m.kind === "ball" && m.side === side).map((m) => m.id);
    }
    return [];
  };

  return (
    <main className="page journey">
      <header className="pillar-head">
        <p className="t-label">Journey</p>
        <h1 className="t-headline">
          Is the work <em>showing up?</em>
        </h1>
        <div className="row jy-chips">
          <span className="chip">
            {played} match{played === 1 ? "" : "es"}
          </span>
          <span className="chip chip--blue">Block 1 in progress</span>
        </div>
      </header>

      <Reveal>
        <ProofLoop data={data} view={view} />
      </Reveal>

      {answer && (
        <Reveal className="jy-ghost jy-answer night night-card">
          <span className="jy-ghost-text">
            <span className="t-label">The answer is in</span>
            <strong>{answer.title}: did your mission show up?</strong>
            <span>We looked for it. Have a look.</span>
          </span>
          <Link to="/proof" className="btn btn-cta btn-sm">
            See what we found
          </Link>
        </Reveal>
      )}

      {other && otherMatch.data && (
        <Reveal className="jy-ghost night night-card">
          <span className="jy-ghost-art" aria-hidden="true">
            <i className="jy-ghost-then" />
            <i className="jy-ghost-now" />
          </span>
          <span className="jy-ghost-text">
            <span className="t-label">You vs you</span>
            <strong>{linkedOther ? `${other.title} and ${match.title}, on one pitch.` : `Your team played ${other.title} too.`}</strong>
            <span>{linkedOther ? "The same questions asked of both games." : "Find yourself in it, then see the two of you together."}</span>
          </span>
          <Link to="/ghost" className="btn btn-cta btn-sm">
            {linkedOther ? "Watch both" : `Find yourself in ${other.title}`}
          </Link>
        </Reveal>
      )}

      <section className="jy-section" aria-labelledby="becoming">
        <div className="sec-head">
          <p id="becoming" className="t-label">
            Who you're becoming
          </p>
          <span className="jy-firm" aria-label={`Read from ${TRAIT_MATCHES} of ${PROFILE_MATCHES} matches`}>
            {Array.from({ length: PROFILE_MATCHES }, (_, i) => (
              <i key={i} className={i < TRAIT_MATCHES ? "on" : ""} />
            ))}
            <span className="t-small">Firms up after {PROFILE_MATCHES} matches</span>
          </span>
        </div>
        <div className="jy-becoming">
          <ul className="jy-traits">
            {profile.map((trait, i) => (
              <Reveal as="li" key={trait.id} delay={(Math.min(3, i) as 0 | 1 | 2 | 3)} className={`jy-trait card ${trait.edge ? "is-edge" : ""}`}>
                <div className="jy-trait-head">
                  <span className="jy-trait-label">{trait.label}</span>
                  {trait.edge ? <span className="jy-trait-tag">Your edge</span> : <LightBadge light={trait.light} />}
                </div>
                <strong className="jy-trait-line">{trait.statement}</strong>
                <span className="jy-trait-evidence">{trait.evidence}</span>
                {showMe(trait.id).length > 0 && (
                  <Link to={replayHref(match.id, { moments: showMe(trait.id) })} className="btn-text jy-trait-show">
                    Show me <span className="arrow">→</span>
                  </Link>
                )}
              </Reveal>
            ))}
            <li className="jy-trait jy-trait--role card">
              <div className="jy-trait-head">
                <span className="jy-trait-label">Possible role</span>
                <LightBadge light="dark" />
              </div>
              <strong className="jy-trait-line">After {PROFILE_MATCHES} matches</strong>
              <span className="jy-trait-evidence">Only if the evidence agrees.</span>
            </li>
          </ul>
          {movementShown(report) ? (
          <div className="jy-print night night-card">
            <Exposure
              track={view.track}
              speed={analysis.speed}
              field={match.field}
              replayKey={replay}
              className="fingerprint-art"
              ariaLabel="Your football fingerprint: every moment we saw you in this match, drawn as one long exposure. Brighter lines mean faster movement."
            />
            <div className="fingerprint-cap">
              <span>
                <strong>Your fingerprint</strong>
                <span>{cap(spanWords(analysis.observedS))} of you. Brighter is faster.</span>
              </span>
              <button type="button" className="btn btn-sm btn-ghost" onClick={() => setReplay((n) => n + 1)}>
                Draw again
              </button>
            </div>
          </div>
          ) : (
            <div className="jy-print-held card card-pad">
              <span className="jy-trait-label">Your fingerprint</span>
              <LightBadge light="dark" />
              <p className="t-small">{withheldReason("movement_heatmap", report, data.bundle)}</p>
            </div>
          )}
        </div>
      </section>

      <section className="jy-section" aria-labelledby="kept">
        <div className="sec-head">
          <p id="kept" className="t-label">
            Moments you kept
          </p>
          <Link to="/game" className="btn-text sec-link">
            All moments <span className="arrow">→</span>
          </Link>
        </div>
        {kept.length > 0 ? (
          <ul className="jy-kept">
            {kept.map((m) => (
              <li key={m.id}>
                <Link to="/game" className="jy-kept-item card">
                  <span className="jy-kept-visual night">
                    {m.photo ? <img src={`${data.base}${m.photo}`} alt="" loading="lazy" /> : <MiniPitch data={data} view={view} moment={m} />}
                  </span>
                  <span className="jy-kept-text">
                    <span className="jy-kept-time">
                      {match.title} · {formatClock(m.at)}
                    </span>
                    <strong>{m.title}</strong>
                  </span>
                </Link>
              </li>
            ))}
          </ul>
        ) : (
          <div className="card card-pad jy-kept-empty">
            <p className="t-small">Save moments in My Game and they collect here, match after match: your own highlight reel, private to you.</p>
            <Link to="/game" className="btn btn-sm btn-quiet">
              Find a moment
            </Link>
          </div>
        )}
      </section>

      <section className="jy-section" aria-labelledby="season">
        <div className="sec-head">
          <p id="season" className="t-label">
            Your season
          </p>
          {preview && (
            <button type="button" className="btn-text sec-link" onClick={() => setPreview(false)}>
              Hide preview
            </button>
          )}
        </div>
        <div className="jy-season-grid">
          <div className="card card-pad jy-season">
            <ol className="jy-slots" aria-label={`${played} of ${SEASON_SLOTS} season slots filled`}>
              {Array.from({ length: SEASON_SLOTS }, (_, i) => {
                const real = history.matches[i];
                const next = i === played;
                return (
                  <li key={i} className={real ? "is-real" : next ? "is-next" : ""}>
                    <i aria-hidden="true" />
                    {real && <span>{real.title}</span>}
                    {next && <span>{t.match ? dayLabel(t.match, t.today) : "Next"}</span>}
                  </li>
                );
              })}
            </ol>
            {preview ? (
              <div className="season-frame">
                <span className="illustrative-tag">Illustrative · not your data</span>
                <SeasonChart points={season} unit="m / min" />
                <p className="t-small">Only the filled point is real. The rest shows the uneven climb a season draws, including the weeks that go backwards.</p>
              </div>
            ) : (
              <div className="jy-season-foot">
                <span className="t-small">Every match you play fills a slot. Nobody improves in a straight line.</span>
                <button type="button" className="btn btn-sm btn-quiet" onClick={() => setPreview(true)}>
                  Preview a season
                </button>
              </div>
            )}
          </div>
          <Link to="/cut" className="cut-row card card-pad">
            <span className="cut-row-text">
              <span className="t-label">The Cut</span>
              <strong>Not open yet</strong>
              <span>
                Opens after {PROFILE_MATCHES} matches. You have {played}.
              </span>
            </span>
            <span className="cut-dots" aria-label={`${played} of ${PROFILE_MATCHES} matches`}>
              {Array.from({ length: PROFILE_MATCHES }, (_, i) => (
                <i key={i} className={i < played ? "on" : ""} />
              ))}
            </span>
          </Link>
        </div>
      </section>
    </main>
  );
}
