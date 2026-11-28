import { LightBadge } from "../components/LightBadge";
import { Reveal } from "../components/Reveal";
import { useMatchState } from "../data/match";
import { Link } from "../router";
import { isWholeMatch, matchNoun, spanWords } from "../data/duration";

// How sure are we: every number carries a light level, full, half or empty.

const LEVELS = [
  { light: "lit", line: "Passed every check. Real precision, fair to compare." },
  { light: "soft", line: "Useful, not exact. Rounded, never ranked, always a pattern to review." },
  { light: "dark", line: "Not good enough yet. No number at all, just the reason." },
] as const;

export function How() {
  const { data } = useMatchState();
  const bundle = data?.bundle;
  const assumption = bundle?.source.preview_assumptions[0];

  return (
    <main className="page how">
      <header className="pillar-head read">
        <p className="t-label">How sure are we?</p>
        <h1 className="t-headline">
          Nothing, rather than <em>a confident-looking guess.</em>
        </h1>
      </header>

      <div className="levels read">
        {LEVELS.map((level, i) => (
          <Reveal key={level.light} delay={(i as 0 | 1 | 2)} className="level card card-pad">
            <span className={`level-swatch level-swatch--${level.light}`} aria-hidden="true" />
            <LightBadge light={level.light} />
            <p className="level-line">{level.line}</p>
          </Reveal>
        ))}
      </div>

      <section className="read how-section">
        <p className="t-label">About this match</p>
        <ul className="facts">
          <li>
            {isWholeMatch(bundle?.match.duration_s ?? 90)
              ? `The whole match, ${spanWords(bundle?.match.duration_s ?? 0)}, from two touchline cameras.`
              : `A ${Math.round(bundle?.match.duration_s ?? 90)}-second sample from two touchline cameras, not a full match.`}
          </li>
          <li>Where neither camera saw you clearly, that moment stays a gap.</li>
          <li>
            Team colours were checked against the kit in the footage.
            {bundle?.trust.players_held_for_review ? " One player's label didn't match their kit, so their report waits for a person to check it." : ""}
          </li>
          <li>The ball was followed for about {Math.round(bundle?.trust.ball_coverage_pct ?? 0)}% of the {matchNoun(bundle?.match.duration_s ?? 90)}: enough for where it was, not for who touched it.</li>
          {bundle?.possession?.call && bundle.possession.status !== "withheld" && (
            <li>Which team had more of the ball is shown from the touches we saw. How much more, and your own touches and passes, wait until they match what people count by hand.</li>
          )}
          {bundle?.team_ball?.touches && bundle.team_ball.touches.status !== "withheld" && (
            <li>Each team's touches are counted from the touches we detected and checked against hand-labelled match minutes, so they show as estimates, rounded.</li>
          )}
        </ul>
      </section>

      {assumption && (
        <section className="read how-section">
          <div className="card card-pad preview-note">
            <p className="t-label">Pilot preview</p>
            <p className="t-small">
              This match's pitch measurements haven't been checked against ground truth yet, which would normally keep distances and speeds empty. They show here as
              estimates because Game 4's camera position has since passed that check. Nothing is shared beyond this preview until the match is re-run on it.
            </p>
          </div>
        </section>
      )}

      <section className="read how-section">
        <p className="t-label">What we'll never do</p>
        <ul className="facts">
          <li>Call you lazy, unfit, tired or injured. Tracking can't know that.</li>
          <li>Turn a half-light number into a ranking, a record or a payout.</li>
          <li>Share anything you haven't chosen to send.</li>
        </ul>
        <Link to="/" className="btn-text">
          Back to today <span className="arrow">→</span>
        </Link>
      </section>
    </main>
  );
}
