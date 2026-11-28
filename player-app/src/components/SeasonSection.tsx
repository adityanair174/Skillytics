import { useMemo, useState } from "react";
import { useHistory } from "../data/history";
import { PROFILE_MATCHES } from "../data/journey";
import { readDaysFor } from "../data/read";
import { SEASON_METRICS, type SeasonMetric, personalBests, seasonLine, seasonTotals, specOf } from "../data/season";
import { useSeasonMatches } from "../data/useSeason";
import { Link } from "../router";
import { SeasonChart } from "./SeasonChart";

// Your season, on You: what your matches add up to (how many, minutes on camera, ground, days you
// read the game), one number across them as a line, and your personal bests. Real matches only;
// a first match sets first marks, and a best only moves when a later match beats it.

export function SeasonSection() {
  const history = useHistory();
  const matches = useSeasonMatches();
  const [metric, setMetric] = useState<SeasonMetric>("work_rate");
  const spec = specOf(metric);
  const points = useMemo(() => seasonLine(matches, metric), [matches, metric]);
  const bests = useMemo(() => personalBests(matches), [matches]);
  const totals = useMemo(() => seasonTotals(matches), [matches]);
  const readDays = history.matches.reduce((n, m) => n + readDaysFor(m.id, m.playerKey), 0);
  const played = Math.max(1, matches.length);

  return (
    <section className="jy-section season" aria-labelledby="season">
      <div className="sec-head">
        <p id="season" className="t-label">
          Your season
        </p>
        <span className="t-small">
          {played} match{played === 1 ? "" : "es"} on camera
        </span>
      </div>

      <div className="card card-pad season-card">
        <dl className="season-totals">
          <div>
            <dt>Matches</dt>
            <dd>{totals.matches}</dd>
          </div>
          <div>
            <dt>On camera</dt>
            <dd>
              {totals.minutes}
              <small> min</small>
            </dd>
          </div>
          <div>
            <dt>Ground</dt>
            <dd>
              {totals.ground ? `~${(Math.round(totals.ground.metres / 100) / 10).toFixed(1)}` : "–"}
              <small> km</small>
            </dd>
          </div>
          <div>
            <dt>Read the game</dt>
            <dd>
              {readDays}
              <small> {readDays === 1 ? "day" : "days"}</small>
            </dd>
          </div>
        </dl>

        <div className="season-metrics" role="radiogroup" aria-label="Show across your season">
          {SEASON_METRICS.map((s) => (
            <button key={s.key} type="button" role="radio" aria-checked={s.key === metric} className={`season-metric${s.key === metric ? " is-on" : ""}`} onClick={() => setMetric(s.key)}>
              {s.label}
            </button>
          ))}
        </div>
        <SeasonChart points={points} spec={spec} />
        <p className="t-small season-note">
          {points.length < 2
            ? "Your line starts with your next match, the dashed slot."
            : "The dashed slot is your next match. Nobody improves in a straight line, and two games aren't a before and after."}
        </p>
      </div>

      {bests.length > 0 && (
        <>
          <div className="sec-head season-bests-head">
            <p className="t-label">Personal bests</p>
            <span className="t-small">{played < 2 ? "Your first marks" : "Yours, nobody else's"}</span>
          </div>
          <ul className="season-bests">
            {bests.map((b) => (
              <li key={b.key} className={`season-best card is-${b.status}`}>
                <span className="season-best-label">{b.label}</span>
                <strong>
                  {b.value}
                  <small> {b.unit}</small>
                </strong>
                <span className="season-best-when">
                  {b.status === "new" ? (
                    <>
                      <i className="season-new">New</i> {b.matchTitle}
                    </>
                  ) : b.status === "first" ? (
                    `First mark · ${b.matchTitle}`
                  ) : (
                    `Set in ${b.matchTitle}`
                  )}
                </span>
              </li>
            ))}
          </ul>
          <p className="t-small season-note">{played < 2 ? "Your next match is the first chance to beat them." : "Estimates, rounded: a best only moves when it reads higher."}</p>
        </>
      )}

      {played >= PROFILE_MATCHES && (
        <Link to="/cut" className="cut-row card card-pad">
          <span className="cut-row-text">
            <span className="t-label">The Cut</span>
            <strong>See where you stand</strong>
            <span>{played} matches on camera.</span>
          </span>
        </Link>
      )}
    </section>
  );
}
