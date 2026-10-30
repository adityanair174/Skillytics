import { useState } from "react";
import { LightBadge } from "../components/LightBadge";
import { Reveal } from "../components/Reveal";
import { useHistory } from "../data/history";
import { numberWord } from "../data/trust";
import { Link } from "../router";

// The Cut: the line into competition. Not open until it can be fair to you.

const RULES = [
  { title: "You're not a leaderboard.", note: "Private, and compared only with players in a similar role." },
  { title: "A range, not a fake decimal.", note: "“Top 8–24%, provisional” early on. It narrows as matches add up." },
  { title: "Consistency qualifies. One game doesn't.", note: "Old matches fade, outliers don't dominate." },
  { title: "To game it, get better.", note: "No single number gets you in." },
];

const PILLARS = [
  { name: "Repeat intensity", note: "Your best efforts, more than once" },
  { name: "Availability", note: "Somewhere useful to your team" },
  { name: "Ball progression", note: "Opens when ball evidence is verified" },
  { name: "Consistency", note: "Across matches, not one good day" },
];

export function Cut() {
  const [preview, setPreview] = useState(false);
  const played = Math.max(1, useHistory().count);
  const word = numberWord(played);
  return (
    <main className="page cut">
      <header className="pillar-head read">
        <p className="t-label">The Cut</p>
        <h1 className="t-headline">
          Not yet. <em>And that's the point.</em>
        </h1>
      </header>

      <Reveal className="read cut-status card card-pad">
        <div className="cut-dots cut-dots--big" aria-label={`${word.charAt(0).toUpperCase() + word.slice(1)} of three matches`}>
          {[0, 1, 2].map((i) => (
            <i key={i} className={i < played ? "on" : ""} />
          ))}
        </div>
        <div>
          <strong>Opens after 3 trusted matches</strong>
          <span className="t-small">You have {played}. Then there's enough evidence to be fair to you.</span>
        </div>
      </Reveal>

      <div className="read cut-rules">
        {RULES.map((rule, i) => (
          <Reveal key={rule.title} delay={(Math.min(3, i) as 0 | 1 | 2 | 3)} className="cut-rule card card-pad">
            <strong>{rule.title}</strong>
            <span className="t-small">{rule.note}</span>
          </Reveal>
        ))}
      </div>

      <section className="read how-section">
        {preview ? (
          <div className="card card-pad cut-preview">
            <div className="spread">
              <span className="illustrative-tag">Illustrative · what you'll see later</span>
              <button type="button" className="btn-text" onClick={() => setPreview(false)}>
                Hide
              </button>
            </div>
            <p className="cut-range">
              Top 8–24%<span className="t-small"> · provisional</span>
            </p>
            <div className="cut-track" role="img" aria-label="Illustration: an estimated range from top 8% to top 24%, with the qualification line at top 10%.">
              <span className="cut-band" style={{ left: "8%", width: "16%" }} />
              <span className="cut-line" style={{ left: "10%" }}>
                <span>Qualification · top 10%</span>
              </span>
            </div>
            <ul className="pillars">
              {PILLARS.map((p) => (
                <li key={p.name}>
                  <span>
                    <strong>{p.name}</strong>
                    <span className="t-small">{p.note}</span>
                  </span>
                  <LightBadge light="dark" label="Needs evidence" />
                </li>
              ))}
            </ul>
            <p className="t-small">Pillars and thresholds are still being designed. Nothing here ranks you today.</p>
          </div>
        ) : (
          <button type="button" className="btn btn-quiet" onClick={() => setPreview(true)}>
            Preview what it will look like
          </button>
        )}
        <p className="cut-back">
          <Link to="/journey" className="btn-text">
            Back to your journey <span className="arrow">→</span>
          </Link>
        </p>
      </section>
    </main>
  );
}
