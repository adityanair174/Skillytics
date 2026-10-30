import { type ReactNode, useEffect, useMemo, useState } from "react";
import { ProofFootage } from "../components/ProofFootage";
import { LightBadge } from "../components/LightBadge";
import { useHistory } from "../data/history";
import { displayName, useIdentity } from "../data/identity";
import { useLifecycleMarks } from "../data/lifecycle";
import { type PlayerView, playerView, useMatch, useMatchesData, usePlayer } from "../data/match";
import { replayHref } from "../data/replay";
import type { MatchData } from "../data/types";
import { LEVEL_LABEL, evidenceFrom, proofLine, proofResult } from "../lib/proof";
import { useReducedMotion } from "../lib/motion";
import { Link, useRouter } from "../router";

// The Proof reveal: the mission you trained for, then the new match, then the moment it
// showed up (or the honest "not yet"). Nothing else on screen: no nav, no cards. It only
// ever runs on a match played after the one that set the mission, and it reads every such
// match: one showing is a first sign, two is showing up again, three is part of your game.

export interface ProofGame {
  data: MatchData;
  view: PlayerView;
  title: string;
}

type Beat = "mission" | "looked" | "moment" | "count" | "line";
const HOLD: Partial<Record<Beat, number>> = { mission: 3200, looked: 2400, count: 3000 };

const LADDER = ["signal", "repeated", "sustained"] as const;
const NONE: ProofGame[] = [];

/** `earlier` are the test matches before `next`, oldest first. */
/** `record` is false for previews: they never count as having seen your answer. */
export function ProofReveal({ mission, next, earlier = NONE, banner, record = true }: { mission: ProofGame; next: ProofGame; earlier?: ProofGame[]; banner?: ReactNode; record?: boolean }) {
  const { claim } = useIdentity();
  const { markProofSeen } = useLifecycleMarks(claim ? `${claim.matchId}:${claim.playerKey}` : null);
  const { navigate } = useRouter();
  const reduced = useReducedMotion();
  const result = useMemo(() => proofResult(mission.view, next.view), [mission.view, next.view]);
  const evidence = useMemo(() => evidenceFrom([...earlier.map((g) => proofResult(mission.view, g.view)), result]), [earlier, mission.view, result]);
  const line = proofLine(result, evidence);
  const reached = LADDER.indexOf(evidence.level as (typeof LADDER)[number]);
  const [beat, setBeat] = useState<Beat>(reduced ? "line" : "mission");
  const [footage, setFootage] = useState(true);
  const name = displayName(claim);
  const edge = mission.view.edge;

  const after = (b: Beat): Beat => {
    if (b === "mission") return "looked";
    if (b === "looked") return result.kind === "saw" && result.moment && footage ? "moment" : "count";
    if (b === "moment") return "count";
    return "line";
  };
  const advance = () => setBeat((b) => after(b));

  // reaching the answer is seeing it: Today moves on to your journey
  useEffect(() => {
    if (beat === "line" && record) markProofSeen(next.data.bundle.match.id);
  }, [beat, record, markProofSeen, next.data]);

  useEffect(() => {
    const ms = HOLD[beat];
    if (!ms || reduced) return;
    const id = window.setTimeout(advance, ms);
    return () => window.clearTimeout(id);
  }, [beat, reduced]); // eslint-disable-line react-hooks/exhaustive-deps

  const watch = result.moment
    ? replayHref(next.data.bundle.match.id, { windows: [result.moment], label: "The moment" })
    : result.windows.length
      ? replayHref(next.data.bundle.match.id, { windows: result.windows, label: `${next.title}: the chances` })
      : null;
  const back = () => (window.history.length > 1 ? window.history.back() : navigate("/journey"));

  return (
    <main className={`pr pr--${beat} pr--${result.kind}`} onClick={(e) => !(e.target as HTMLElement).closest("button, a") && beat !== "line" && beat !== "moment" && advance()}>
      <button type="button" className="lr-back pr-close" onClick={back} aria-label="Close">
        ×
      </button>
      {banner}

      <section className={`pr-beat ${beat === "mission" ? "is-on" : ""}`} aria-hidden={beat !== "mission"}>
        <p className="pr-kicker">Your mission from {mission.title}</p>
        <h1 className="pr-big">
          {edge.cue[0]} <em>{edge.cue[1]}</em>
        </h1>
      </section>

      <section className={`pr-beat ${beat === "looked" ? "is-on" : ""}`} aria-hidden={beat !== "looked"}>
        <span className="pr-sweep" aria-hidden="true" />
        <h1 className="pr-big">
          {next.title}. <em>We looked for it.</em>
        </h1>
      </section>

      {beat === "moment" && result.moment && (
        <section className="pr-beat is-on pr-moment">
          <p className="pr-kicker">We think we saw it · {next.title}</p>
          <ProofFootage
            data={next.data}
            playerKey={next.view.report.key}
            moment={result.moment}
            name={name !== "you" ? name : null}
            onDone={advance}
            onUnavailable={() => {
              setFootage(false);
              setBeat("count");
            }}
          />
        </section>
      )}

      <section className={`pr-beat ${beat === "count" || beat === "line" ? "is-on" : ""} ${beat === "line" ? "is-settled" : ""}`} aria-hidden={beat !== "count" && beat !== "line"}>
        <p className="pr-kicker">{result.label}</p>
        <div className="pr-count">
          <div>
            <span>{mission.title}</span>
            <strong>{result.before ?? "–"}</strong>
          </div>
          <span className="pr-arrow" aria-hidden="true">
            →
          </span>
          <div className="pr-now">
            <span>{next.title}</span>
            <strong>{result.now ?? "–"}</strong>
          </div>
        </div>
        {(result.kind === "saw" || evidence.showed > 0) && (
          <ol className="pr-ladder" aria-label={`${evidence.showed} of ${LADDER.length} matches it has shown up in`}>
            {LADDER.map((level, i) => (
              <li key={level} className={i <= reached ? "is-on" : ""}>
                <i aria-hidden="true" />
                {LEVEL_LABEL[level]}
              </li>
            ))}
          </ol>
        )}
        {beat === "line" && (
          <div className="pr-line">
            <h1 className="pr-big pr-big--line">
              {line.lead} <em>{line.lit}</em>
            </h1>
            <p className="pr-sub">{line.sub}</p>
            <LightBadge light={result.light} label="Estimated from the match cameras" />
            <span className="pr-actions">
              {watch && (
                <Link to={watch} className="btn btn-cta">
                  <span className="play-glyph" aria-hidden="true" />
                  {result.moment ? "Watch the moment" : result.windows.length > 1 ? "Watch the chances" : "Watch the chance"}
                </Link>
              )}
              {evidence.complete || evidence.canMoveOn ? (
                <Link to="/journey" className="btn btn-ghost">
                  {evidence.complete ? "Your journey" : "Think about a new edge"}
                </Link>
              ) : (
                <Link to="/train" className="btn btn-ghost">
                  Keep the mission
                </Link>
              )}
            </span>
          </div>
        )}
      </section>

      {beat !== "line" && beat !== "moment" && <span className="pr-tap">Tap to go on</span>}
    </main>
  );
}

/** /proof: only for matches you've found yourself in that came after the one that set your mission. */
export function Proof() {
  const data = useMatch();
  const view = usePlayer();
  const history = useHistory();
  const loaded = useMatchesData(history.tests.map((m) => m.id));
  const games = useMemo(
    () =>
      history.tests.map((m) => {
        const d = loaded[m.id];
        const v = d ? playerView(d, m.playerKey) : null;
        return d && v ? { data: d, view: v, title: m.title } : null;
      }),
    [history.tests, loaded],
  );
  if (!view) return null;
  if (!history.tests.length) {
    return (
      <main className="pr pr--waiting">
        <Link to="/journey" className="lr-back pr-close" aria-label="Back">
          ×
        </Link>
        <section className="pr-beat is-on">
          <p className="pr-kicker">The answer</p>
          <h1 className="pr-big">
            Your next match <em>isn't in yet.</em>
          </h1>
          <p className="pr-sub">When it is, we'll look for your mission in it and show you what we find.</p>
        </section>
      </main>
    );
  }
  const ready = games.filter((g): g is ProofGame => g !== null);
  if (ready.length !== games.length) return null;
  return <ProofReveal mission={{ data, view, title: data.bundle.match.title }} next={ready[ready.length - 1]} earlier={ready.slice(0, -1)} />;
}
