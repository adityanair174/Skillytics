import { useMemo, useState } from "react";
import { DrillDemo } from "../components/DrillDemo";
import { LightBadge } from "../components/LightBadge";
import { MissionSheet } from "../components/MissionSheet";
import { Reveal } from "../components/Reveal";
import { SessionRunner } from "../components/SessionRunner";
import { MatchDayPitch } from "../components/MatchDayPitch";
import { ProfileCard } from "../components/ProfileCard";
import { ReadCard } from "../components/ReadCard";
import { usePassport } from "../data/passport";
import { StoryDiagram } from "../components/story/StoryDiagram";
import { type Session, sessionMinutes, sessionNeeds } from "../data/edge";
import { useHistory } from "../data/history";
import { displayName, useIdentity } from "../data/identity";
import { type Stage, stageFor, useLifecycleMarks } from "../data/lifecycle";
import { useMatch, useMatchData, usePlayer } from "../data/match";
import { dayLabel } from "../data/plan";
import { buildStory } from "../data/story";
import { replayHref } from "../data/replay";
import { useTraining } from "../data/training";
import { useReelWatched, useStoryWatched } from "../data/watched";
import { allMoments } from "../data/moments";
import { reelItems } from "../data/reel";
import { movementShown } from "../data/trust";
import { Link } from "../router";

// Today answers one question: what do I do now? Exactly one thing, decided by where you are
// in the loop (data/lifecycle.ts): watch your game's story, understand your edge, train,
// play, see what we found, see your journey. The week underneath is where you are, not a
// menu; when your answer comes in, everything else steps aside.

export function storyLength(seconds: number): string {
  return seconds < 90 ? "1 min" : `${Math.round(seconds / 60)} min`;
}

export function Check() {
  return (
    <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M3.5 8.4 6.6 11.4 12.6 4.8" />
    </svg>
  );
}

function Flag() {
  return (
    <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M4 14V2.6M4 3h7.4l-1.6 2.6 1.6 2.6H4" />
    </svg>
  );
}

interface Step {
  id: string;
  title: string;
  meta: string;
  done: boolean;
}

const STAGE_LABEL: Record<Stage, string> = {
  story: "Your game is ready",
  highlights: "Your highlights",
  edge: "This is what we're working on",
  train: "Next",
  "match-day": "Match day",
  find: "Your next match",
  proof: "The answer",
  journey: "Journey updated",
};

export function Today() {
  const data = useMatch();
  const view = usePlayer();
  const { claim } = useIdentity();
  const matchId = data.bundle.match.id;
  const t = useTraining(matchId, view);
  const watched = useStoryWatched(matchId, view?.report.key);
  const reelSeen = useReelWatched(matchId, view?.report.key);
  // highlights only for a player the cameras followed well enough to show
  const hasReel = useMemo(() => !!view && movementShown(view.report) && reelItems(allMoments(data, view), null, data.bundle.match.duration_s).length > 0, [data, view]);
  const frames = useMemo(() => (view ? buildStory(data, view) : []), [data, view]);
  const history = useHistory();
  // the next match, when one's in that you haven't found yourself in: its own frame on the card
  const nextMatch = useMatchData(history.next?.id ?? null);
  const { marks, markEdgeUnderstood } = useLifecycleMarks(claim ? `${claim.matchId}:${claim.playerKey}` : null);
  const [running, setRunning] = useState<Session | null>(null);
  const { details } = usePassport(claim?.playerKey);
  // the two questions stay open, with the focus they lead to, until "Done"; they come back only from You
  const [askProfile, setAskProfile] = useState(() => !details.goal);
  const [missionOpen, setMissionOpen] = useState(false);
  if (!view) return null;

  const { edge } = view;
  const name = displayName(claim);
  const { training, progress, match, plan, primer } = t;
  const edgeFrame = frames.find((f) => f.kind === "edge");
  const patternAt = frames.findIndex((f) => f.kind === "pattern");
  const whyAt = patternAt >= 0 ? patternAt : frames.findIndex((f) => f.kind === "edge");
  const chapters = frames.filter((f) => f.kind !== "end");
  const seconds = chapters.reduce((sum, f) => sum + f.duration, 0);
  const left = training.filter((s) => !progress.done[s.id]);
  const latestTest = history.tests[history.tests.length - 1] ?? null;
  // dev only: `?stage=proof` shows a stage you can't reach yet (no match after your block began)
  const forced = import.meta.env.DEV ? (new URLSearchParams(window.location.search).get("stage") as Stage | null) : null;
  const stage: Stage = forced && forced in STAGE_LABEL ? forced : stageFor({
    storyWatched: watched,
    highlights: hasReel,
    highlightsWatched: reelSeen,
    edgeUnderstood: !!marks.edgeUnderstood,
    sessionsLeft: left.length,
    matchToday: !!match && dayLabel(match, t.today) === "Today",
    nextMatch: history.next?.id ?? null,
    latestTest: latestTest?.id ?? null,
    proofSeen: !!(latestTest && marks.proofSeen?.[latestTest.id]),
  });
  const nextSession = left[0] ?? null;
  const others = history.matches.filter((m) => m.role !== "set");

  const steps: Step[] = [
    { id: "story", title: "Watch your story", meta: `${chapters.length} frames · ${storyLength(seconds)}`, done: watched },
    ...(hasReel ? [{ id: "highlights", title: "Watch your highlights", meta: "Real footage, the camera on you", done: reelSeen }] : []),
    { id: "edge", title: "See what your focus means", meta: edge.short, done: !!marks.edgeUnderstood },
    ...training.map((s) => ({ id: s.id, title: s.title, meta: `${t.when(s.id)} · ${sessionMinutes(s)} min`, done: !!progress.done[s.id] })),
    { id: "match", title: "Match day", meta: `${match ? `${dayLabel(match, t.today)} · ` : ""}${plan.cue ? `“${plan.cue}”` : edge.short}`, done: false },
  ];
  const nowStep = { story: "story", highlights: "highlights", edge: "edge", train: nextSession?.id, "match-day": "match", find: null, proof: null, journey: null }[stage];
  const doneCount = steps.filter((s) => s.done).length;

  return (
    <main className="page today">
      <header className="today-head">
        <h1 className="today-name">{name === "you" ? "Today" : name}</h1>
        <span className="chip">After {latestTest ? latestTest.title : data.bundle.match.title}</span>
      </header>

      {askProfile && (stage === "story" || stage === "highlights" || stage === "edge" || stage === "train") && (
        <ProfileCard title={stage === "story" ? "Two taps before your story" : "Make your focus yours"} onDone={() => setAskProfile(false)} />
      )}

      <div className={`today-grid today-grid--${stage}`}>
        <Reveal className={`edge-card now-card now-card--${stage} night night-card`}>
          <div className="edge-card-top">
            <p className="t-label">
              {STAGE_LABEL[stage]}
              {stage === "match-day" && match ? ` · ${dayLabel(match, t.today)}` : ""}
              {stage === "proof" && latestTest ? ` · ${latestTest.title} is in` : ""}
              {stage === "find" && history.next ? ` · ${history.next.title} is in` : ""}
            </p>
            {stage === "edge" && edge.observation && <LightBadge light={edge.light} label={edge.observation.tag} />}
          </div>

          {stage === "story" && (
            <>
              <h2 className="edge-card-title">
                Your game is ready. <em>Watch its story first.</em>
              </h2>
              <div className="now-photo" style={{ viewTransitionName: "story-cover" }}>
                <img src={`${data.base}${data.bundle.claim.image}`} alt="" />
              </div>
              <div className="edge-card-foot">
                <span className="now-meta">
                  {chapters.length} frames · {storyLength(seconds)}
                </span>
                <Link to={`/story/${matchId}`} className="btn btn-cta">
                  <span className="play-glyph" aria-hidden="true" />
                  Watch your story
                </Link>
              </div>
            </>
          )}

          {stage === "highlights" && (
            <>
              <h2 className="edge-card-title">
                You, in the real footage. <em>The camera follows you.</em>
              </h2>
              <div className="now-photo now-photo--reel">
                <img src={`${data.base}${data.bundle.claim.image}`} alt="" />
                <span className="now-reel-tag">Following you</span>
              </div>
              <div className="edge-card-foot">
                <span className="now-meta">Your moments · keep the ones you like</span>
                <Link to={`/reel/${matchId}`} className="btn btn-cta">
                  <span className="play-glyph" aria-hidden="true" />
                  Watch your highlights
                </Link>
              </div>
            </>
          )}

          {stage === "edge" && (
            <>
              <h2 className="edge-card-title">
                {edge.headline[0]} <em>{edge.headline[1]}</em>
              </h2>
              {edgeFrame && (
                <div className="edge-card-visual">
                  <StoryDiagram frame={edgeFrame} data={data} view={view} live />
                </div>
              )}
              <div className="edge-card-foot">
                <p className="edge-proof">
                  {edge.proof.baseline && (
                    <>
                      <span>
                        Last match <b>{edge.proof.baseline}</b>
                      </span>
                      <span className="edge-proof-arrow" aria-hidden="true">
                        →
                      </span>
                    </>
                  )}
                  <span>
                    Next match <b className="lit">{edge.proof.next}</b>
                  </span>
                </p>
                <span className="edge-links">
                  {whyAt >= 0 && (
                    <Link to={`/story/${matchId}?frame=${whyAt + 1}`} className="btn-text edge-why">
                      Why?
                    </Link>
                  )}
                  <button type="button" className="btn-text edge-why" onClick={markEdgeUnderstood}>
                    I've got it
                  </button>
                  {edge.id === "help-cameras" ? (
                    <Link to="/follow" className="btn btn-cta">
                      A few quick taps
                    </Link>
                  ) : (
                    edge.evidence.length > 0 && (
                      <Link to={replayHref(matchId, { edge: true })} className="btn btn-cta">
                        <span className="play-glyph" aria-hidden="true" />
                        Show me what you mean
                      </Link>
                    )
                  )}
                </span>
              </div>
            </>
          )}

          {stage === "train" && nextSession && (
            <>
              <h2 className="edge-card-title">
                {sessionMinutes(nextSession)} minutes. <em>{nextSession.title}.</em>
              </h2>
              <div className="now-demo">
                <DrillDemo demo={nextSession.drills[0].demo} label={nextSession.drills[0].name} />
              </div>
              <div className="edge-card-foot">
                <span className="now-meta">
                  {t.when(nextSession.id)} · Bring: {sessionNeeds(nextSession).join(", ").toLowerCase()}
                </span>
                <span className="edge-links">
                  <Link to="/train" className="btn-text edge-why">
                    The plan
                  </Link>
                  <button type="button" className="btn btn-cta" onClick={() => setRunning(nextSession)}>
                    <span className="play-glyph" aria-hidden="true" />
                    Start
                  </button>
                </span>
              </div>
            </>
          )}

          {stage === "match-day" && (
            <>
              <h2 className="edge-card-title">
                {edge.cue[0]} <em>{edge.cue[1]}</em>
              </h2>
              <div className="edge-card-visual">
                <MatchDayPitch data={data} view={view} />
              </div>
              <div className="edge-card-foot">
                <span className="now-meta">{plan.cue ? `In your words: “${plan.cue}”` : "One thing. That's all."}</span>
                <span className="edge-links">
                  {primer && (
                    <button type="button" className="btn-text edge-why" onClick={() => setRunning(primer)}>
                      {sessionMinutes(primer)}-min primer
                    </button>
                  )}
                  <button type="button" className="btn btn-cta" onClick={() => setMissionOpen(true)}>
                    Mission card
                  </button>
                </span>
              </div>
            </>
          )}

          {stage === "find" && history.next && (
            <>
              <h2 className="edge-card-title">
                Your next match is in. <em>Find yourself in it.</em>
              </h2>
              {nextMatch.data && (
                <div className="now-photo">
                  <img src={`${nextMatch.data.base}${nextMatch.data.bundle.claim.image}`} alt="" />
                </div>
              )}
              <div className="edge-card-foot">
                <span className="now-meta">Then we'll look for your mission in it.</span>
                <span className="edge-links">
                  <button type="button" className="btn-text edge-why" onClick={() => history.next && history.markAbsent(history.next.id)}>
                    I wasn't in this one
                  </button>
                  <Link to={`/find/${history.next.id}`} className="btn btn-cta">
                    Find yourself
                  </Link>
                </span>
              </div>
            </>
          )}

          {stage === "proof" && (
            <>
              <h2 className="edge-card-title">
                We looked for it. <em>Did your mission show up?</em>
              </h2>
              <div className="now-sweep" aria-hidden="true" />
              <div className="edge-card-foot">
                <span className="now-meta">{edge.cue.join(" ")}</span>
                <Link to="/proof" className="btn btn-cta">
                  See what we found
                </Link>
              </div>
            </>
          )}

          {stage === "journey" && (
            <>
              <h2 className="edge-card-title">
                Your answer is in. <em>See where your mission stands.</em>
              </h2>
              <div className="edge-card-foot">
                <span className="now-meta">{edge.short}</span>
                <span className="edge-links">
                  {others.length > 0 && (
                    <Link to="/ghost" className="btn-text edge-why">
                      You vs you
                    </Link>
                  )}
                  <Link to="/journey" className="btn btn-cta">
                    Open your journey
                  </Link>
                </span>
              </div>
            </>
          )}
        </Reveal>

        <div className="today-side">
        {stage !== "story" && <ReadCard />}

        {stage !== "find" && stage !== "proof" && stage !== "journey" && (
          <Reveal delay={1} className="week card">
            <div className="week-head">
              <p className="t-label">This week</p>
              <span className="week-count">
                {doneCount} of {steps.length - 1} done
              </span>
            </div>
            <div className="week-bar" aria-hidden="true">
              <i style={{ width: `${(doneCount / (steps.length - 1)) * 100}%` }} />
            </div>
            <ol className="steps">
              {steps.map((step, i) => {
                const state = step.done ? "done" : step.id === nowStep ? "now" : "next";
                return (
                  <li key={step.id} className={`step step--${state} ${step.id === "match" ? "step--match" : ""}`}>
                    <span className="step-mark" aria-hidden="true">
                      {step.done ? <Check /> : step.id === "match" ? <Flag /> : i + 1}
                    </span>
                    <span className="step-text">
                      <strong>{step.title}</strong>
                      <span>{step.meta}</span>
                    </span>
                    {step.id === "story" && step.done && (
                      <Link to={`/story/${matchId}`} className="btn-text step-again">
                        Replay
                      </Link>
                    )}
                    {state === "now" && <span className="step-now">Now</span>}
                  </li>
                );
              })}
            </ol>
          </Reveal>
        )}
        </div>
      </div>

      <MissionSheet
        open={missionOpen}
        onClose={() => setMissionOpen(false)}
        data={data}
        view={view}
        cue={plan.cue}
        onPrimer={(primerSession) => {
          setMissionOpen(false);
          setRunning(primerSession);
        }}
      />
      {running && <SessionRunner session={running} blockId={t.blockId} player={view.report.key} mission={edge.cue.join(" ")} cue={plan.cue} onClose={() => setRunning(null)} />}
    </main>
  );
}
