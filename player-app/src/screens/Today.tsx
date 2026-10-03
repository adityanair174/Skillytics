import { useMemo, useState } from "react";
import { LightBadge } from "../components/LightBadge";
import { MissionSheet } from "../components/MissionSheet";
import { Reveal } from "../components/Reveal";
import { SessionRunner } from "../components/SessionRunner";
import { StoryDiagram } from "../components/story/StoryDiagram";
import { type Session, sessionMinutes } from "../data/edge";
import { displayName, useIdentity } from "../data/identity";
import { useMatch, usePlayer } from "../data/match";
import { dayLabel } from "../data/plan";
import { buildStory } from "../data/story";
import { replayHref } from "../data/replay";
import { useTraining } from "../data/training";
import { useStoryWatched } from "../data/watched";
import { Link, useRouter } from "../router";

// Today answers one question: what do I do now? One edge, one picture, one week of steps.
// Everything else lives in the other four pillars.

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
  verb: string;
  run: () => void;
}

export function Today() {
  const data = useMatch();
  const view = usePlayer();
  const { claim } = useIdentity();
  const { navigate } = useRouter();
  const matchId = data.bundle.match.id;
  const t = useTraining(matchId, view);
  const watched = useStoryWatched(matchId, view?.report.key);
  const frames = useMemo(() => (view ? buildStory(data, view) : []), [data, view]);
  const [running, setRunning] = useState<Session | null>(null);
  const [missionOpen, setMissionOpen] = useState(false);
  if (!view) return null;

  const { edge } = view;
  const name = displayName(claim);
  const { training, progress, match, plan } = t;
  const edgeFrame = frames.find((f) => f.kind === "edge");
  const patternAt = frames.findIndex((f) => f.kind === "pattern");
  const whyAt = patternAt >= 0 ? patternAt : frames.findIndex((f) => f.kind === "edge");
  const chapters = frames.filter((f) => f.kind !== "end");
  const seconds = chapters.reduce((sum, f) => sum + f.duration, 0);

  const steps: Step[] = [
    {
      id: "story",
      title: "Watch your story",
      meta: `${chapters.length} frames · ${storyLength(seconds)}`,
      done: watched,
      verb: "Play",
      run: () => navigate(`/story/${matchId}`),
    },
    ...training.map((s) => ({
      id: s.id,
      title: s.title,
      meta: `${t.when(s.id)} · ${sessionMinutes(s)} min`,
      done: !!progress.done[s.id],
      verb: "Start",
      run: () => setRunning(s),
    })),
  ];
  const now = steps.findIndex((s) => !s.done);
  const doneCount = steps.filter((s) => s.done).length;
  const matchDayNow = now === -1;

  return (
    <main className="page today">
      <header className="today-head">
        <h1 className="today-name">{name === "you" ? "Today" : name}</h1>
        <span className="chip">After {data.bundle.match.title}</span>
      </header>

      <div className="today-grid">
        <Reveal className="edge-card night night-card">
          <div className="edge-card-top">
            <p className="t-label">Your edge this week</p>
            {edge.observation && <LightBadge light={edge.light} label={edge.observation.tag} />}
          </div>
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
              {edge.evidence.length > 0 && (
                <Link to={replayHref(matchId, { windows: edge.evidence, label: edge.short })} className="btn btn-cta btn-sm">
                  <span className="play-glyph" aria-hidden="true" />
                  Show me
                </Link>
              )}
            </span>
          </div>
        </Reveal>

        <Reveal delay={1} className="week card">
          <div className="week-head">
            <p className="t-label">This week</p>
            <span className="week-count">
              {doneCount} of {steps.length} done
            </span>
          </div>
          <div className="week-bar" aria-hidden="true">
            <i style={{ width: `${(doneCount / steps.length) * 100}%` }} />
          </div>
          <ol className="steps">
            {steps.map((step, i) => {
              const state = step.done ? "done" : i === now ? "now" : "next";
              return (
                <li key={step.id} className={`step step--${state}`}>
                  <span className="step-mark" aria-hidden="true">
                    {step.done ? <Check /> : i + 1}
                  </span>
                  <span className="step-text">
                    <strong>{step.title}</strong>
                    <span>{step.meta}</span>
                  </span>
                  {step.done ? (
                    step.id === "story" ? (
                      <button type="button" className="btn-text step-again" onClick={step.run}>
                        Replay
                      </button>
                    ) : (
                      <span className="step-done">Done</span>
                    )
                  ) : (
                    <button type="button" className={`btn btn-sm ${state === "now" ? "btn-cta" : "btn-quiet"}`} onClick={step.run}>
                      {step.id === "story" && <span className="play-glyph" aria-hidden="true" />}
                      {step.verb}
                    </button>
                  )}
                </li>
              );
            })}
            <li className={`step step--match ${matchDayNow ? "step--now" : ""}`}>
              <span className="step-mark" aria-hidden="true">
                <Flag />
              </span>
              <span className="step-text">
                <strong>Match day</strong>
                <span>
                  {match ? `${dayLabel(match)} · ` : ""}
                  {plan.cue ? `“${plan.cue}”` : edge.short}
                </span>
              </span>
              <button type="button" className={`btn btn-sm ${matchDayNow ? "btn-cta" : "btn-quiet"}`} onClick={() => setMissionOpen(true)}>
                Mission
              </button>
            </li>
          </ol>
        </Reveal>
      </div>

      <MissionSheet
        open={missionOpen}
        onClose={() => setMissionOpen(false)}
        data={data}
        view={view}
        cue={plan.cue}
        onPrimer={(primer) => {
          setMissionOpen(false);
          setRunning(primer);
        }}
      />
      {running && <SessionRunner session={running} blockId={t.blockId} player={view.report.key} mission={edge.cue.join(" ")} cue={plan.cue} onClose={() => setRunning(null)} />}
    </main>
  );
}
