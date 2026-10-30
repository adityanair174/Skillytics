import { useState } from "react";
import type { Session } from "../../data/edge";
import { useLog, workSummary } from "../../data/log";
import type { PlayerView } from "../../data/match";
import { addDays, dayLabel } from "../../data/plan";
import { useTraining } from "../../data/training";
import type { MatchData } from "../../data/types";
import { Link } from "../../router";
import { DayPicker } from "../DayPicker";
import { LightBadge } from "../LightBadge";
import { MissionSheet } from "../MissionSheet";
import { SessionRunner } from "../SessionRunner";

// Proof of transfer as a loop you can see your place in: the question your match asked,
// the work you've done, the match that tests it, and the answer.

type State = "done" | "now" | "next";

function Check() {
  return (
    <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M3.5 8.4 6.6 11.4 12.6 4.8" />
    </svg>
  );
}

export function ProofLoop({ data, view }: { data: MatchData; view: PlayerView }) {
  const t = useTraining(data.bundle.match.id, view);
  const log = useLog();
  const [picking, setPicking] = useState(false);
  const [missionOpen, setMissionOpen] = useState(false);
  const [running, setRunning] = useState<Session | null>(null);
  const { edge } = view;
  const work = workSummary(log.entries, t.blockId, t.player);
  const sessionsDone = t.training.filter((s) => t.progress.done[s.id]).length;
  const workDone = t.training.length > 0 && sessionsDone === t.training.length;

  const steps: { id: string; label: string; line: string; sub: string; state: State }[] = [
    {
      id: "question",
      label: "The question",
      line: edge.short,
      sub: edge.proof.baseline ? `${data.bundle.match.title}: ${edge.proof.baseline}` : `From ${data.bundle.match.title}`,
      state: "done",
    },
    {
      id: "work",
      label: "The work",
      line: `${sessionsDone} of ${t.training.length} sessions`,
      sub: [work.other ? `${work.other} other` : "", work.minutes ? `${work.minutes} min logged` : "Nothing logged yet"].filter(Boolean).join(" · "),
      state: workDone ? "done" : "now",
    },
    {
      id: "test",
      label: "The test",
      line: t.match ? `Next match · ${dayLabel(t.match, t.today)}` : "Your next match",
      sub: t.plan.cue ? `“${t.plan.cue}”` : edge.cue[1],
      state: workDone ? "now" : "next",
    },
    {
      id: "answer",
      label: "The answer",
      line: `Next match: ${edge.proof.next}`,
      sub: edge.proof.look,
      state: "next",
    },
  ];
  const now = steps.find((s) => s.state === "now");

  return (
    <div className="jy-proof card card-pad">
      <div className="jy-proof-head">
        <p className="t-label">Proof of transfer · Block 1</p>
        <LightBadge light="dark" label="Waiting for your next match" />
      </div>
      <ol className="jy-steps">
        {steps.map((s, i) => (
          <li key={s.id} className={`jy-step jy-step--${s.state}`}>
            <span className="jy-node" aria-hidden="true">
              {s.state === "done" ? <Check /> : i + 1}
            </span>
            <span className="jy-step-text">
              <span className="jy-step-label">
                {s.label}
                {s.state === "now" && <b>Now</b>}
              </span>
              <strong>{s.line}</strong>
              <span>{s.sub}</span>
            </span>
          </li>
        ))}
      </ol>
      {now && (
        <div className="jy-proof-foot">
          <p className="t-small">{now.id === "work" ? "Finish the block, then the match is the test." : t.match ? "The work is done. Take your cue into the match." : "The work is done. When's the match?"}</p>
          {now.id === "work" && (
            <Link to="/train" className="btn btn-cta btn-sm">
              Train for it
            </Link>
          )}
          {now.id === "test" &&
            (t.match ? (
              <button type="button" className="btn btn-cta btn-sm" onClick={() => setMissionOpen(true)}>
                Mission card
              </button>
            ) : (
              <button type="button" className="btn btn-cta btn-sm" onClick={() => setPicking(true)}>
                Set match day
              </button>
            ))}
        </div>
      )}
      <DayPicker
        open={picking}
        title="When's your next match?"
        note="Sessions not done yet spread themselves before it."
        days={Array.from({ length: 14 }, (_, i) => addDays(t.today, i))}
        selected={t.match}
        onPick={(day) => t.setMatchDay(day)}
        onClose={() => setPicking(false)}
        noneLabel="Not sure yet"
      />
      <MissionSheet
        open={missionOpen}
        onClose={() => setMissionOpen(false)}
        data={data}
        view={view}
        cue={t.plan.cue}
        onPrimer={(primer) => {
          setMissionOpen(false);
          setRunning(primer);
        }}
      />
      {running && <SessionRunner session={running} blockId={t.blockId} player={view.report.key} mission={edge.cue.join(" ")} cue={t.plan.cue} onClose={() => setRunning(null)} />}
    </div>
  );
}
