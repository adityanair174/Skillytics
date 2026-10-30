import { useMemo, useState } from "react";
import { DayPicker } from "../components/DayPicker";
import { DrillDemo } from "../components/DrillDemo";
import { LogSheet } from "../components/LogSheet";
import { MissionSheet } from "../components/MissionSheet";
import { Reveal } from "../components/Reveal";
import { SessionRunner } from "../components/SessionRunner";
import { StoryDiagram } from "../components/story/StoryDiagram";
import { type Session, sessionMinutes, sessionNeeds } from "../data/edge";
import { FEELS, entriesFor, sortLog, useLog, workSummary } from "../data/log";
import { useMatch, usePlayer } from "../data/match";
import { addDays, dayLabel, dayNumber, daysBetween, isoDay, weekday } from "../data/plan";
import { replayHref } from "../data/replay";
import { buildStory } from "../data/story";
import { useTraining } from "../data/training";
import { Link } from "../router";
import { Check } from "./Today";

// Train answers: what do I practise? The week at a glance, two short sessions you can
// start in one tap, match day in your own words, and a log of the work between games.

type Picker = { kind: "match" } | { kind: "session"; session: Session } | null;

function Chevron({ className = "" }: { className?: string }) {
  return (
    <svg className={className} viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="m4 6 4 4 4-4" />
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

export function Train() {
  const data = useMatch();
  const view = usePlayer();
  const matchId = data.bundle.match.id;
  const t = useTraining(matchId, view);
  const log = useLog();
  const frames = useMemo(() => (view ? buildStory(data, view) : []), [data, view]);
  const [running, setRunning] = useState<Session | null>(null);
  const [missionOpen, setMissionOpen] = useState(false);
  const [picker, setPicker] = useState<Picker>(null);
  const [logOpen, setLogOpen] = useState(false);
  const [openDrill, setOpenDrill] = useState<string | null>(null);
  if (!view) return null;

  const { edge } = view;
  const { training, primer, plan, match, today, progress } = t;
  const finished = training.filter((s) => progress.done[s.id]).length;
  const next = training.findIndex((s) => !progress.done[s.id]);
  const minutes = training.reduce((sum, s) => sum + sessionMinutes(s), 0);
  const promise = frames.find((f) => f.kind === "promise");
  const summary = workSummary(log.entries, t.blockId, t.player);
  const entries = sortLog(entriesFor(log.entries, t.player)).slice(0, 8);
  const stripLength = match ? Math.max(7, Math.min(daysBetween(today, match), 9) + 1) : 7;
  const strip = Array.from({ length: stripLength }, (_, i) => addDays(today, i));
  // A finished session sits on the day it was done; the rest on their planned day.
  const dayOf = (s: Session) => (progress.done[s.id] ? isoDay(new Date(progress.done[s.id])) : plan.days[s.id]);
  const sessionDays = match ? Math.max(1, daysBetween(today, match)) : 7;
  const pickable = Array.from({ length: sessionDays }, (_, i) => addDays(today, i));
  const matchOptions = Array.from({ length: 14 }, (_, i) => addDays(today, i));

  return (
    <main className="page train">
      <header className="pillar-head train-head">
        <p className="t-label">Block 1 · from {data.bundle.match.title}</p>
        <h1 className="t-headline">
          {edge.headline[0]} <em>{edge.headline[1]}</em>
        </h1>
        <div className="train-progress">
          <span className="train-pips" aria-hidden="true">
            {training.map((s) => (
              <i key={s.id} className={progress.done[s.id] ? "on" : ""} />
            ))}
          </span>
          <span>
            {finished} of {training.length} sessions · {minutes} min in total
          </span>
        </div>
      </header>

      <Reveal className="week-plan card">
        <div className="week-plan-head">
          <p className="t-label">Your week</p>
          <button type="button" className={`match-pick ${match ? "is-set" : ""}`} onClick={() => setPicker({ kind: "match" })}>
            <span className="match-pick-icon">
              <Flag />
            </span>
            <span>
              <small>Next match</small>
              <strong>{match ? dayLabel(match, today) : "Set the day"}</strong>
            </span>
            <Chevron />
          </button>
        </div>
        <ol className="week-strip" aria-label="Your week, day by day">
          {strip.map((day) => {
            const here = training.filter((s) => dayOf(s) === day);
            const isMatch = match === day;
            return (
              <li key={day} className={`ws-day ${day === today ? "is-today" : ""} ${isMatch ? "is-match" : ""} ${here.length ? "has-session" : ""}`}>
                <span className="ws-name">{day === today ? "Today" : weekday(day)}</span>
                <span className="ws-num">{dayNumber(day)}</span>
                <span className="ws-marks">
                  {here.map((s) => (
                    <i key={s.id} className={progress.done[s.id] ? "is-done" : ""} title={s.title}>
                      {progress.done[s.id] ? <Check /> : training.indexOf(s) + 1}
                    </i>
                  ))}
                  {isMatch && (
                    <i className="is-match" title="Match day">
                      <Flag />
                    </i>
                  )}
                </span>
              </li>
            );
          })}
        </ol>
        <p className="t-small week-plan-note">
          {match ? `Sessions spread before ${weekday(match)}, with a rest day when there's room. Tap a session's day to move it.` : "Set your next match and the sessions spread themselves before it."}
        </p>
      </Reveal>

      <div className="sessions">
        {training.map((session, i) => {
          const done = !!progress.done[session.id];
          const isNext = i === next;
          const when = t.when(session.id);
          return (
            <Reveal key={session.id} delay={(Math.min(2, i) as 0 | 1 | 2)} className={`session card ${done ? "is-done" : ""} ${isNext ? "is-next" : ""}`}>
              <div className="session-top">
                {done ? (
                  <span className="chip">Done</span>
                ) : (
                  <button type="button" className={`chip day-chip ${isNext ? "chip--blue" : ""} ${when === "Catch up" ? "is-late" : ""}`} onClick={() => setPicker({ kind: "session", session })} aria-label={`${session.title}: ${when}. Change the day`}>
                    {when}
                    <Chevron />
                  </button>
                )}
                <span className="session-min">
                  <strong>{sessionMinutes(session)}</strong> min
                </span>
              </div>
              <h2 className="session-title">{session.title}</h2>
              <div className="needs" aria-label="What you need">
                {sessionNeeds(session).map((n) => (
                  <span key={n} className="need">
                    {n}
                  </span>
                ))}
              </div>
              <ol className="drills">
                {session.drills.map((d, k) => {
                  const key = `${session.id}:${k}`;
                  const open = openDrill === key;
                  return (
                    <li key={d.name} className={open ? "is-open" : ""}>
                      <button type="button" className="drill-row" aria-expanded={open} onClick={() => setOpenDrill(open ? null : key)}>
                        <span className="drill-n">{k + 1}</span>
                        <span className="drill-name">{d.name}</span>
                        <span className="drill-min">{d.minutes}′</span>
                        <Chevron className="drill-chev" />
                      </button>
                      {open && (
                        <div className="drill-more">
                          <DrillDemo demo={d.demo} label={d.how} />
                          <p className="drill-how">{d.how}</p>
                          <p className="drill-why">{d.why}</p>
                        </div>
                      )}
                    </li>
                  );
                })}
              </ol>
              {done ? (
                <div className="session-done">
                  <span className="check-mark">
                    <Check />
                  </span>
                  <span>Done</span>
                  <button
                    type="button"
                    className="btn-text"
                    onClick={() => {
                      progress.undo(session.id);
                      log.removeSession(t.blockId, session.id);
                    }}
                  >
                    Undo
                  </button>
                </div>
              ) : (
                <button type="button" className={`btn ${isNext ? "btn-cta" : "btn-quiet"} session-go`} onClick={() => setRunning(session)}>
                  <span className="play-glyph" aria-hidden="true" />
                  Start session
                </button>
              )}
            </Reveal>
          );
        })}
      </div>

      <Reveal className="mission night night-card">
        <div className="mission-copy">
          <p className="t-label">Match day{match ? ` · ${dayLabel(match, today)}` : ""}</p>
          <p className="mission-line">
            {edge.cue[0]} <em>{edge.cue[1]}</em>
          </p>
          <label className="cue-field">
            <span>Say it in your own words</span>
            <input
              key={plan.cue}
              defaultValue={plan.cue}
              maxLength={48}
              placeholder="Show early, show once"
              onBlur={(e) => t.setCue(e.currentTarget.value)}
              onKeyDown={(e) => e.key === "Enter" && e.currentTarget.blur()}
            />
          </label>
          <div className="mission-actions">
            {primer && (
              <button type="button" className="btn btn-cta" onClick={() => setRunning(primer)}>
                <span className="play-glyph" aria-hidden="true" />
                {sessionMinutes(primer)}-min primer
              </button>
            )}
            <button type="button" className="btn btn-ghost" onClick={() => setMissionOpen(true)}>
              Mission card
            </button>
            {edge.evidence.length > 0 && (
              <Link to={replayHref(data.bundle.match.id, { edge: true })} className="btn-text mission-show">
                Show me what you mean <span className="arrow">→</span>
              </Link>
            )}
          </div>
        </div>
        {promise && (
          <div className="mission-pic">
            <StoryDiagram frame={promise} data={data} view={view} live />
          </div>
        )}
      </Reveal>

      <Reveal className="log card card-pad">
        <div className="log-head">
          <div>
            <p className="t-label">Practice log</p>
            <p className="log-sum">
              {summary.sessions} of {training.length} sessions
              {summary.other ? ` · ${summary.other} other` : ""}
              {summary.minutes ? ` · ${summary.minutes} min` : ""}
            </p>
          </div>
          <button type="button" className="btn btn-sm btn-quiet" onClick={() => setLogOpen(true)}>
            + Log practice
          </button>
        </div>
        {entries.length > 0 ? (
          <ol className="log-list">
            {entries.map((e) => (
              <li key={e.id} className="log-item">
                <span className="log-day">{dayLabel(e.day, today)}</span>
                <span className="log-main">
                  <strong>{e.title}</strong>
                  <span>
                    {e.minutes} min
                    {e.feel && <span className={`feel-chip feel-chip--${e.feel}`}>{FEELS.find((f) => f.id === e.feel)?.label}</span>}
                  </span>
                  {e.note && <q>{e.note}</q>}
                </span>
                {e.kind === "other" && (
                  <button type="button" className="log-remove" aria-label={`Remove ${e.title}`} onClick={() => log.remove(e.id)}>
                    ×
                  </button>
                )}
              </li>
            ))}
          </ol>
        ) : (
          <p className="t-small log-empty">Finished sessions land here on their own. Add team training or a kickabout too: it's all the work between games.</p>
        )}
      </Reveal>

      <p className="t-small train-note">These are football drills, not medical or fitness advice. Stop if anything hurts.</p>

      <DayPicker
        open={picker?.kind === "match"}
        title="When's your next match?"
        note="Sessions not done yet spread themselves before it."
        days={matchOptions}
        selected={match}
        onPick={(day) => t.setMatchDay(day)}
        onClose={() => setPicker(null)}
        noneLabel="Not sure yet"
      />
      <DayPicker
        open={picker?.kind === "session"}
        title={picker?.kind === "session" ? `Move “${picker.session.title}”` : ""}
        days={pickable}
        selected={picker?.kind === "session" ? (plan.days[picker.session.id] ?? null) : null}
        onPick={(day) => picker?.kind === "session" && day && t.setDay(picker.session.id, day)}
        onClose={() => setPicker(null)}
      />
      <LogSheet open={logOpen} onClose={() => setLogOpen(false)} player={view.report.key} />
      <MissionSheet
        open={missionOpen}
        onClose={() => setMissionOpen(false)}
        data={data}
        view={view}
        cue={plan.cue}
        onPrimer={(p) => {
          setMissionOpen(false);
          setRunning(p);
        }}
      />
      {running && <SessionRunner session={running} blockId={t.blockId} player={view.report.key} mission={edge.cue.join(" ")} cue={plan.cue} onClose={() => setRunning(null)} />}
    </main>
  );
}
