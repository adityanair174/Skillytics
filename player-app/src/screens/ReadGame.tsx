import { type ReactNode, type MouseEvent as ReactMouseEvent, useEffect, useMemo, useRef, useState } from "react";
import { useMatch, usePlayer } from "../data/match";
import { paceBars } from "../data/numbers";
import { todayISO } from "../data/plan";
import {
  type Grade,
  type Person,
  type Pools,
  type ReadQuestion,
  type Result,
  AROUND_M,
  ballAt,
  byIds,
  dailySet,
  findQuestions,
  focusQuestions,
  gradeRun,
  gradeSpace,
  gradeWhen,
  snapshot,
  spaceQuestions,
  usedBefore,
  useReadGame,
  weekOf,
} from "../data/read";
import { type Answer, type MatchTags, type TagMomentsDoc, loadTagMoments, sendTags, useTags } from "../data/tags";
import { formatClock, roundTo } from "../data/trust";
import type { Field, MatchData, TeamId } from "../data/types";
import type { Pt } from "../lib/showme";
import { Link, useRouter } from "../router";

// Read the game (/read): today's three questions, one at a time, under the lights. Each one
// asks, you answer with a tap, and the answer shows on the same picture: the gap, the run,
// the stretch. "Spot on", "close" or "it was here", never wrong. Finding yourself writes a real
// tag (the same as "Help us follow you"); everything else stays on this device.

const KIT: Record<string, string> = { red: "var(--kit-red)", blue: "var(--kit-blue)" };
const WORDS: Record<Grade, string> = { spot: "Spot on.", close: "Close.", miss: "It was here." };

function kitOf(data: MatchData, team: TeamId | null): string {
  if (team !== "team_a" && team !== "team_b") return "var(--chalk-faint)";
  return KIT[data.bundle.teams[team]?.kit ?? ""] ?? (team === "team_a" ? "#8fa2b4" : "#c9a8ae");
}

/** The pitch from above, everyone where they were at that second; a tap answers in metres. */
function ReadPitch({
  data,
  people,
  me,
  ball,
  onTap,
  children,
}: {
  data: MatchData;
  people: Person[];
  me: Pt | null;
  ball: Pt | null;
  onTap?: (p: Pt) => void;
  children?: ReactNode;
}) {
  const ref = useRef<SVGSVGElement>(null);
  const field: Field = data.bundle.match.field;
  const { length_m: L, width_m: W } = field;
  const pad = 1.6;
  const tap = (e: ReactMouseEvent<SVGSVGElement>) => {
    const svg = ref.current;
    const m = svg?.getScreenCTM()?.inverse();
    if (!svg || !m || !onTap) return;
    const pt = new DOMPoint(e.clientX, e.clientY).matrixTransform(m);
    onTap({ x: Math.min(L, Math.max(0, pt.x)), y: Math.min(W, Math.max(0, pt.y)) });
  };
  const goal = field.goal_width_m;
  const gy = field.goal_centre_y_m;
  return (
    <svg
      ref={ref}
      className={`rd-pitch${onTap ? " is-live" : ""}`}
      viewBox={`${-pad} ${-pad} ${L + 2 * pad} ${W + 2 * pad}`}
      onClick={tap}
      role={onTap ? "button" : "img"}
      aria-label={onTap ? "The pitch at that moment. Tap where you'd answer." : "The pitch at that moment"}
    >
      <defs>
        <clipPath id="rd-pitch-clip">
          <rect x={0} y={0} width={L} height={W} rx={0.6} />
        </clipPath>
      </defs>
      <rect x={0} y={0} width={L} height={W} rx={0.6} className="rd-grass" />
      {Array.from({ length: 8 }, (_, i) => (
        <rect key={i} x={(i * L) / 8} y={0} width={L / 16} height={W} className="rd-stripe" />
      ))}
      <rect x={0} y={0} width={L} height={W} rx={0.6} className="rd-line" />
      <line x1={field.halfway_x_m} x2={field.halfway_x_m} y1={0} y2={W} className="rd-line" />
      <circle cx={field.halfway_x_m} cy={W / 2} r={3.2} className="rd-line" />
      <rect x={-0.9} y={gy - goal / 2} width={0.9} height={goal} className="rd-goal" />
      <rect x={L} y={gy - goal / 2} width={0.9} height={goal} className="rd-goal" />
      {people.map((p) => (
        <circle key={p.key} cx={p.x} cy={p.y} r={0.78} className="rd-person" style={{ fill: kitOf(data, p.team) }} />
      ))}
      {ball && <circle cx={ball.x} cy={ball.y} r={0.42} className="rd-ball" />}
      {me && (
        <g className="rd-me">
          <circle cx={me.x} cy={me.y} r={1.9} className="rd-me-halo" />
          <circle cx={me.x} cy={me.y} r={0.95} className="rd-me-dot" />
        </g>
      )}
      {children}
    </svg>
  );
}

/** Your tap, as the pitch shows it. */
const TapMark = ({ at }: { at: Pt }) => (
  <g className="rd-tap">
    <line x1={at.x - 0.8} y1={at.y - 0.8} x2={at.x + 0.8} y2={at.y + 0.8} />
    <line x1={at.x - 0.8} y1={at.y + 0.8} x2={at.x + 0.8} y2={at.y - 0.8} />
  </g>
);

const linePath = (pts: Pt[]) => pts.map((p, i) => `${i ? "L" : "M"}${p.x.toFixed(2)} ${p.y.toFixed(2)}`).join(" ");

function runCurve(from: Pt, to: Pt): string {
  const len = Math.hypot(to.x - from.x, to.y - from.y) || 1;
  const bend = len * 0.16;
  const cx = (from.x + to.x) / 2 - ((to.y - from.y) / len) * bend;
  const cy = (from.y + to.y) / 2 + ((to.x - from.x) / len) * bend;
  return `M${from.x.toFixed(2)} ${from.y.toFixed(2)} Q${cx.toFixed(2)} ${cy.toFixed(2)} ${to.x.toFixed(2)} ${to.y.toFixed(2)}`;
}

interface Reveal {
  result: Result;
  title: string;
  detail: string;
}

export function ReadGame() {
  const data = useMatch();
  const view = usePlayer();
  const { navigate } = useRouter();
  const match = data.bundle.match;
  const key = view?.report.key ?? null;
  const day = useMemo(() => todayISO(), []);
  const { record, start, answer } = useReadGame(match.id, key);
  const [stored, storeTags] = useTags(match.id);
  const [tagDoc, setTagDoc] = useState<TagMomentsDoc | null | undefined>(data.bundle.identity?.tag_moments ? undefined : null);
  const [begun, setBegun] = useState(false);
  const [index, setIndex] = useState<number | null>(null);
  const [tapped, setTapped] = useState<Pt | number | null>(null);
  const [reveal, setReveal] = useState<Reveal | null>(null);

  useEffect(() => {
    if (!data.bundle.identity?.tag_moments) return;
    let alive = true;
    loadTagMoments(data.base, data.bundle.identity.tag_moments).then((d) => alive && setTagDoc(d));
    return () => {
      alive = false;
    };
  }, [data.base, data.bundle.identity?.tag_moments]);

  const run = data.bundle.identity?.run ?? null;
  const slots = useMemo(() => (key && tagDoc ? (tagDoc.players[key] ?? []) : []), [tagDoc, key]);
  const tags: MatchTags =
    stored && stored.playerKey === key && stored.run === run
      ? stored
      : { matchId: match.id, playerKey: key ?? "", run, answers: {}, updatedAt: new Date().toISOString(), sentAt: null, player: stored?.player ?? null };

  // the questions a match can ask (the gaps take a moment to find on a whole match: once)
  const space = useMemo(() => (view ? spaceQuestions(data, view) : []), [data, view]);
  const focus = useMemo(() => (view ? focusQuestions(data, view) : []), [data, view]);
  const allFinds = useMemo(() => slots.flatMap((s) => s.moments.map((m) => ({ kind: "find" as const, id: `find-${m.id}`, moment: m }))), [slots]);
  const ready = !!view && tagDoc !== undefined;
  const saved = record[day];

  const questions = useMemo<ReadQuestion[]>(() => {
    if (!ready || !view || !key) return [];
    if (saved) return byIds({ find: allFinds, space, focus }, saved.ids);
    const fresh: Pools = { find: findQuestions(slots, tags.answers), space, focus };
    return dailySet(fresh, view.edge, `${match.id}|${key}|${day}`, usedBefore(record, day));
    // today's set is fixed once saved; tag answers changing mid-day must not reshuffle it
  }, [ready, saved, allFinds, space, focus, view, key, match.id, day]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!saved && questions.length) start(day, questions.map((q) => q.id));
  }, [saved, questions, start, day]);

  const results = saved?.results ?? {};
  const firstOpen = questions.findIndex((q) => results[q.id] === undefined);
  const current = index ?? (firstOpen < 0 ? questions.length : firstOpen);
  const q = questions[current] ?? null;
  const doneToday = questions.length > 0 && questions.every((x) => results[x.id] !== undefined);
  const started = begun || Object.keys(results).length > 0;

  if (!view) return null;
  const me = (t: number): Pt | null => {
    const s = snapshot(data, t).find((p) => p.key === view.report.key);
    return s ? { x: s.x, y: s.y } : null;
  };

  const settle = (id: string, r: Reveal) => {
    // stay on this question (its answer is now saved, so "first open" moves on) until Next
    setIndex(current);
    setReveal(r);
    answer(day, id, r.result);
  };

  const next = () => {
    setReveal(null);
    setTapped(null);
    setIndex(current + 1);
  };

  const tagWith = (momentId: string, value: Answer) => {
    const nextTags: MatchTags = { ...tags, answers: { ...tags.answers, [momentId]: value }, updatedAt: new Date().toISOString() };
    storeTags(nextTags);
    sendTags(nextTags, slots).then((after) => {
      if (after.sentAt) storeTags(after);
    });
  };

  const close = () => navigate("/");

  // ----- the end of today's set -----
  const week = weekOf(record, day);
  const graded = questions.map((x) => results[x.id]).filter((r): r is Grade => r === "spot" || r === "close" || r === "miss");
  const spots = graded.filter((r) => r === "spot").length;
  const closes = graded.filter((r) => r === "close").length;

  const top = (
    <div className="rd-top">
      <div className="cs-bars" aria-hidden="true">
        {questions.map((x, i) => (
          <i key={x.id} style={{ ["--p" as string]: results[x.id] !== undefined || i < current ? 1 : 0 }} />
        ))}
      </div>
      <div className="cs-meta">
        <span className="cs-title">Read the game · {match.title}</span>
        <span className="cs-controls">
          <button type="button" className="cs-icon" onClick={close} aria-label="Close">
            ×
          </button>
        </span>
      </div>
    </div>
  );

  if (!ready) {
    return (
      <main className="rd">
        {top}
        <p className="rd-wait t-small">Finding today's moments…</p>
      </main>
    );
  }

  if (!questions.length) {
    return (
      <main className="rd">
        {top}
        <div className="rd-card">
          <p className="rd-kicker">Read the game</p>
          <h1 className="rd-title">Nothing to read in this match yet.</h1>
          <p className="rd-detail">We need a few moments with you and the players around you in view. Your next match brings new ones.</p>
          <button type="button" className="btn btn-cta" onClick={close}>
            Back to Today
          </button>
        </div>
      </main>
    );
  }

  if (!started && !doneToday) {
    return (
      <main className="rd">
        {top}
        <div className="rd-card rd-intro">
          <p className="rd-kicker">Today · {questions.length} quick questions</p>
          <h1 className="rd-title">
            Read the game. <em>Your own match, frozen.</em>
          </h1>
          <p className="rd-detail">
            Moments from {match.title}, stopped where they happened.{" "}
            {[
              questions.some((x) => x.kind === "find") && "Find yourself",
              questions.some((x) => x.kind === "space") && "spot the gap",
              questions.some((x) => x.kind !== "find" && x.kind !== "space") && "try your focus",
            ]
              .filter(Boolean)
              .join(", ")
              .replace(/^./, (c) => c.toUpperCase())}
            . About two minutes.
          </p>
          <button type="button" className="btn btn-cta" onClick={() => setBegun(true)}>
            Start
          </button>
        </div>
      </main>
    );
  }

  if (!q) {
    return (
      <main className="rd">
        {top}
        <div className="rd-card rd-end">
          <p className="rd-kicker">Done for today</p>
          <h1 className="rd-title">
            {graded.length ? (
              <>
                {spots} spot on{closes ? `, ${closes} close` : ""}. <em>See you tomorrow.</em>
              </>
            ) : (
              <>
                Thanks. <em>See you tomorrow.</em>
              </>
            )}
          </h1>
          <p className="rd-detail">Three new moments tomorrow, from the same match until your next one lands.</p>
          <ol className="rd-week" aria-label="The days you read the game this week">
            {week.map((d) => (
              <li key={d.day} className={`${d.done ? "is-done" : ""}${d.today ? " is-today" : ""}`}>
                <i aria-hidden="true" />
                <span>{new Date(`${d.day}T12:00:00`).toLocaleDateString("en-GB", { weekday: "narrow" })}</span>
              </li>
            ))}
          </ol>
          <div className="row">
            <button type="button" className="btn btn-cta" onClick={close}>
              Back to Today
            </button>
            <Link to="/match" className="btn btn-ghost">
              Your match
            </Link>
          </div>
        </div>
      </main>
    );
  }

  // ----- one question -----
  let ask = "";
  let kicker = `${current + 1} of ${questions.length}`;
  let body: ReactNode = null;

  if (q.kind === "find") {
    const m = q.moment;
    const [x0, y0, x1, y1] = m.crop_xyxy;
    const w = x1 - x0;
    const h = y1 - y0;
    ask = "Which one is you?";
    kicker += ` · ${formatClock(m.t)}`;
    body = (
      <>
        <div className="tag-stage rd-frame" style={{ aspectRatio: `${w} / ${h}` }}>
          <img src={`${data.base}${m.image}`} alt={`The match at ${formatClock(m.t)}, everyone outlined`} draggable={false} />
          {m.people.map((box, i) => (
            <button
              key={`${m.id}-${i}`}
              type="button"
              disabled={!!reveal}
              className={`tag-person${tapped === i ? " is-picked" : ""}${reveal && tapped === i ? " is-you" : ""}`}
              style={{ left: `${((box[0] - x0) / w) * 100}%`, top: `${((box[1] - y0) / h) * 100}%`, width: `${((box[2] - box[0]) / w) * 100}%`, height: `${((box[3] - box[1]) / h) * 100}%` }}
              aria-label={`This is me (person ${i + 1} in the picture)`}
              onClick={() => {
                setTapped(i);
                tagWith(m.id, i);
                settle(q.id, { result: "tagged", title: "That's you.", detail: `At ${formatClock(m.t)}. The next run of this match follows you a little better for it.` });
              }}
            />
          ))}
        </div>
        {!reveal && (
          <button
            type="button"
            className="btn-text rd-skip"
            onClick={() => {
              tagWith(m.id, "not_here");
              settle(q.id, { result: "not-here", title: "No problem.", detail: "We'll find you in another moment from the same stretch." });
            }}
          >
            I'm not in this one
          </button>
        )}
      </>
    );
  }

  if (q.kind === "space") {
    const people = snapshot(data, q.t).filter((p) => p.key !== view.report.key);
    const mine = me(q.t);
    ask = q.ball ? "Where's the biggest gap near the ball?" : "Where's the biggest gap near you?";
    kicker += ` · ${formatClock(q.t)}`;
    const answerAt = (p: Pt) => {
      if (reveal) return;
      setTapped(p);
      const g = gradeSpace(people, q.gap, p);
      const r = Math.round(q.gap.radius);
      settle(q.id, {
        result: g,
        title: WORDS[g],
        detail: g === "spot" ? `That gap was about ${r} m from anyone.` : `The biggest gap near the ${q.ball ? "ball" : "play"} was here: about ${r} m from anyone.`,
      });
    };
    body = (
      <ReadPitch data={data} people={people} me={mine} ball={q.ball} onTap={reveal ? undefined : answerAt}>
        {!reveal && <circle cx={q.around.x} cy={q.around.y} r={AROUND_M} className="rd-around" clipPath="url(#rd-pitch-clip)" />}
        {reveal && <circle cx={q.gap.centre.x} cy={q.gap.centre.y} r={q.gap.radius} className="rd-gap" clipPath="url(#rd-pitch-clip)" />}
        {reveal && <circle cx={q.gap.centre.x} cy={q.gap.centre.y} r={0.5} className="rd-gap-dot" />}
        {tapped && typeof tapped !== "number" && <TapMark at={tapped} />}
      </ReadPitch>
    );
  }

  if (q.kind === "run") {
    const people = snapshot(data, q.t).filter((p) => p.key !== view.report.key);
    ask = q.prompt;
    kicker += ` · ${formatClock(q.t)}`;
    const answerAt = (p: Pt) => {
      if (reveal) return;
      setTapped(p);
      const g = gradeRun(q.from, q.to, p);
      const cue = `${view.edge.cue[0]} ${view.edge.cue[1]}`;
      settle(q.id, {
        result: g,
        title: g === "spot" ? "That's the run." : g === "close" ? "That's the idea." : "Try this one.",
        detail: `${cue} In the match, the dotted line is where you went.`,
      });
    };
    body = (
      <ReadPitch data={data} people={people} me={q.from} ball={q.ball ?? ballAt(data, q.t)} onTap={reveal ? undefined : answerAt}>
        {reveal && q.did.length > 1 && <path d={linePath(q.did)} className="rd-did" />}
        {reveal && <path d={runCurve(q.from, q.to)} className="rd-run" />}
        {reveal && <circle cx={q.to.x} cy={q.to.y} r={1.1} className="rd-ghost" />}
        {tapped && typeof tapped !== "number" && <TapMark at={tapped} />}
      </ReadPitch>
    );
  }

  if (q.kind === "when") {
    const duration = match.duration_s;
    const bin = Math.max(1, Math.round(duration / 60));
    const bars = paceBars(view.analysis.speed, data.hz, duration, bin);
    const peak = Math.max(0.1, ...bars.map((b) => b.speed ?? 0));
    ask = "When was your busiest spell?";
    const answerAt = (e: ReactMouseEvent<HTMLDivElement>) => {
      if (reveal) return;
      const rect = e.currentTarget.getBoundingClientRect();
      const t = ((e.clientX - rect.left) / rect.width) * duration;
      setTapped(t);
      const g = gradeWhen(q.start, q.end, t, duration);
      settle(q.id, { result: g, title: WORDS[g], detail: `Your busiest fifteen seconds were ${formatClock(q.start)} to ${formatClock(q.end)}. Find that pace again, on purpose.` });
    };
    body = (
      <div className={`rd-strip${reveal ? "" : " is-live"}`} onClick={answerAt} role="button" aria-label="Your match from start to finish. Tap when you think your busiest spell was.">
        {bars.map((b) => (
          <i key={b.t} style={{ height: `${Math.max(4, ((b.speed ?? 0) / peak) * 100)}%` }} className={b.speed === null ? "is-gap" : ""} />
        ))}
        {reveal && <span className="rd-strip-hit" style={{ left: `${(q.start / duration) * 100}%`, width: `${Math.max(1.2, ((q.end - q.start) / duration) * 100)}%` }} />}
        {typeof tapped === "number" && <span className="rd-strip-tap" style={{ left: `${(tapped / duration) * 100}%` }} />}
        <span className="rd-strip-ends" aria-hidden="true">
          <span>0:00</span>
          <span>{formatClock(duration)}</span>
        </span>
      </div>
    );
  }

  if (q.kind === "fade") {
    const kept = roundTo(q.kept * 100, 5);
    const truth = q.kept < 0.9 ? "early" : q.kept > 1.1 ? "late" : "same";
    ask = "Were you quicker early in the match, or late?";
    const choose = (pick: "early" | "late" | "same") => {
      if (reveal) return;
      setTapped(pick === "early" ? 0 : pick === "late" ? 1 : 2);
      settle(q.id, {
        result: pick === truth ? "spot" : "miss",
        title: pick === truth ? "Spot on." : truth === "early" ? "Early, by a way." : truth === "late" ? "Late, as it happens." : "About the same.",
        detail: `Late on, you covered about ${kept}% of the ground a minute you covered early. ${view.edge.cue[0]} ${view.edge.cue[1]}`,
      });
    };
    body = (
      <div className="rd-choices">
        {(["early", "late", "same"] as const).map((c, i) => (
          <button key={c} type="button" className={`rd-choice${tapped === i ? " is-picked" : ""}${reveal && c === truth ? " is-truth" : ""}`} disabled={!!reveal} onClick={() => choose(c)}>
            {c === "early" ? "Early on" : c === "late" ? "Late on" : "About the same"}
          </button>
        ))}
      </div>
    );
  }

  return (
    <main className="rd">
      {top}
      <div key={q.id} className="rd-card rd-question">
        <p className="rd-kicker">{kicker}</p>
        <h1 className="rd-title rd-ask">{ask}</h1>
        <div className="rd-visual">{body}</div>
        <div className="rd-answer" aria-live="polite">
          {reveal ? (
            <>
              <strong className={`rd-result rd-result--${reveal.result}`}>{reveal.title}</strong>
              <span className="rd-detail">{reveal.detail}</span>
              <button type="button" className="btn btn-cta" onClick={next}>
                {current + 1 < questions.length ? "Next" : "Finish"} <span className="arrow">→</span>
              </button>
            </>
          ) : (
            <span className="rd-hint">{q.kind === "find" ? "Tap yourself." : q.kind === "when" ? "Tap the strip." : q.kind === "fade" ? "Pick one." : "Tap the pitch."}</span>
          )}
        </div>
      </div>
    </main>
  );
}
