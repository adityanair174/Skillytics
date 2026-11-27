import { type FormEvent, useMemo, useState } from "react";
import { Exposure } from "../components/Exposure";
import { LightBadge } from "../components/LightBadge";
import { PlayerCard, cardImage, cardSignature, cardStats } from "../components/PlayerCard";
import { Reveal } from "../components/Reveal";
import { SeasonChart } from "../components/SeasonChart";
import { MiniPitch } from "../components/game/Moments";
import { ProofLoop } from "../components/journey/ProofLoop";
import { ProfileCard } from "../components/ProfileCard";
import { GOALS } from "../data/focus";
import { spanWords } from "../data/duration";
import { useHistory } from "../data/history";
import { displayName, useIdentity } from "../data/identity";
import { PROFILE_MATCHES, traits } from "../data/journey";
import { clearLifecycle } from "../data/lifecycle";
import { clearLinks } from "../data/links";
import { clearLog, useLog, workSummary } from "../data/log";
import { useMatch, useMatchData, usePlayer } from "../data/match";
import { allMoments } from "../data/moments";
import { type CardShow, POSITIONS, clearPassport, usePassport } from "../data/passport";
import { clearPlans, dayLabel, monthLabel } from "../data/plan";
import { clearRead } from "../data/read";
import { clearLocalProgress } from "../data/progress";
import { clearSaved, useSavedMoments } from "../data/saved";
import { illustrativeSeason } from "../data/season";
import { useTraining } from "../data/training";
import { formatClock, movementShown, withheldReason } from "../data/trust";
import { clearWatched } from "../data/watched";
import { saveImage } from "../lib/diagram";
import { Link, useRouter } from "../router";

// You answers: who am I becoming? Your card first (earned match by match, yours to send),
// then whether the work is showing up in your football, the moments you kept, how you play,
// your season and your history. The card counts your moments and sessions; what's in them,
// and your focus, stay private.

/** The lines in "How you play" are read from your main match only, so linking another match
 *  doesn't firm them up. It counts here once traits are read across matches. */
const TRAIT_MATCHES = 1;
const SEASON_SLOTS = 12;

const cap = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);

export function You() {
  const data = useMatch();
  const view = usePlayer();
  const { claim, setClaim, clearClaim } = useIdentity();
  const { details, save: saveDetails } = usePassport(view?.report.key);
  const { navigate } = useRouter();
  const match = data.bundle.match;
  const t = useTraining(match.id, view);
  const log = useLog();
  const [status, setStatus] = useState<string | null>(null);
  const [editing, setEditing] = useState(false);
  const [confirmClear, setConfirmClear] = useState(false);
  const [preview, setPreview] = useState(false);
  const [replay, setReplay] = useState(0);
  const [profileOpen, setProfileOpen] = useState(false);
  const history = useHistory();
  const saved = useSavedMoments(match.id, view?.report.key);
  const moments = useMemo(() => (view ? allMoments(data, view) : []), [data, view]);
  const profile = useMemo(() => (view ? traits(data, view) : []), [data, view]);
  // You vs you: the most recent other match you're in, else one you haven't found yourself in
  const others = history.matches.filter((m) => m.role !== "set");
  const linkedOther = others[others.length - 1] ?? null;
  const other = linkedOther ?? history.unfound[0] ?? null;
  const otherMatch = useMatchData(other?.id ?? null);
  // a match after the one that set your focus: the test of your mission
  const answer = history.tests[history.tests.length - 1] ?? null;
  if (!view || !claim) return null;

  // Dev only: ?matches=60 previews the card at a later level, labelled as an illustration.
  const previewMatches = import.meta.env.DEV ? Number(new URLSearchParams(window.location.search).get("matches")) : Number.NaN;
  const previewing = Number.isFinite(previewMatches) && previewMatches > 0;
  const played = previewing ? Math.round(previewMatches) : Math.max(1, history.count);

  const { report, analysis } = view;
  const name = displayName(claim) === "you" ? "You" : displayName(claim);
  const team = data.bundle.teams[report.team];
  const seen = Math.round(report.coverage.observed_s ?? 0);
  const work = workSummary(log.entries, t.blockId, t.player);
  const sessionsDone = t.training.filter((s) => t.progress.done[s.id]).length;
  // the card's numbers are counts from the player's own record, never what's in it
  const record = { moments: saved.ids.length, sessions: sessionsDone };
  const cardProps = { view, name, team, field: match.field, matchLabel: match.title, matchCount: played, details, record };
  const blockEntries = log.entries.filter((e) => e.blockId === t.blockId).map((e) => e.day);
  const since = t.plan.since ?? (blockEntries.length ? blockEntries.sort()[0] : t.today);
  const numbersLine = cardStats(view)
    .map((s) => `${s.value} ${s.label.split(" ")[0]}`)
    .join(" · ");
  const real = report.metrics.work_rate.status !== "withheld" ? (report.metrics.work_rate.value ?? null) : null;
  const season = illustrativeSeason(report.key, real);
  const kept = moments.filter((m) => saved.ids.includes(m.id));

  // The moments behind a trait, so every line about how you play can be checked.
  const showMe = (traitId: string): string | null => {
    const hit =
      traitId === "big-moments"
        ? moments.find((m) => m.kind === "busiest")
        : traitId === "ball"
          ? moments.find((m) => m.kind === "ball")
          : traitId.startsWith("ball-")
            ? moments.find((m) => m.kind === "ball" && m.side === traitId.slice(5))
            : undefined;
    return hit ? `/reel/${match.id}?m=${hit.id}` : null;
  };

  const save = async () => {
    setStatus("Making your card…");
    const blob = await cardImage(cardProps);
    setStatus(await saveImage(blob, `skillytics-${name.toLowerCase().replace(/\s+/g, "-")}-${match.id}.png`, "My Skillytics card"));
  };

  const submit = (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    const form = new FormData(e.currentTarget);
    const nextName = String(form.get("name") ?? "").trim();
    if (nextName && nextName !== claim.name) setClaim({ ...claim, name: nextName });
    saveDetails({
      number: String(form.get("number") ?? "").replace(/\D/g, "").slice(0, 2),
      position: String(form.get("position") ?? ""),
      place: String(form.get("place") ?? "").trim().slice(0, 32),
    });
    setEditing(false);
    setStatus("Card updated.");
  };

  const toggles: { key: keyof CardShow; label: string; detail: string }[] = [
    { key: "team", label: "Team", detail: `${team.name} · ${match.title}` },
    { key: "place", label: "Where you play", detail: details.place || "Add it above" },
    { key: "signature", label: "Signature line", detail: cardSignature(view) },
    { key: "numbers", label: "Numbers", detail: `${numbersLine} (estimates)` },
  ];

  const timeline = [
    ...history.before.map((m) => ({ when: m.when, title: `${m.title} · ${match.occasion}`, sub: "Found yourself in it too", state: "done" as const, to: "/ghost" as string | null })),
    { when: match.month, title: `${match.title} · ${match.occasion}`, sub: `${team.name} · ${spanWords(seen)} on camera`, state: "done", to: "/match" },
    {
      when: monthLabel(since),
      title: `Your focus · ${view.edge.short}`,
      sub: `${sessionsDone} of ${t.training.length} sessions${work.minutes ? ` · ${work.minutes} min logged` : ""}`,
      state: sessionsDone === t.training.length ? "done" : "now",
      to: "/train",
    },
    { when: t.match ? dayLabel(t.match, t.today) : "Next", title: "Your next match", sub: "Where your focus gets tested", state: "next", to: null },
    { when: "Later", title: "Competitions, clubs, seasons", sub: "Recorded here when they happen", state: "later", to: null },
  ] as const;

  return (
    <main className="page passport you">
      <div className="passport-grid">
        <div className="passport-card-col">
          <Reveal>
            <PlayerCard {...cardProps} illustrative={previewing} />
          </Reveal>
          <div className="passport-actions">
            <button type="button" className="btn btn-cta" onClick={save}>
              Save or send
            </button>
            <button type="button" className="btn btn-quiet" onClick={() => setEditing((v) => !v)} aria-expanded={editing}>
              {editing ? "Close" : "Edit card"}
            </button>
          </div>
          <p className="t-small passport-status" role="status">
            {status ?? "Private until you send it."}
          </p>
          {editing && (
            <div className="you-edit">
              <form className="card card-pad card-edit" onSubmit={submit}>
                <label>
                  <span>Name on the card</span>
                  <input name="name" defaultValue={claim.name} maxLength={28} autoComplete="off" />
                </label>
                <div className="card-edit-row">
                  <label>
                    <span>Shirt number</span>
                    <input name="number" defaultValue={details.number} inputMode="numeric" maxLength={2} placeholder="7" autoComplete="off" />
                  </label>
                  <label>
                    <span>Position</span>
                    <select name="position" defaultValue={details.position}>
                      <option value="">Not sure yet</option>
                      {POSITIONS.map((p) => (
                        <option key={p} value={p}>
                          {p}
                        </option>
                      ))}
                    </select>
                  </label>
                </div>
                <label>
                  <span>Where you play</span>
                  <input name="place" defaultValue={details.place} maxLength={32} placeholder="Bengaluru" autoComplete="off" />
                </label>
                <p className="t-small">Your choice, shown as yours. We never assess positions.</p>
                <button type="submit" className="btn btn-blue">
                  Save card
                </button>
              </form>
              <div className="card pp-switches" aria-label="On the card you save">
                <p className="t-label pp-switches-head">On the card you save</p>
                {toggles.map((tg) => {
                  const on = details.show[tg.key];
                  return (
                    <button key={tg.key} type="button" role="switch" aria-checked={on} className={`pp-switch ${on ? "is-on" : ""}`} onClick={() => saveDetails({ show: { ...details.show, [tg.key]: !on } })}>
                      <span className="pp-switch-text">
                        <strong>{tg.label}</strong>
                        <span>{tg.detail}</span>
                      </span>
                      <span className="pp-switch-track" aria-hidden="true">
                        <i />
                      </span>
                    </button>
                  );
                })}
                <p className="pp-private">The card counts your matches, the moments you kept and the sessions you did. What's in them, and your focus, never go on it.</p>
              </div>
            </div>
          )}
        </div>

        <div className="passport-info">
          <Reveal className="pillar-head">
            <p className="t-label">You</p>
            <h1 className="t-headline">
              Is the work <em>showing up?</em>
            </h1>
            <div className="row jy-chips">
              <span className="chip">
                {played} match{played === 1 ? "" : "es"} on camera
              </span>
              <span className="chip chip--blue">{sessionsDone === t.training.length ? "Focus trained" : "Focus in progress"}</span>
            </div>
            <p className="you-profile t-small">
              <span>
                Your focus fits{" "}
                <strong>{[details.position, GOALS.find((g) => g.id === details.goal)?.label].filter(Boolean).join(" · ") || "what this match showed"}</strong>
              </span>
              <button type="button" className="btn-text" onClick={() => setProfileOpen((v) => !v)} aria-expanded={profileOpen}>
                {profileOpen ? "Close" : "Change"}
              </button>
            </p>
          </Reveal>

          {profileOpen && <ProfileCard title="Make your focus yours" onDone={() => setProfileOpen(false)} />}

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
                <strong>{linkedOther ? `${other.title} and ${match.title}, on one pitch.` : `Were you in ${other.title} too?`}</strong>
                <span>{linkedOther ? "The same questions asked of both games." : "Find yourself in it, then see the two of you together."}</span>
              </span>
              <Link to="/ghost" className="btn btn-cta btn-sm">
                {linkedOther ? "Watch both" : `Find yourself in ${other.title}`}
              </Link>
            </Reveal>
          )}

          <section className="jy-section" aria-labelledby="kept">
            <div className="sec-head">
              <p id="kept" className="t-label">
                Moments you kept
              </p>
              <Link to={`/reel/${match.id}`} className="btn-text sec-link">
                Your highlights <span className="arrow">→</span>
              </Link>
            </div>
            {kept.length > 0 ? (
              <ul className="jy-kept">
                {kept.map((m) => (
                  <li key={m.id}>
                    <Link to={`/reel/${match.id}?m=${m.id}`} className="jy-kept-item card">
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
                <p className="t-small">Keep moments while you watch your highlights and they collect here, match after match: your own reel, private to you.</p>
                <Link to={`/reel/${match.id}`} className="btn btn-sm btn-quiet">
                  Watch your highlights
                </Link>
              </div>
            )}
          </section>

          <section className="jy-section" aria-labelledby="becoming">
            <div className="sec-head">
              <p id="becoming" className="t-label">
                How you play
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
                {profile.map((trait, i) => {
                  const href = showMe(trait.id);
                  return (
                    <Reveal as="li" key={trait.id} delay={Math.min(3, i) as 0 | 1 | 2 | 3} className={`jy-trait card ${trait.edge ? "is-edge" : ""}`}>
                      <div className="jy-trait-head">
                        <span className="jy-trait-label">{trait.label}</span>
                        {trait.edge ? <span className="jy-trait-tag">Your focus</span> : <LightBadge light={trait.light} />}
                      </div>
                      <strong className="jy-trait-line">{trait.statement}</strong>
                      <span className="jy-trait-evidence">{trait.evidence}</span>
                      {href && (
                        <Link to={href} className="btn-text jy-trait-show">
                          Show me <span className="arrow">→</span>
                        </Link>
                      )}
                    </Reveal>
                  );
                })}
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
                    const slot = history.matches[i];
                    const next = i === played;
                    return (
                      <li key={i} className={slot ? "is-real" : next ? "is-next" : ""}>
                        <i aria-hidden="true" />
                        {slot && <span>{slot.title}</span>}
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
              {played >= PROFILE_MATCHES && (
                <Link to="/cut" className="cut-row card card-pad">
                  <span className="cut-row-text">
                    <span className="t-label">The Cut</span>
                    <strong>See where you stand</strong>
                    <span>{played} matches on camera.</span>
                  </span>
                </Link>
              )}
            </div>
          </section>

          <section className="pp-section" aria-labelledby="history">
            <div className="sec-head">
              <p id="history" className="t-label">
                Your football history
              </p>
              <span className="t-small">{work.minutes ? `${work.minutes} min of practice logged` : "From the cameras and your log"}</span>
            </div>
            <ol className="pp-history card card-pad">
              {timeline.map((h) => (
                <li key={h.title} className={`pp-event pp-event--${h.state}`}>
                  <span className="pp-event-when">{h.when}</span>
                  <span className="pp-event-dot" aria-hidden="true" />
                  <span className="pp-event-text">
                    {h.to ? (
                      <Link to={h.to}>
                        <strong>{h.title}</strong>
                      </Link>
                    ) : (
                      <strong>{h.title}</strong>
                    )}
                    <span>{h.sub}</span>
                  </span>
                </li>
              ))}
            </ol>
          </section>

          <div className="privacy">
            <p className="t-small">
              Private by default. Nothing leaves this device unless you send it, and nothing here is used for selection, scouting or medical decisions.
            </p>
            <div className="row">
              <button type="button" className="btn-text" onClick={() => navigate("/find")}>
                Not you? Find yourself again
              </button>
              {confirmClear ? (
                <span className="row">
                  <span className="t-small">Forget this device?</span>
                  <button
                    type="button"
                    className="btn-text"
                    onClick={() => {
                      clearLocalProgress();
                      clearWatched();
                      clearLog();
                      clearPlans();
                      clearSaved();
                      clearPassport();
                      clearLinks();
                      clearLifecycle();
                      clearRead();
                      clearClaim();
                      navigate("/find", { replace: true });
                    }}
                  >
                    Yes, forget
                  </button>
                  <button type="button" className="btn-text" onClick={() => setConfirmClear(false)}>
                    Keep
                  </button>
                </span>
              ) : (
                <button type="button" className="btn-text" onClick={() => setConfirmClear(true)}>
                  Forget this device
                </button>
              )}
            </div>
          </div>
        </div>
      </div>
    </main>
  );
}
