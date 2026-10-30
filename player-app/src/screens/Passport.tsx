import { type FormEvent, useState } from "react";
import { LightBadge } from "../components/LightBadge";
import { PlayerCard, cardImage, cardSignature, cardStats } from "../components/PlayerCard";
import { Reveal } from "../components/Reveal";
import { displayName, useIdentity } from "../data/identity";
import { clearLog, useLog, workSummary } from "../data/log";
import { useMatch, usePlayer } from "../data/match";
import { CARD_STYLES, type CardShow, POSITIONS, clearPassport, usePassport } from "../data/passport";
import { clearPlans, dayLabel, monthLabel } from "../data/plan";
import { useHistory } from "../data/history";
import { clearLifecycle } from "../data/lifecycle";
import { clearLinks } from "../data/links";
import { clearLocalProgress } from "../data/progress";
import { clearSaved } from "../data/saved";
import { useTraining } from "../data/training";
import { clearWatched } from "../data/watched";
import { saveImage } from "../lib/diagram";
import { Link, useRouter } from "../router";

// Passport answers: who am I as a player? A card that's yours, a record that travels, and
// you decide what goes on the copy you send. Your edge, moments and practice stay private.

export function Passport() {
  const data = useMatch();
  const view = usePlayer();
  const { claim, setClaim, clearClaim } = useIdentity();
  const { details, save: saveDetails } = usePassport(view?.report.key);
  const { navigate } = useRouter();
  const t = useTraining(data.bundle.match.id, view);
  const log = useLog();
  const [status, setStatus] = useState<string | null>(null);
  const [editing, setEditing] = useState(false);
  const [confirmClear, setConfirmClear] = useState(false);
  const matchHistory = useHistory();
  if (!view || !claim) return null;
  const played = Math.max(1, matchHistory.count);

  const name = displayName(claim) === "you" ? "You" : displayName(claim);
  const team = data.bundle.teams[view.report.team];
  const match = data.bundle.match;
  const cardProps = { view, name, team, field: match.field, matchLabel: match.title, matchCount: played, details };
  const seen = Math.round(view.report.coverage.observed_s ?? 0);
  const work = workSummary(log.entries, t.blockId, t.player);
  const sessionsDone = t.training.filter((s) => t.progress.done[s.id]).length;
  const blockEntries = log.entries.filter((e) => e.blockId === t.blockId).map((e) => e.day);
  const since = t.plan.since ?? (blockEntries.length ? blockEntries.sort()[0] : t.today);
  const numbersLine = cardStats(view)
    .map((s) => `${s.value} ${s.label.split(" ")[0]}`)
    .join(" · ");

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
    { key: "place", label: "Where you play", detail: details.place || "Add it with Edit card" },
    { key: "signature", label: "Signature line", detail: cardSignature(view) },
    { key: "numbers", label: "Numbers", detail: `${numbersLine} (estimates)` },
  ];

  const history = [
    ...matchHistory.before.map((m) => ({ when: m.when, title: `${m.title} · ${match.occasion}`, sub: "Found yourself in it too", state: "done" as const, to: "/ghost" as string | null })),
    { when: match.month, title: `${match.title} · ${match.occasion}`, sub: `${team.name} · ${seen} seconds on camera`, state: "done", to: "/game" },
    {
      when: monthLabel(since),
      title: `Block 1 · ${view.edge.short}`,
      sub: `${sessionsDone} of ${t.training.length} sessions${work.minutes ? ` · ${work.minutes} min logged` : ""}`,
      state: sessionsDone === t.training.length ? "done" : "now",
      to: "/train",
    },
    { when: t.match ? dayLabel(t.match, t.today) : "Next", title: "Your next match", sub: "The test for Block 1", state: "next", to: "/journey" },
    { when: "Later", title: "Competitions, clubs, seasons", sub: "Recorded here when they happen", state: "later", to: null },
  ] as const;

  return (
    <main className="page passport">
      <div className="passport-grid">
        <div className="passport-card-col">
          <Reveal>
            <PlayerCard {...cardProps} />
          </Reveal>
          <div className="pp-styles" role="radiogroup" aria-label="Card style">
            {CARD_STYLES.map((s) => (
              <button key={s.id} type="button" role="radio" aria-checked={details.style === s.id} className={`pp-swatch pp-swatch--${s.id} ${details.style === s.id ? "is-on" : ""}`} onClick={() => saveDetails({ style: s.id })}>
                <i aria-hidden="true" />
                {s.label}
              </button>
            ))}
          </div>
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
          )}
        </div>

        <div className="passport-info">
          <Reveal className="pillar-head">
            <p className="t-label">Player passport</p>
            <h1 className="t-headline">{name}</h1>
            <p className="t-lede">Your football record. It goes with you, whatever team you play for next.</p>
          </Reveal>

          <section className="pp-section" aria-labelledby="record">
            <div className="sec-head">
              <p id="record" className="t-label">
                Your record
              </p>
              <span className="t-small">From the cameras and your log</span>
            </div>
            <div className="pp-record">
              <div className="pp-tile card">
                <span className="pp-tile-label">Matches on camera</span>
                <strong>{played}</strong>
                <span className="pp-tile-sub">
                  {matchHistory.matches.length > 1 ? matchHistory.matches.map((m) => m.title).join(", ") : `${match.title} · ${match.month}`}
                </span>
              </div>
              <div className="pp-tile card">
                <span className="pp-tile-label">In view</span>
                <strong>
                  {seen}
                  <small> s</small>
                </strong>
                <span className="pp-tile-sub">{view.report.coverage.camera_support === "both" ? "Both cameras" : "One camera"}</span>
              </div>
              <div className="pp-tile card">
                <span className="pp-tile-label">Team</span>
                <strong className="pp-tile-team">
                  {team.kit && <span className={`kit-dot kit-dot--${team.kit}`} />}
                  {team.name}
                </strong>
                <span className="pp-tile-sub">{match.occasion}</span>
              </div>
              <div className="pp-tile card">
                <span className="pp-tile-label">Position</span>
                <strong>{details.position || "Your call"}</strong>
                <span className="pp-tile-sub">Self-chosen</span>
              </div>
              <div className="pp-tile card">
                <span className="pp-tile-label">Sessions done</span>
                <strong>
                  {sessionsDone}
                  <small> of {t.training.length}</small>
                </strong>
                <span className="pp-tile-sub">Block 1</span>
              </div>
              <div className="pp-tile card">
                <span className="pp-tile-label">Practice logged</span>
                <strong>
                  {work.minutes}
                  <small> min</small>
                </strong>
                <span className="pp-tile-sub">{work.other ? `Includes ${work.other} other` : "Sessions you finished"}</span>
              </div>
            </div>
            <p className="pp-note">
              <LightBadge light="soft" label="Matches are estimates" /> Practice is what you logged on this device.
            </p>
          </section>

          <section className="pp-section" aria-labelledby="on-card">
            <div className="sec-head">
              <p id="on-card" className="t-label">
                On the card you save
              </p>
            </div>
            <div className="card pp-switches">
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
              <p className="pp-private">Your edge, your moments and your practice never go on the card.</p>
            </div>
          </section>

          <section className="pp-section" aria-labelledby="history">
            <div className="sec-head">
              <p id="history" className="t-label">
                Your football history
              </p>
            </div>
            <ol className="pp-history card card-pad">
              {history.map((h) => (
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
