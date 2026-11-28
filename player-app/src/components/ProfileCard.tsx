import { GOALS } from "../data/focus";
import { useIdentity } from "../data/identity";
import { usePlayer } from "../data/match";
import { POSITIONS, usePassport } from "../data/passport";

// Two taps that make your focus yours: where you usually play, and what you want from your
// football right now. Both are your words, never an assessment; the focus reads them (data/focus.ts),
// and the position is the same one your card shows.

const POSITION_WORDS: Record<(typeof POSITIONS)[number], string> = {
  Goalkeeper: "In goal",
  Defender: "At the back",
  Midfielder: "Midfield",
  Forward: "Up front",
  "All over": "All over",
};

export function ProfileCard({ title, onDone }: { title: string; onDone?: () => void }) {
  const { claim } = useIdentity();
  const { details, save } = usePassport(claim?.playerKey);
  const view = usePlayer();
  if (!claim) return null;

  return (
    <section className="profile-card card card-pad" aria-label={title}>
      <p className="t-label">{title}</p>
      <div className="profile-q">
        <p className="profile-ask" id="profile-where">
          Where do you usually play?
        </p>
        <div className="profile-chips" role="radiogroup" aria-labelledby="profile-where">
          {POSITIONS.map((p) => {
            const on = details.position === p;
            return (
              <button key={p} type="button" role="radio" aria-checked={on} className={`profile-chip ${on ? "is-on" : ""}`} onClick={() => save({ position: on ? "" : p })}>
                {POSITION_WORDS[p]}
              </button>
            );
          })}
        </div>
      </div>
      <div className="profile-q">
        <p className="profile-ask" id="profile-want">
          What do you want from your football right now?
        </p>
        <div className="profile-goals" role="radiogroup" aria-labelledby="profile-want">
          {GOALS.map((g) => {
            const on = details.goal === g.id;
            return (
              <button key={g.id} type="button" role="radio" aria-checked={on} className={`profile-goal ${on ? "is-on" : ""}`} onClick={() => save({ goal: on ? "" : g.id })}>
                <strong>{g.label}</strong>
                <span>{g.detail}</span>
              </button>
            );
          })}
        </div>
      </div>
      {view && details.goal && (
        <div className="profile-result" role="status">
          <span>
            Your focus: <strong>{view.edge.short}</strong>
          </span>
          {onDone && (
            <button type="button" className="btn btn-sm btn-blue" onClick={onDone}>
              Done
            </button>
          )}
        </div>
      )}
    </section>
  );
}
