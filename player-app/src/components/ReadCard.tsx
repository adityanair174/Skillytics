import { useMatch, usePlayer } from "../data/match";
import { todayISO } from "../data/plan";
import { PER_DAY, useReadGame, weekOf } from "../data/read";
import { Link } from "../router";

// Today's way into Read the game: three quick questions from your own match, every day. The
// week underneath counts the days you came back; a day you miss just stays empty.

export function ReadCard() {
  const data = useMatch();
  const view = usePlayer();
  const { record } = useReadGame(data.bundle.match.id, view?.report.key);
  if (!view) return null;
  const day = todayISO();
  const today = record[day];
  const done = !!today?.done;
  const answered = today ? Object.keys(today.results).length : 0;
  const week = weekOf(record, day);
  const days = week.filter((d) => d.done).length;

  return (
    <section className="read-card night night-card" aria-labelledby="read-card-title">
      <div className="read-card-top">
        <p id="read-card-title" className="t-label">
          Read the game
        </p>
        <ol className="read-card-week" aria-label={`${days} of 7 days this week`}>
          {week.map((d) => (
            <li key={d.day} className={`${d.done ? "is-done" : ""}${d.today ? " is-today" : ""}`}>
              <i aria-hidden="true" />
              <span>{new Date(`${d.day}T12:00:00`).toLocaleDateString("en-GB", { weekday: "narrow" })}</span>
            </li>
          ))}
        </ol>
      </div>
      <h2 className="read-card-title">
        {done ? (
          <>
            Done for today. <em>New ones tomorrow.</em>
          </>
        ) : answered ? (
          <>
            {PER_DAY - answered} to go. <em>Pick up where you left off.</em>
          </>
        ) : (
          <>
            Three quick questions. <em>Your own match, frozen.</em>
          </>
        )}
      </h2>
      <div className="read-card-foot">
        <span className="now-meta">{done ? (days > 1 ? `${days} days this week` : "Your first day this week") : "Find yourself, spot the gap, try your focus · 2 min"}</span>
        {!done && (
          <Link to="/read" className="btn btn-cta">
            {answered ? "Carry on" : "Start"}
          </Link>
        )}
      </div>
    </section>
  );
}
