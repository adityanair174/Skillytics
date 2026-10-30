import { useMemo, useState } from "react";
import type { Side } from "../data/game";
import { type PlayerView, playerView, useMatch, useMatchData } from "../data/match";
import { ProofReveal } from "../screens/Proof";

// Dev only (/dev/proof, absent from production builds): the Proof reveal on real data, so
// it can be seen and judged before a real next match exists. Game 2 stands in for the
// match that set the mission and Game 4 for the next one. They were played the same day
// with no training between, so nothing here is proof, and the banner says so.

/** Game 4's p8 is Game 2's p14 (checked by eye: same kit down to the knee sleeves). */
const PAIR = { mission: "p14", next: "p8" };

type Scenario = "far" | "near" | "wide";

const SCENARIOS: { id: Scenario; label: string; note: string }[] = [
  { id: "far", label: "Far-side mission", note: "Pretend the mission was a run towards the ball on the far side." },
  { id: "near", label: "Near-side mission", note: "Pretend the mission was a run towards the ball on the near side (p8's real edge in Game 4)." },
  { id: "wide", label: "Real Game 2 edge", note: "p14's real edge in Game 2: offer one wide angle, measured as a share of time." },
];

function showFor(view: PlayerView, side: Side): PlayerView {
  const seen = view.context.spells.filter((s) => s.side === side && s.response !== "unseen");
  const went = seen.filter((s) => s.response === "followed").length;
  return {
    ...view,
    edge: {
      ...view.edge,
      id: "show-for-ball",
      side,
      cue: [`Ball on the ${side} side?`, "Go and show for it. Once."],
      proof: { label: `Runs towards the ball on the ${side} side`, baseline: `${went} of ${seen.length}`, look: "At least one run towards it next match.", next: "once" },
    },
  };
}

export default function ProofPreview() {
  const now = useMatch();
  const then = useMatchData("game2");
  const [scenario, setScenario] = useState<Scenario>("far");
  // how many earlier test matches to pretend it already showed up in, to see each level's words
  const [before, setBefore] = useState(0);
  const missionView = useMemo(() => {
    const v = then.data ? playerView(then.data, PAIR.mission) : null;
    if (!v) return null;
    return scenario === "wide" ? v : showFor(v, scenario);
  }, [then.data, scenario]);
  const nextView = useMemo(() => playerView(now, PAIR.next), [now]);
  if (!then.data || !missionView || !nextView) return <main className="pr pr--waiting">{then.error ? "Game 2 isn't on this device." : "Loading…"}</main>;
  const current = SCENARIOS.find((s) => s.id === scenario);
  const next = { data: now, view: nextView, title: now.bundle.match.title };
  return (
    <ProofReveal
      key={`${scenario}-${before}`}
      mission={{ data: then.data, view: missionView, title: "Game 2" }}
      next={next}
      earlier={Array.from({ length: before }, () => next)}
      record={false}
      banner={
        <div className="pr-banner" role="note">
          <strong>Preview, not proof.</strong> Game 2 and Game 4 were played the same day with no training between. {current?.note}
          {before > 0 && ` Pretending Game 4 also counted ${before === 1 ? "once" : "twice"} before, to show the later levels.`}
          <span className="pr-banner-switch">
            {SCENARIOS.map((s) => (
              <button key={s.id} type="button" className={s.id === scenario ? "is-on" : ""} onClick={() => setScenario(s.id)}>
                {s.label}
              </button>
            ))}
          </span>
          <span className="pr-banner-switch">
            {[0, 1, 2].map((n) => (
              <button key={n} type="button" className={n === before ? "is-on" : ""} onClick={() => setBefore(n)}>
                {n === 0 ? "First look" : n === 1 ? "2nd match" : "3rd match"}
              </button>
            ))}
          </span>
        </div>
      }
    />
  );
}
