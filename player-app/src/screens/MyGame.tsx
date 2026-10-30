import { useMemo, useRef, useState } from "react";
import { LightBadge } from "../components/LightBadge";
import { Reveal } from "../components/Reveal";
import { MomentList } from "../components/game/Moments";
import { Numbers } from "../components/game/Numbers";
import { type PlayRequest, Timeline } from "../components/game/Timeline";
import { WherePlayed } from "../components/game/WherePlayed";
import { useMatch, usePlayer } from "../data/match";
import { type KeyMoment, keyMoments } from "../data/moments";
import { useSavedMoments } from "../data/saved";
import { buildStory } from "../data/story";
import { overallLine, personalStatuses } from "../data/trust";
import { useStoryWatched } from "../data/watched";
import { replayHref } from "../data/replay";
import { Link, useRouter } from "../router";
import { storyLength } from "./Today";

// My Game answers: what happened? The story first; then your 90 seconds as a replay you
// can scrub, the moments worth going back to, where you played, and the numbers.

export function MyGame() {
  const data = useMatch();
  const view = usePlayer();
  const match = data.bundle.match;
  const frames = useMemo(() => (view ? buildStory(data, view) : []), [data, view]);
  const moments = useMemo(() => (view ? keyMoments(data, view) : []), [data, view]);
  const watched = useStoryWatched(match.id, view?.report.key);
  const saved = useSavedMoments(match.id, view?.report.key);
  const [request, setRequest] = useState<PlayRequest | null>(null);
  const [activeId, setActiveId] = useState<string | null>(null);
  const timeline = useRef<HTMLDivElement>(null);
  const { navigate } = useRouter();
  if (!view) return null;

  const { report } = view;
  const trust = overallLine(personalStatuses(report));
  const mine = data.bundle.teams[report.team];
  const theirs = data.bundle.teams[report.team === "team_a" ? "team_b" : "team_a"];
  const game = frames.find((f) => f.kind === "game");
  const chapters = frames.filter((f) => f.kind !== "end");
  const seconds = chapters.reduce((sum, f) => sum + f.duration, 0);
  const seen = Math.round(report.coverage.observed_s ?? 0);

  const play = (moment: KeyMoment) => {
    setActiveId(moment.id);
    setRequest((r) => ({ moment, nonce: (r?.nonce ?? 0) + 1 }));
    const box = timeline.current?.getBoundingClientRect();
    if (box && (box.top < 56 || box.top > window.innerHeight * 0.5)) timeline.current?.scrollIntoView({ behavior: "smooth", block: "start" });
  };

  return (
    <main className="page my-game">
      <header className="pillar-head">
        <p className="t-label">
          My game · {match.occasion} · {match.month}
        </p>
        <h1 className="t-headline">{match.title}</h1>
        <div className="row game-chips">
          <span className="chip game-teams">
            {mine.kit && <span className={`kit-dot kit-dot--${mine.kit}`} />}
            {mine.name}
            <span className="game-v">v</span>
            {theirs.kit && <span className={`kit-dot kit-dot--${theirs.kit}`} />}
            {theirs.name}
          </span>
          <span className="chip">
            Seen {seen} of {Math.round(match.duration_s)} s
          </span>
          <LightBadge light={trust.light} label={trust.title} />
        </div>
      </header>

      <Reveal>
        <Link to={`/story/${match.id}`} className="story-hero night night-card" aria-label={`Watch your ${match.title} story`}>
          <span className="story-hero-art" aria-hidden="true">
            <img src={`${data.base}${data.bundle.claim.image}`} alt="" />
          </span>
          <span className="story-hero-body">
            <span className="story-hero-tag">
              {watched ? "Your story" : "New · your story"} · {chapters.length} frames · {storyLength(seconds)}
            </span>
            {game && (
              <span className="story-hero-line">
                {game.lead} <em>{game.lit}</em>
              </span>
            )}
            <span className="btn btn-cta story-hero-play">
              <span className="play-glyph" aria-hidden="true" />
              {watched ? "Watch again" : "Watch your story"}
            </span>
          </span>
        </Link>
      </Reveal>

      <section className="game-section" aria-labelledby="your-90">
        <div className="sec-head">
          <p id="your-90" className="t-label">
            Your {Math.round(match.duration_s)} seconds
          </p>
          <span className="t-small">Drag along the lanes, or tap a moment</span>
        </div>
        <div ref={timeline} className="timeline-anchor">
          <Timeline
            data={data}
            view={view}
            moments={moments}
            request={request}
            activeId={activeId}
            onPick={play}
            onEnded={() => setActiveId(null)}
            onFootage={(time) => navigate(replayHref(match.id, { t: time }))}
          />
        </div>
      </section>

      {moments.length > 0 && (
        <section className="game-section" aria-labelledby="moments">
          <div className="sec-head">
            <p id="moments" className="t-label">
              Moments worth another look
            </p>
            <span className="t-small">{saved.ids.length ? `${saved.ids.length} saved` : "Save the ones you want to keep"}</span>
          </div>
          <MomentList data={data} view={view} moments={moments} activeId={activeId} saved={saved.ids} onPlay={(m) => navigate(replayHref(match.id, { moments: [m.id] }))} onSave={saved.toggle} />
        </section>
      )}

      <section className="game-section" aria-labelledby="where">
        <div className="sec-head">
          <p id="where" className="t-label">
            Where you played
          </p>
        </div>
        <WherePlayed data={data} view={view} />
      </section>

      <section className="game-section" aria-labelledby="numbers">
        <div className="sec-head">
          <p id="numbers" className="t-label">
            Your numbers
          </p>
          <Link to="/how" className="btn-text sec-link">
            How sure are we? <span className="arrow">→</span>
          </Link>
        </div>
        <p className="nb-legend">
          <LightBadge light="soft" label="Estimate, rounded" />
          <LightBadge light="dark" label="Held back" />
        </p>
        <Numbers data={data} view={view} />
      </section>

      <div className="game-rows">
        <Link to={`/film/${match.id}`} className="game-row card">
          <span className="game-row-icon night" aria-hidden="true">
            <span className="play-glyph" />
          </span>
          <span className="game-row-text">
            <strong>Your match film</strong>
            <span>Your game as a short video to send. Nobody else's face in it.</span>
          </span>
          <span className="arrow game-row-arrow" aria-hidden="true">
            →
          </span>
        </Link>
        <Link to={`/game/${match.id}`} className="game-row card">
          <span className="game-row-icon night" aria-hidden="true">
            <span className="play-glyph" />
          </span>
          <span className="game-row-text">
            <strong>The full match story</strong>
            <span>Every pattern chapter by chapter, and the game around you</span>
          </span>
          <span className="arrow game-row-arrow" aria-hidden="true">
            →
          </span>
        </Link>
        <div className="game-row game-row--next card">
          <span className="game-row-icon game-row-icon--empty" aria-hidden="true" />
          <span className="game-row-text">
            <strong>Your next match</strong>
            <span>Play at a Skillytics pitch and its story lands here.</span>
          </span>
        </div>
      </div>
    </main>
  );
}
