import { useMemo } from "react";
import { LightBadge } from "../components/LightBadge";
import { Reveal } from "../components/Reveal";
import { MomentRow } from "../components/game/Moments";
import { YourNumbers } from "../components/game/Numbers";
import { EngineCard } from "../components/game/EngineCard";
import { HighlightsCard } from "../components/game/HighlightsCard";
import { WatchShelf } from "../components/game/WatchShelf";
import type { Span } from "../data/analysis";
import { useHistory } from "../data/history";
import { playerView, useMatch, useMatchData, usePlayer } from "../data/match";
import { type MomentGroup, allMoments, groupMoments } from "../data/moments";
import { replayHref } from "../data/replay";
import { useSavedMoments } from "../data/saved";
import { useTags } from "../data/tags";
import { buildStory } from "../data/story";
import { overallLine, personalStatuses } from "../data/trust";
import { useReelWatched, useStoryWatched } from "../data/watched";
import { compareTarget, compareWithYourself } from "../lib/compare";
import { Link, useRouter } from "../router";
import { storyLength } from "./Today";

// Match answers: what happened? You first: your highlights in the real footage, then the
// story, the film and the full match story, then the moments worth going back to (each one
// opens in your highlights), then your numbers: what they say, where you played, how your
// pace went, and each figure next to the same figure from your last match once you've found
// yourself in it. Every fact appears once here; the story and the full match story tell it
// at length.

export function Match() {
  const data = useMatch();
  const view = usePlayer();
  const match = data.bundle.match;
  const frames = useMemo(() => (view ? buildStory(data, view) : []), [data, view]);
  const groups = useMemo(() => (view ? groupMoments(allMoments(data, view)) : []), [data, view]);
  const watched = useStoryWatched(match.id, view?.report.key);
  const reelSeen = useReelWatched(match.id, view?.report.key);
  const saved = useSavedMoments(match.id, view?.report.key);
  const history = useHistory();
  const { navigate } = useRouter();
  const [tags] = useTags(match.id);

  // You vs you: your latest match before this one, once you've found yourself in it.
  const target = compareTarget(history.before);
  const other = useMatchData(target?.id ?? null);
  const compare = useMemo(() => {
    const thenView = other.data && target ? playerView(other.data, target.playerKey) : null;
    if (!view || !thenView || !other.data || !target) return null;
    return compareWithYourself({ view: thenView, title: target.title, duration: other.data.bundle.match.duration_s }, { view, title: match.title, duration: match.duration_s });
  }, [view, other.data, target, match]);
  // No earlier match found yet: the numbers invite you to find yourself in one.
  const unlock = target ? null : compareTarget(history.unfound.filter((m) => m.order < (history.set?.order ?? Infinity)));

  if (!view) return null;

  const { report } = view;
  const trust = overallLine(personalStatuses(report));
  const mine = data.bundle.teams[report.team];
  const theirs = data.bundle.teams[report.team === "team_a" ? "team_b" : "team_a"];
  const chapters = frames.filter((f) => f.kind !== "end");
  const seconds = chapters.reduce((sum, f) => sum + f.duration, 0);

  // every moment opens in your highlights, the camera on you; one the highlights left out opens in the replay
  const open = (group: MomentGroup) => navigate(`/reel/${match.id}?m=${group.moments[0].id}`);
  const save = (group: MomentGroup) => {
    const ids = group.moments.map((m) => m.id);
    const all = ids.every((id) => saved.ids.includes(id));
    // a group is saved or not as a whole: save the missing ones, or unsave them all
    for (const id of ids) if (all || !saved.ids.includes(id)) saved.toggle(id);
  };
  const watch = (span: Span, label: string) => navigate(replayHref(match.id, { windows: [span], label }));
  const savedCount = groups.filter((g) => g.moments.every((m) => saved.ids.includes(m.id))).length;
  // You chose "Later" on the moments to tap yourself in (or haven't seen them): ask once more.
  const askTags = !!data.bundle.identity?.tag_moments && !(tags && tags.playerKey === report.key && Object.keys(tags.answers).length);

  return (
    <main className="page my-game match-page">
      <header className="pillar-head">
        <p className="t-label">
          Match · {match.occasion} · {match.month}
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
          <LightBadge light={trust.light} label={trust.title} />
        </div>
      </header>

      {askTags && (
        <section className="mg-section mg-follow" aria-labelledby="mg-follow">
          <div className="sec-head mg-head">
            <p id="mg-follow" className="t-label">
              Make every number yours
            </p>
          </div>
          <p className="t-body">Tap yourself in a few moments of the match, so the next version of it follows you and nobody else.</p>
          <div className="row">
            <Link to="/follow" className="btn btn-cta">
              A few quick taps <span className="arrow">→</span>
            </Link>
          </div>
        </section>
      )}

      <section className="mg-section" aria-labelledby="mg-watch">
        <div className="sec-head mg-head">
          <p id="mg-watch" className="t-label">
            Watch
          </p>
        </div>
        <Reveal>
          <HighlightsCard data={data} view={view} watched={reelSeen} />
        </Reveal>
        <Reveal>
          <WatchShelf data={data} view={view} frames={frames} watched={watched} length={storyLength(seconds)} />
        </Reveal>
      </section>

      {groups.length > 0 && (
        <section className="mg-section" aria-labelledby="mg-moments">
          <div className="sec-head mg-head">
            <p id="mg-moments" className="t-label">
              Moments
            </p>
            <span className="t-small">{savedCount ? `${savedCount} saved` : "Tap one to watch it"}</span>
          </div>
          <MomentRow data={data} view={view} groups={groups} saved={saved.ids} onOpen={open} onSave={save} />
        </section>
      )}

      <section className="mg-section" aria-labelledby="mg-numbers">
        <div className="sec-head mg-head">
          <p id="mg-numbers" className="t-label">
            Your engine
          </p>
          <Link to="/how" className="btn-text sec-link">
            How sure are we? <span className="arrow">→</span>
          </Link>
        </div>
        <Reveal>
          <EngineCard data={data} view={view} frames={frames} />
        </Reveal>
        <details className="mg-more">
          <summary>
            <span className="mg-more-text">
              <span>All your numbers</span>
              <span className="mg-more-hint">Where you played, your pace mix, efforts, the ball</span>
            </span>
          </summary>
          <YourNumbers data={data} view={view} frames={frames} compare={compare} compareWhen={target?.when ?? null} unlock={unlock} onWatch={watch} showRead={false} />
        </details>
      </section>

      <div className="mg-next">
        <span className="mg-next-icon" aria-hidden="true" />
        <span>
          <strong>Your next match</strong>
          <span>Play at a Skillytics pitch and its story lands here.</span>
        </span>
      </div>
    </main>
  );
}
