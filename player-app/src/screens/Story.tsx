import { type PointerEvent as ReactPointerEvent, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { LightBadge } from "../components/LightBadge";
import { StoryDiagram } from "../components/story/StoryDiagram";
import { ClipVisual, EndVisual, OpenVisual, WeekVisual } from "../components/story/Visuals";
import { displayName, useIdentity } from "../data/identity";
import { useMatch, usePlayer } from "../data/match";
import type { PlayerView } from "../data/match";
import { useTraining } from "../data/training";
import { type Frame, buildStory, frameIndex } from "../data/story";
import type { MatchData } from "../data/types";
import { markWatched } from "../data/watched";
import { missionImage, saveImage } from "../lib/diagram";
import { useFrame, useReducedMotion } from "../lib/motion";
import { Link, useRouter } from "../router";
import { replayHref } from "../data/replay";

function FrameVisual({
  frame,
  data,
  view,
  done,
  days,
  matchDay,
  onClip,
}: {
  frame: Frame;
  data: MatchData;
  view: PlayerView;
  done: Record<string, string>;
  days: Record<string, string>;
  matchDay: string | null;
  onClip: (watching: boolean) => void;
}) {
  const [watching, setWatching] = useState(false);
  const toggle = (next: boolean) => {
    setWatching(next);
    onClip(next);
  };
  const partner = view.context.partner && view.context.partner.share >= 0.4 ? data.bundle.players.find((p) => p.key === view.context.partner?.key) : null;
  const partnerPhoto = partner?.moments[1] ?? partner?.moments[0];
  switch (frame.kind) {
    case "open":
      return <OpenVisual data={data} view={view} />;
    case "week":
      return <WeekVisual sessions={view.edge.sessions} mission={view.edge.cue.join(" ")} done={done} days={days} matchDay={matchDay} />;
    case "end":
      return <EndVisual data={data} view={view} />;
    case "moment":
    case "pattern":
      return (
        <div className="sv-stack">
          {watching ? (
            <ClipVisual
              data={data}
              view={view}
              clips={frame.clips}
              speed={frame.clipSpeed}
              overlay={frame.kind === "moment" ? { kind: "window", span: frame.clips[0] } : frame.overlay}
            />
          ) : (
            <StoryDiagram frame={frame} data={data} view={view} live />
          )}
          <span className="sv-actions">
            <button type="button" className="btn-text sv-watch" onClick={() => toggle(!watching)}>
              {watching ? "Back to the picture" : frame.clips.length > 1 ? `Watch the ${frame.clips.length} clips` : "Watch the clip"}
              <span className="arrow"> →</span>
            </button>
            <Link to={replayHref(data.bundle.match.id, { windows: frame.clips, label: frame.short })} className="btn btn-light btn-sm sv-footage">
              <span className="play-glyph" aria-hidden="true" />
              Show me
            </Link>
          </span>
        </div>
      );
    case "where":
      return (
        <div className="sv-stack">
          <StoryDiagram frame={frame} data={data} view={view} live />
          {partnerPhoto && (
            <div className="sv-partner">
              <img src={`${data.base}${partnerPhoto.src}`} alt="Your nearest teammate for most of the match" width={40} height={50} />
              <span className="t-small">Your nearest teammate</span>
            </div>
          )}
        </div>
      );
    default:
      return <StoryDiagram frame={frame} data={data} view={view} live />;
  }
}

export function Story({ matchId }: { matchId: string }) {
  const data = useMatch();
  const view = usePlayer();
  const { claim } = useIdentity();
  const { navigate } = useRouter();
  const reduced = useReducedMotion();
  const frames = useMemo(() => (view ? buildStory(data, view) : []), [data, view]);
  const player = view?.report.key ?? null;
  const training = useTraining(data.bundle.match.id, view);
  // `?frame=4` opens a given frame (the story cards link to it); `&pause=1` is dev-only, for visual QA.
  const params = new URLSearchParams(window.location.search);
  const [requested, setIndex] = useState(() => frameIndex(params.get("frame"), frames.length));
  const [paused, setPaused] = useState(() => import.meta.env.DEV && params.get("pause") === "1");
  const [status, setStatus] = useState<string | null>(null);
  const elapsed = useRef(0);
  const bars = useRef<HTMLDivElement>(null);
  const press = useRef<{ x: number; held: boolean; timer?: number } | null>(null);
  const last = frames.length - 1;
  const index = Math.max(0, Math.min(requested, last));

  const go = useCallback(
    (next: number) => {
      const target = Math.max(0, Math.min(last, next));
      elapsed.current = 0;
      setStatus(null);
      setIndex(target);
      if (target === last) markWatched(matchId, player);
    },
    [last, matchId, player],
  );

  const close = useCallback(() => navigate("/"), [navigate]);

  useFrame(
    (dt) => {
      const frame = frames[index];
      if (!frame || paused || reduced || !Number.isFinite(frame.duration)) return;
      elapsed.current += dt;
      const p = Math.min(1, elapsed.current / frame.duration);
      (bars.current?.children[index] as HTMLElement | undefined)?.style.setProperty("--p", String(p));
      if (p >= 1) go(index + 1);
    },
    frames.length > 0,
  );

  // Bars are filled imperatively while a frame plays; settle them whenever the frame changes.
  useEffect(() => {
    Array.from(bars.current?.children ?? []).forEach((bar, i) =>
      (bar as HTMLElement).style.setProperty("--p", String(i < index || (i === index && reduced) ? 1 : 0)),
    );
  }, [index, reduced]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "ArrowRight") go(index + 1);
      else if (e.key === "ArrowLeft") go(index - 1);
      else if (e.key === "Escape") close();
      else if (e.key === " ") {
        e.preventDefault();
        setPaused((p) => !p);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [index, go, close]);

  if (!view || matchId !== data.bundle.match.id) {
    return (
      <main className="story-screen">
        <p className="t-small">We couldn't find that story.</p>
      </main>
    );
  }

  const frame = frames[index];
  const onDown = (e: ReactPointerEvent<HTMLDivElement>) => {
    if ((e.target as HTMLElement).closest("button, a, input")) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const entry: { x: number; held: boolean; timer?: number } = { x: (e.clientX - rect.left) / rect.width, held: false };
    entry.timer = window.setTimeout(() => {
      entry.held = true;
      setPaused(true);
    }, 230);
    press.current = entry;
  };
  const onUp = () => {
    const p = press.current;
    press.current = null;
    if (!p) return;
    window.clearTimeout(p.timer);
    if (p.held) {
      setPaused(false);
      return;
    }
    if (p.x < 0.3) go(index - 1);
    else go(index + 1);
  };
  const onCancel = () => {
    const p = press.current;
    press.current = null;
    if (p) {
      window.clearTimeout(p.timer);
      if (p.held) setPaused(false);
    }
  };

  const saveMission = async () => {
    setStatus("Making your card…");
    const blob = await missionImage(
      { field: data.bundle.match.field, edge: view.edge, avg: view.analysis.avg, overlay: frame.overlay },
      view.edge.mission,
      view.edge.missionNote,
      data.bundle.match.title,
    );
    setStatus(await saveImage(blob, `skillytics-mission-${data.bundle.match.id}.png`, "My next match mission"));
  };

  const name = displayName(claim);
  const nextSession = training.training.findIndex((session) => !training.isDone(session.id));

  return (
    <main className="story-screen">
      <button type="button" className="story-arrow story-arrow--prev" onClick={() => go(index - 1)} disabled={index === 0} aria-label="Previous frame">
        ‹
      </button>
      <div className="story-shell" role="region" aria-roledescription="story" aria-label={`${data.bundle.match.title}: your match story`}>
        <div className="story-top">
          <div ref={bars} className="story-bars" aria-hidden="true">
            {frames.map((f, i) => (
              <i key={f.kind + i} />
            ))}
          </div>
          <div className="story-meta">
            <span className="t-small">
              {name === "you" ? "Your" : `${name}'s`} {data.bundle.match.title} story
            </span>
            <span className="row story-controls">
              <button type="button" className="story-icon" onClick={() => setPaused((p) => !p)} aria-label={paused ? "Play story" : "Pause story"}>
                {paused ? "▶" : "❙❙"}
              </button>
              <button type="button" className="story-icon" onClick={close} aria-label="Close story">
                ×
              </button>
            </span>
          </div>
        </div>

        <div className="sp-stage" onPointerDown={onDown} onPointerUp={onUp} onPointerCancel={onCancel} onPointerLeave={onCancel}>
          <section key={index} className={`sf sf--${frame.kind}`} aria-live="polite">
            {frame.label && <p className="sf-label">{frame.label}</p>}
            <h1 className="sf-lead">
              {frame.lead} <em>{frame.lit}</em>
            </h1>
            <div className="sf-visual">
              <FrameVisual frame={frame} data={data} view={view} done={training.progress.done} days={training.plan.days} matchDay={training.match} onClip={(watching) => setPaused(watching)} />
            </div>
            {frame.sub && <p className="sf-sub">{frame.sub}</p>}
            <div className="sf-foot">
              {frame.light ? <LightBadge light={frame.light} label={frame.lightLabel} /> : frame.lightLabel ? <span className="sf-tag">{frame.lightLabel}</span> : <span />}
              {frame.kind === "week" && (
                <button type="button" className="btn btn-light" onClick={() => navigate("/train")}>
                  {nextSession >= 0 ? `Start session ${nextSession + 1}` : "Open your plan"} <span className="arrow">→</span>
                </button>
              )}
              {frame.kind === "edge" && view.edge.evidence.length > 0 && (
                <Link to={replayHref(data.bundle.match.id, { edge: true })} className="btn btn-light sv-footage">
                  <span className="play-glyph" aria-hidden="true" />
                  Show me what you mean
                </Link>
              )}
              {frame.kind === "promise" && (
                <button type="button" className="btn btn-ghost" onClick={saveMission}>
                  Save mission card
                </button>
              )}
            </div>
            {status && (
              <p className="t-small sf-status" role="status">
                {status}
              </p>
            )}
            {frame.kind === "end" && (
              <div className="sf-end">
                <button type="button" className="btn btn-light" onClick={() => navigate("/")}>
                  Back to today <span className="arrow">→</span>
                </button>
                <button type="button" className="btn btn-ghost" onClick={() => navigate(`/film/${data.bundle.match.id}`)}>
                  Make your match film
                </button>
                <button type="button" className="btn btn-ghost" onClick={() => navigate(`/game/${data.bundle.match.id}`)}>
                  Go deeper into the match
                </button>
                <button type="button" className="btn-text" onClick={() => go(0)}>
                  Watch again
                </button>
              </div>
            )}
          </section>
          {paused && <span className="story-paused t-burn">Paused</span>}
        </div>
      </div>
      <button type="button" className="story-arrow story-arrow--next" onClick={() => go(index + 1)} disabled={index === last} aria-label="Next frame">
        ›
      </button>
    </main>
  );
}
