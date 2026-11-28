import { type PointerEvent as ReactPointerEvent, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { BigNumber, Flaps, StoryCopy, Zones } from "../components/story/StoryCopy";
import { type StageHandle, StoryStage } from "../components/story/StoryStage";
import { useHistory } from "../data/history";
import { displayName, useIdentity } from "../data/identity";
import { useMatch, usePlayer } from "../data/match";
import { replayHref } from "../data/replay";
import { buildStory, frameIndex } from "../data/story";
import { buildScenes, sceneForFrame } from "../data/storyScenes";
import { useTraining } from "../data/training";
import { markWatched } from "../data/watched";
import { missionImage, saveImage } from "../lib/diagram";
import { useFrame, useReducedMotion } from "../lib/motion";
import { advance, back, createEngine, jump, stepEngine } from "../lib/storyEngine";
import { Link, useRouter } from "../router";

// Your match story, cut like a film: a plain slate, then the floodlights, then you. One pitch
// at night carries the whole story (components/story/StoryStage.tsx) and each scene arrives
// through its own camera move (lib/storyEngine.ts). Tap to move on, tap the left edge to go
// back, hold to pause. It ends where your next match begins.

const easeOutExpo = (t: number) => (t >= 1 ? 1 : 1 - 2 ** (-10 * t));

export function Story({ matchId }: { matchId: string }) {
  const data = useMatch();
  const view = usePlayer();
  const { claim } = useIdentity();
  const history = useHistory();
  const { navigate } = useRouter();
  const reduced = useReducedMotion();
  const frames = useMemo(() => (view ? buildStory(data, view) : []), [data, view]);
  const playedIndex = history.matches.findIndex((m) => m.id === data.bundle.match.id);
  const matchNo = playedIndex >= 0 ? playedIndex + 1 : Math.max(1, history.count);
  const scenes = useMemo(() => (view ? buildScenes(data, view, frames, { matchNo }) : []), [data, view, frames, matchNo]);
  const player = view?.report.key ?? null;
  const training = useTraining(data.bundle.match.id, view);

  // `?frame=4` opens the scene telling that frame; `&pause=1` is dev-only, for visual QA.
  const params = new URLSearchParams(window.location.search);
  const startScene = scenes.length ? sceneForFrame(scenes, frameIndex(params.get("frame"), frames.length)) : 0;
  const engine = useRef(createEngine(scenes.length ? scenes : [{ enter: "cut", beats: [{ dur: 1, hold: 1 }] }], startScene));
  const stage = useRef<StageHandle | null>(null);
  const hud = useRef<HTMLSpanElement>(null);
  const bars = useRef<HTMLDivElement>(null);
  const bigValue = useRef<HTMLSpanElement>(null);
  const column = useRef<HTMLDivElement>(null);
  const [cursor, setCursor] = useState({ scene: startScene, beat: 0, leaving: false });
  const [paused, setPaused] = useState(() => import.meta.env.DEV && params.get("pause") === "1");
  const [status, setStatus] = useState<string | null>(null);
  const press = useRef<{ x: number; held: boolean; timer?: number } | null>(null);
  const watchedRef = useRef(false);

  // a new set of scenes (another player, another match) starts the story again
  useEffect(() => {
    if (scenes.length) engine.current = createEngine(scenes, startScene);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [scenes]);

  useFrame(
    (dt) => {
      const e = engine.current;
      if (!scenes.length) return;
      stepEngine(e, scenes, paused ? 0 : dt, { auto: !paused, instant: reduced });
      const leaving = !!e.trans && !e.trans.switched;
      if (e.scene !== cursor.scene || e.beat !== cursor.beat || leaving !== cursor.leaving) setCursor({ scene: e.scene, beat: e.beat, leaving });
      if (!watchedRef.current && e.scene === scenes.length - 1) {
        watchedRef.current = true;
        markWatched(matchId, player);
      }
      stage.current?.draw(paused ? 0 : dt);
      // one bar per scene, filled through its beats
      const kids = bars.current?.children;
      if (kids) {
        const sc = scenes[e.scene];
        const within = (e.beat + (e.p[e.beat] ?? 0)) / sc.beats.length;
        for (let i = 0; i < kids.length; i++) (kids[i] as HTMLElement).style.setProperty("--p", String(i < e.scene ? 1 : i === e.scene ? within : 0));
      }
      // the number climbs while its beat builds
      const big = scenes[e.scene].beats[e.beat].big;
      const el = bigValue.current;
      if (big && !big.slam && el) {
        const v = big.value * easeOutExpo(Math.min(1, e.p[e.beat] ?? 0));
        el.textContent = big.decimals ? v.toFixed(big.decimals) : Math.round(v).toLocaleString("en-GB");
      }
    },
    scenes.length > 0,
  );

  const next = useCallback(() => {
    setStatus(null);
    advance(engine.current, scenes);
  }, [scenes]);
  const prev = useCallback(() => {
    setStatus(null);
    back(engine.current, scenes);
  }, [scenes]);
  const close = useCallback(() => navigate("/"), [navigate]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "ArrowRight") next();
      else if (e.key === "ArrowLeft") prev();
      else if (e.key === "Escape") close();
      else if (e.key === " ") {
        e.preventDefault();
        setPaused((p) => !p);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [next, prev, close]);

  if (!view || matchId !== data.bundle.match.id || !scenes.length) {
    return (
      <main className="cs">
        <p className="t-small cs-missing">We couldn't find that story.</p>
      </main>
    );
  }

  const scene = scenes[Math.min(cursor.scene, scenes.length - 1)];
  const beat = scene.beats[Math.min(cursor.beat, scene.beats.length - 1)];
  const frame = frames[scene.frame];
  const name = displayName(claim);
  const nextSession = training.training.findIndex((session) => !training.isDone(session.id));
  const promise = frames.find((f) => f.kind === "promise");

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
    if (p.x < 0.28) prev();
    else next();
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
    if (!promise) return;
    setStatus("Making your card…");
    const blob = await missionImage(
      { field: data.bundle.match.field, edge: view.edge, avg: view.analysis.avg, overlay: promise.overlay },
      view.edge.mission,
      view.edge.missionNote,
      data.bundle.match.title,
    );
    setStatus(await saveImage(blob, `skillytics-mission-${data.bundle.match.id}.png`, "My next match mission"));
  };

  const watchAgain = () => {
    watchedRef.current = true;
    jump(engine.current, scenes, 0);
    setCursor({ scene: 0, beat: 0, leaving: false });
  };

  return (
    <main className="cs" data-scene={scene.id}>
      <StoryStage data={data} view={view} scenes={scenes} engine={engine} hud={hud} words={column} handle={stage} reduced={reduced} matchNo={matchNo} />

      <div className="cs-top">
        <div ref={bars} className="cs-bars" aria-hidden="true">
          {scenes.map((s) => (
            <i key={s.id} />
          ))}
        </div>
        <div className="cs-meta">
          <span className="cs-title">
            {name === "you" ? "Your" : `${name}'s`} {data.bundle.match.title} story
          </span>
          <span className="cs-controls">
            <button type="button" className="cs-icon" onClick={() => setPaused((p) => !p)} aria-label={paused ? "Play story" : "Pause story"}>
              {paused ? "▶" : "❙❙"}
            </button>
            <button type="button" className="cs-icon" onClick={close} aria-label="Close story">
              ×
            </button>
          </span>
        </div>
        <span ref={hud} className="cs-hud" aria-hidden="true" />
      </div>

      <div
        className="cs-tap"
        role="region"
        aria-roledescription="story"
        aria-label={`${data.bundle.match.title}: your match story. ${scene.label}`}
        onPointerDown={onDown}
        onPointerUp={onUp}
        onPointerCancel={onCancel}
        onPointerLeave={onCancel}
      >
        <div key={cursor.scene} ref={column} className="cs-column">
          {beat.flaps && <Flaps key={`f${cursor.scene}`} flaps={beat.flaps} reduced={reduced} />}
          {beat.big && <BigNumber key={`b${cursor.scene}:${cursor.beat}`} big={beat.big} valueRef={bigValue} />}
          <StoryCopy scene={scene} beat={cursor.beat} leaving={cursor.leaving} />
          {beat.zones && <Zones zones={beat.zones} />}

          {beat.cta && (
            <div className={`cs-cta${cursor.leaving ? " is-leaving" : ""}`}>
              {beat.cta === "show-me" && frame && (
                <Link to={replayHref(data.bundle.match.id, { windows: frame.clips, label: frame.short })} className="btn btn-light">
                  <span className="play-glyph" aria-hidden="true" />
                  Show me
                </Link>
              )}
              {beat.cta === "edge" &&
                (view.edge.id === "help-cameras" ? (
                  <Link to="/follow" className="btn btn-light">
                    A few quick taps <span className="arrow">→</span>
                  </Link>
                ) : (
                  view.edge.evidence.length > 0 && (
                    <Link to={replayHref(data.bundle.match.id, { edge: true })} className="btn btn-light">
                      <span className="play-glyph" aria-hidden="true" />
                      Show me what you mean
                    </Link>
                  )
                ))}
              {beat.cta === "train" && (
                <button type="button" className="btn btn-light" onClick={() => navigate("/train")}>
                  {nextSession >= 0 ? `Start session ${nextSession + 1}` : "Open your plan"} <span className="arrow">→</span>
                </button>
              )}
              {beat.cta === "mission" && (
                <button type="button" className="btn btn-ghost" onClick={saveMission}>
                  Save mission card
                </button>
              )}
              {beat.cta === "end" && (
                <>
                  <button type="button" className="btn btn-cta" onClick={() => navigate("/")}>
                    Back to today <span className="arrow">→</span>
                  </button>
                  <button type="button" className="btn btn-ghost" onClick={() => navigate(`/film/${data.bundle.match.id}`)}>
                    Make your match film
                  </button>
                  <button type="button" className="btn btn-ghost" onClick={() => navigate(`/game/${data.bundle.match.id}`)}>
                    Go deeper
                  </button>
                  <button type="button" className="btn-text" onClick={watchAgain}>
                    Watch again
                  </button>
                </>
              )}
            </div>
          )}
          {status && (
            <p className="t-small cs-status" role="status">
              {status}
            </p>
          )}
        </div>
        {paused && <span className="cs-paused">Paused</span>}
      </div>

      <button type="button" className="cs-arrow cs-arrow--prev" onClick={prev} aria-label="Back">
        ‹
      </button>
      <button type="button" className="cs-arrow cs-arrow--next" onClick={next} aria-label="Next">
        ›
      </button>
    </main>
  );
}
