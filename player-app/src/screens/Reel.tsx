import { type PointerEvent as ReactPointerEvent, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { displayName, useIdentity } from "../data/identity";
import { useMatch, usePlayer } from "../data/match";
import { allMoments } from "../data/moments";
import { type ReelItem, reelItems, reelLength } from "../data/reel";
import { type Cam, CAMS, type Footage, loadFootage, replayHref } from "../data/replay";
import { useSavedMoments } from "../data/saved";
import { formatClock } from "../data/trust";
import { markReelWatched } from "../data/watched";
import { prepare, useElementSize } from "../lib/canvas";
import { type ShotPlan, type Zoom, planShot, shotAt } from "../lib/followcam";
import { useFrame, useReducedMotion } from "../lib/motion";
import { useRouter } from "../router";

// Your highlights: your moments in the real footage, with a camera that follows you. Tap for
// the next one, tap the left edge to go back, hold to pause, keep the ones you like. The
// footage never leaves the app (it is real players, some of them under 18).

type Phase = "loading" | "playing" | "paused" | "done";

const ZOOM_KEY = "skillytics.reel.zoom";
const readZoom = (): Zoom => {
  try {
    return window.localStorage.getItem(ZOOM_KEY) === "wide" ? "wide" : "follow";
  } catch {
    return "follow";
  }
};
const writeZoom = (zoom: Zoom) => {
  try {
    window.localStorage.setItem(ZOOM_KEY, zoom);
  } catch {
    // remembered for this visit only
  }
};

/** Seconds a highlight waits on a camera that hasn't arrived before moving on anyway. */
const SEEK_TIMEOUT_MS = 4000;

function waitFor(v: HTMLVideoElement, event: "seeked" | "loadeddata"): Promise<void> {
  return new Promise((resolve) => {
    const done = () => {
      window.clearTimeout(timer);
      resolve();
    };
    const timer = window.setTimeout(done, SEEK_TIMEOUT_MS);
    v.addEventListener(event, done, { once: true });
  });
}

/** Both cameras at second t with a frame to show. Seeking to where a video already is fires no "seeked", so skip it. */
async function seekAll(videos: HTMLVideoElement[], t: number): Promise<void> {
  await Promise.all(videos.map((v) => (v.readyState >= 2 ? Promise.resolve() : waitFor(v, "loadeddata"))));
  await Promise.all(
    videos.map((v) => {
      if (Math.abs(v.currentTime - t) < 0.05) return Promise.resolve();
      const done = waitFor(v, "seeked");
      v.currentTime = t;
      return done;
    }),
  );
}

/** The lime mark over your head: you, in every shot. */
function drawMark(ctx: CanvasRenderingContext2D, x: number, y: number, alpha: number) {
  if (alpha <= 0.01) return;
  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.shadowColor = "rgba(215, 255, 83, 0.75)";
  ctx.shadowBlur = 12;
  ctx.fillStyle = "#d7ff53";
  ctx.beginPath();
  ctx.moveTo(x - 7, y - 11);
  ctx.lineTo(x + 7, y - 11);
  ctx.lineTo(x, y - 2);
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

export function Reel({ matchId }: { matchId: string }) {
  const data = useMatch();
  const view = usePlayer();
  const { claim } = useIdentity();
  const { navigate } = useRouter();
  const reduced = useReducedMotion();
  const duration = data.bundle.match.duration_s;
  const name = displayName(claim);
  const saved = useSavedMoments(data.bundle.match.id, view?.report.key);

  const [footage, setFootage] = useState<Footage | null | undefined>(undefined);
  const [index, setIndex] = useState(0);
  const [phase, setPhase] = useState<Phase>("loading");
  const [zoom, setZoom] = useState<Zoom>(readZoom);
  const [lost, setLost] = useState(false);
  const [intro, setIntro] = useState(true);
  const [nonce, setNonce] = useState(0);

  const stage = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const bars = useRef<HTMLDivElement>(null);
  const videos = useRef<Record<Cam, HTMLVideoElement | null>>({ left: null, right: null });
  const activeCam = useRef<Cam>("right");
  const missing = useRef(0);
  const mark = useRef(0);
  const paused = useRef(false);
  /** the highlight that has already moved us on, so a few more frames past its end don't skip the next one */
  const ended = useRef<string | null>(null);
  const press = useRef<{ x: number; held: boolean; timer?: number } | null>(null);
  const size = useElementSize(stage);

  const moments = useMemo(() => (view ? allMoments(data, view) : []), [data, view]);
  const items = useMemo<ReelItem[]>(() => (footage ? reelItems(moments, footage, duration) : []), [moments, footage, duration]);
  const item = items[index] ?? null;
  const aspect = size.w > 0 && size.h > 0 ? size.w / size.h : 9 / 16;
  const plan = useMemo<ShotPlan | null>(() => (footage && item ? planShot(footage, item.start, item.end, aspect, zoom) : null), [footage, item, aspect, zoom]);
  const planRef = useRef(plan);
  planRef.current = plan;
  const itemRef = useRef(item);
  itemRef.current = item;

  useEffect(() => {
    if (!view) return;
    let alive = true;
    loadFootage(data.base, view.report.key).then((f) => alive && setFootage(f));
    return () => {
      alive = false;
    };
  }, [data.base, view]);

  // `?m=<moment>` opens straight onto that moment (from a moment card or one you kept), no intro.
  // A moment the highlights left out (the cameras barely had you) opens in the replay instead.
  const [startAt] = useState(() => new URLSearchParams(window.location.search).get("m"));
  const started = useRef(false);
  useEffect(() => {
    if (started.current || !footage || !items.length) return;
    started.current = true;
    if (!startAt) return;
    const i = items.findIndex((it) => it.moment.id === startAt);
    if (i >= 0) setIndex(i);
    else if (moments.some((m) => m.id === startAt)) navigate(replayHref(data.bundle.match.id, { moments: [startAt] }), { replace: true });
  }, [footage, items, startAt, moments, navigate, data.bundle.match.id]);

  useEffect(() => {
    if (startAt) {
      setIntro(false);
      return;
    }
    const t = window.setTimeout(() => setIntro(false), reduced ? 900 : 2200);
    return () => window.clearTimeout(t);
  }, [reduced, startAt]);

  const all = () => CAMS.map((c) => videos.current[c]).filter((v): v is HTMLVideoElement => !!v);

  const pauseAll = useCallback(() => {
    for (const v of CAMS.map((c) => videos.current[c])) v?.pause();
  }, []);

  // A highlight: both cameras to a little before it, then play it through.
  useEffect(() => {
    if (!footage || !item || phase === "done") return;
    let alive = true;
    setPhase(paused.current ? "paused" : "loading");
    ended.current = null;
    missing.current = 0;
    setLost(false);
    if (plan) activeCam.current = plan.cam[0];
    seekAll(all(), item.start).then(() => {
      if (!alive) return;
      if (paused.current) {
        setPhase("paused");
        return;
      }
      for (const v of all()) v.play().catch(() => {});
      setPhase("playing");
    });
    return () => {
      alive = false;
    };
    // a new highlight (or the same one again) is what restarts this; zoom only re-plans the shot
  }, [footage, item, nonce]); // eslint-disable-line react-hooks/exhaustive-deps

  const finish = useCallback(() => {
    pauseAll();
    setPhase("done");
    markReelWatched(data.bundle.match.id, view?.report.key);
  }, [pauseAll, data.bundle.match.id, view]);

  const next = useCallback(() => {
    if (phase === "done") return;
    if (index < items.length - 1) setIndex((i) => i + 1);
    else finish();
  }, [phase, index, items.length, finish]);

  const prev = useCallback(() => {
    if (phase === "done") {
      setPhase("loading");
      setIndex(Math.max(0, items.length - 1));
      setNonce((n) => n + 1);
      return;
    }
    if (index > 0) setIndex((i) => i - 1);
    else setNonce((n) => n + 1);
  }, [phase, index, items.length]);

  const setPaused = useCallback(
    (on: boolean) => {
      paused.current = on;
      if (on) {
        pauseAll();
        setPhase((p) => (p === "playing" ? "paused" : p));
      } else {
        setPhase((p) => {
          if (p !== "paused") return p;
          for (const v of all()) v.play().catch(() => {});
          return "playing";
        });
      }
    },
    [pauseAll],
  );

  const close = useCallback(() => {
    pauseAll();
    navigate("/match");
  }, [navigate, pauseAll]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "ArrowRight") next();
      else if (e.key === "ArrowLeft") prev();
      else if (e.key === " ") {
        e.preventDefault();
        setPaused(!paused.current);
      } else if (e.key === "Escape") close();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [next, prev, close, setPaused]);

  const toggleZoom = () => {
    const z: Zoom = zoom === "wide" ? "follow" : "wide";
    writeZoom(z);
    setZoom(z);
  };

  useFrame(
    (dt) => {
      const p = planRef.current;
      const it = itemRef.current;
      const el = canvas.current;
      if (!p || !it || !footage || !el || size.w === 0) return;
      const clock = videos.current[activeCam.current] ?? all()[0];
      if (!clock) return;
      const t = clock.currentTime;
      const shot = shotAt(p, footage, t);
      if (shot.cam !== activeCam.current) activeCam.current = shot.cam;
      // the other camera keeps step, so a cut lands on the same instant
      for (const c of CAMS) {
        const o = videos.current[c];
        if (o && o !== clock && !o.seeking && !clock.paused && Math.abs(o.currentTime - t) > 0.25) o.currentTime = t;
      }
      const src = videos.current[shot.cam];
      const ctx = prepare(el, size);
      if (ctx && src && src.readyState >= 2 && src.videoWidth > 0) {
        const sx = src.videoWidth / footage.frame[0];
        const sy = src.videoHeight / footage.frame[1];
        const { crop } = shot;
        ctx.drawImage(src, crop.x * sx, crop.y * sy, crop.w * sx, crop.h * sy, 0, 0, size.w, size.h);
        mark.current = shot.box ? Math.min(1, mark.current + dt * 5) : Math.max(0, mark.current - dt * 3);
        if (shot.box) {
          const bx = (((shot.box[0] + shot.box[2]) / 2 - crop.x) / crop.w) * size.w;
          const by = ((shot.box[1] - crop.y) / crop.h) * size.h;
          drawMark(ctx, bx, by, mark.current);
        }
      }
      missing.current = shot.box ? 0 : missing.current + dt;
      const isLost = missing.current > 0.6;
      setLost((was) => (was === isLost ? was : isLost));
      // the bar for this highlight fills as it plays
      const bar = bars.current?.children[index] as HTMLElement | undefined;
      bar?.style.setProperty("--p", String(Math.max(0, Math.min(1, (t - it.start) / (it.end - it.start)))));
      if (phase === "playing" && t >= it.end && ended.current !== it.moment.id) {
        ended.current = it.moment.id;
        next();
      }
    },
    phase === "playing" || phase === "paused" || phase === "loading",
  );

  // bars before this highlight are full, after it empty
  useEffect(() => {
    const el = bars.current;
    if (!el) return;
    Array.from(el.children).forEach((c, i) => {
      if (i !== index) (c as HTMLElement).style.setProperty("--p", i < index || phase === "done" ? "1" : "0");
    });
  }, [index, items.length, phase]);

  const onDown = (e: ReactPointerEvent<HTMLDivElement>) => {
    if ((e.target as HTMLElement).closest("button, a")) return;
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
    if (!p) return;
    window.clearTimeout(p.timer);
    if (p.held) setPaused(false);
  };

  const title = `${name === "you" ? "Your" : `${name}'s`} highlights · ${data.bundle.match.title}`;

  if (!view || matchId !== data.bundle.match.id) {
    return (
      <main className="rl">
        <p className="rl-empty t-small">We couldn't find those highlights.</p>
      </main>
    );
  }

  if (footage === null || (footage && items.length === 0)) {
    return (
      <main className="rl">
        <div className="rl-empty">
          <p className="rl-empty-title">{footage === null ? "The footage for this match isn't here yet." : "We couldn't find enough of you in the footage."}</p>
          <p className="t-small">{footage === null ? "Your story and replay still show where you went." : "Tap yourself in a few moments and the next version of this match follows you."}</p>
          <div className="row">
            {footage === null ? (
              <button type="button" className="btn btn-cta" onClick={() => navigate(`/story/${data.bundle.match.id}`)}>
                Watch your story
              </button>
            ) : (
              <button type="button" className="btn btn-cta" onClick={() => navigate("/follow")}>
                A few quick taps
              </button>
            )}
            <button type="button" className="btn btn-ghost" onClick={close}>
              Back
            </button>
          </div>
        </div>
      </main>
    );
  }

  const kept = item ? saved.ids.includes(item.moment.id) : false;
  const keptCount = items.filter((i) => saved.ids.includes(i.moment.id)).length;

  return (
    <main className="rl" data-phase={phase}>
      <div ref={stage} className="rl-stage">
        <canvas ref={canvas} className="rl-canvas" aria-hidden="true" />
        {footage &&
          CAMS.map((c) => (
            <video
              key={c}
              ref={(el) => {
                videos.current[c] = el;
              }}
              className="rl-video"
              src={footage.src[c]}
              muted
              playsInline
              preload="auto"
              aria-hidden="true"
            />
          ))}
      </div>

      <div className="rl-shade" aria-hidden="true" />

      <div className="rl-top">
        <div ref={bars} className="cs-bars" aria-hidden="true">
          {items.map((i) => (
            <i key={i.moment.id} />
          ))}
        </div>
        <div className="cs-meta">
          <span className="cs-title">{title}</span>
          <span className="cs-controls">
            {phase !== "done" && (
              <>
                <button type="button" className="cs-icon rl-zoom" onClick={toggleZoom} aria-label={zoom === "wide" ? "Follow closer" : "Show wider"}>
                  {zoom === "wide" ? "Closer" : "Wider"}
                </button>
                <button type="button" className="cs-icon" onClick={() => setPaused(phase !== "paused")} aria-label={phase === "paused" ? "Play" : "Pause"}>
                  {phase === "paused" ? "▶" : "❙❙"}
                </button>
              </>
            )}
            <button type="button" className="cs-icon" onClick={close} aria-label="Close highlights">
              ×
            </button>
          </span>
        </div>
      </div>

      <div
        className="rl-tap"
        role="region"
        aria-roledescription="highlights"
        aria-label={item ? `${item.moment.title}, ${formatClock(item.moment.at)}` : title}
        onPointerDown={onDown}
        onPointerUp={onUp}
        onPointerCancel={onCancel}
        onPointerLeave={onCancel}
      >
        {intro && items.length > 0 && phase !== "done" && (
          <div className="rl-intro" aria-hidden="true">
            <span className="rl-kicker">Following you</span>
            <strong>Your highlights</strong>
            <span>{reelLength(items)}</span>
          </div>
        )}

        {item && phase !== "done" && !(intro && index === 0) && (
          <div key={item.moment.id} className="rl-caption" aria-live="polite">
            <span className="rl-kicker">
              {index + 1} of {items.length} · {formatClock(item.moment.at)}
              {lost ? " · the cameras lost you here" : ""}
            </span>
            <strong className="rl-title">{item.moment.title}</strong>
            <span className="rl-detail">{item.moment.detail}</span>
            <div className="rl-actions">
              <button type="button" className={`rl-keep ${kept ? "is-kept" : ""}`} onClick={() => saved.toggle(item.moment.id)} aria-pressed={kept}>
                <svg viewBox="0 0 16 16" aria-hidden="true">
                  <path d="M4 2.6h8v11l-4-2.8-4 2.8z" />
                </svg>
                {kept ? "Kept" : "Keep"}
              </button>
              <button type="button" className="rl-more" onClick={() => navigate(replayHref(data.bundle.match.id, { t: item.moment.at }))}>
                See it all around
              </button>
            </div>
          </div>
        )}

        {phase === "loading" && !intro && <span className="rl-loading" aria-hidden="true" />}

        {phase === "done" && (
          <div className="rl-end">
            <span className="rl-kicker">{reelLength(items)}</span>
            <strong className="rl-title">That's your match{name === "you" ? "" : `, ${name}`}.</strong>
            <span className="rl-detail">{keptCount ? `You kept ${keptCount}. They wait for you in You.` : "Keep the ones you like: they collect, match after match."}</span>
            <div className="row">
              <button
                type="button"
                className="btn btn-cta"
                onClick={() => {
                  paused.current = false;
                  setIndex(0);
                  setPhase("loading");
                  setNonce((n) => n + 1);
                }}
              >
                Watch again
              </button>
              <button type="button" className="btn btn-ghost" onClick={close}>
                Back to your match
              </button>
            </div>
          </div>
        )}
      </div>
    </main>
  );
}
