import { type MouseEvent, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { PitchCanvas, type PitchHandle } from "../components/PitchCanvas";
import { LaneScrubber, Timeline } from "../components/game/Timeline";
import { displayName, useIdentity } from "../data/identity";
import { useMatch, usePlayer } from "../data/match";
import { type KeyMoment, captionAt, keyMoments } from "../data/moments";
import { type Cam, CAMS, type Footage, boxAt, loadFootage } from "../data/replay";
import { formatClock } from "../data/trust";
import { prepare, useElementSize } from "../lib/canvas";
import { follow, useFrame, useMediaQuery } from "../lib/motion";
import { fitPitch } from "../lib/pitch";
import { useRouter } from "../router";

// The Living Replay: the real footage and the pitch on one clock. The light finds you in
// the footage, your trail draws on the pitch, and the lanes underneath let you walk back
// through the match. Every "Show me" in the app lands here.

interface Clip {
  start: number;
  end: number;
  title: string;
}

const PITCH_PAD = 14;

/** `?m=id`, `?ms=id,id`, `?w=1.1-3.6,49.7-53.7&label=…` or `?t=48`. */
function readRequest(moments: KeyMoment[], duration: number): { clips: Clip[]; t: number | null } {
  const params = new URLSearchParams(window.location.search);
  const ids = (params.get("ms") ?? params.get("m") ?? "").split(",").filter(Boolean);
  const byId = ids.map((id) => moments.find((m) => m.id === id)).filter((m): m is KeyMoment => !!m);
  if (byId.length) return { clips: byId.map((m) => ({ start: m.start, end: m.end, title: m.title })), t: null };
  const label = params.get("label") ?? "";
  const windows = (params.get("w") ?? "")
    .split(",")
    .map((w) => w.split("-").map(Number))
    .filter(([a, b]) => Number.isFinite(a) && Number.isFinite(b) && b > a && a >= 0 && a < duration)
    .map(([start, end]) => ({ start, end: Math.min(duration, end), title: label }));
  if (windows.length) return { clips: windows, t: null };
  const t = Number(params.get("t"));
  return { clips: [], t: Number.isFinite(t) && params.has("t") ? Math.max(0, Math.min(duration, t)) : null };
}

export function Replay({ matchId }: { matchId: string }) {
  const data = useMatch();
  const view = usePlayer();
  const { claim } = useIdentity();
  const { navigate } = useRouter();
  const duration = data.bundle.match.duration_s;
  const moments = useMemo(() => (view ? keyMoments(data, view) : []), [data, view]);
  const firstSeen = useMemo(() => {
    const i = view ? view.track.x.findIndex((x) => Number.isFinite(x)) : -1;
    return i < 0 ? 0 : i / data.hz + 0.5;
  }, [view, data.hz]);
  const [request] = useState(() => readRequest(moments, duration));
  const [footage, setFootage] = useState<Footage | null | undefined>(undefined);
  const [mode, setMode] = useState<"auto" | Cam>("auto");
  const [active, setActive] = useState<Cam>("right");
  const [big, setBig] = useState<"footage" | "pitch">("footage");
  const [t, setT] = useState(request.t ?? firstSeen);
  const [playing, setPlaying] = useState(false);
  const [rate, setRate] = useState<1 | 0.5>(1);
  const [ready, setReady] = useState(0);
  const [lost, setLost] = useState(false);
  const [clips, setClips] = useState<{ list: Clip[]; index: number; nonce: number } | null>(request.clips.length ? { list: request.clips, index: 0, nonce: 1 } : null);
  const [finished, setFinished] = useState(false);

  const videos = useRef<Record<Cam, HTMLVideoElement | null>>({ left: null, right: null });
  const overlay = useRef<HTMLCanvasElement>(null);
  const stage = useRef<HTMLDivElement>(null);
  const pitchWrap = useRef<HTMLDivElement>(null);
  const pitch = useRef<PitchHandle>(null);
  const activeRef = useRef<Cam>("right");
  const tRef = useRef(t);
  const stopAt = useRef<number | null>(null);
  const scrubbing = useRef(false);
  const lastSet = useRef(0);
  const smooth = useRef<{ box: number[] | null; cam: Cam | null; alpha: number; missing: number }>({ box: null, cam: null, alpha: 0, missing: 0 });
  const size = useElementSize(stage);
  // Phones have the height to show both at once; wider screens use a broadcast-style inset.
  const stacked = useMediaQuery("(max-width: 700px)");
  const name = displayName(claim);

  useEffect(() => {
    if (!view) return;
    let alive = true;
    loadFootage(data.base, view.report.key).then((f) => {
      if (!alive) return;
      setFootage(f);
      if (f) {
        const first = f.auto[Math.min(f.n - 1, Math.floor((request.t ?? firstSeen) * f.hz))] ?? f.auto.find(Boolean) ?? "right";
        activeRef.current = first;
        setActive(first);
      }
    });
    return () => {
      alive = false;
    };
  }, [data.base, view, request.t, firstSeen]);

  const all = () => CAMS.map((c) => videos.current[c]).filter((v): v is HTMLVideoElement => !!v);

  const seekAll = useCallback((time: number) => {
    const clamped = Math.max(0, Math.min(duration - 0.05, time));
    for (const v of CAMS.map((c) => videos.current[c])) if (v) v.currentTime = clamped;
    pitch.current?.seek(clamped);
    tRef.current = clamped;
    setT(clamped);
  }, [duration]);

  const playAll = useCallback(() => {
    for (const v of CAMS.map((c) => videos.current[c])) v?.play().catch(() => {});
    setPlaying(true);
    setFinished(false);
  }, []);

  const pauseAll = useCallback(() => {
    for (const v of CAMS.map((c) => videos.current[c])) v?.pause();
    setPlaying(false);
  }, []);

  const bothReady = footage ? ready >= 2 : false;

  // First frame: the requested second, or the first second the cameras have you.
  useEffect(() => {
    if (!bothReady || clips) return;
    seekAll(request.t ?? firstSeen);
  }, [bothReady]); // eslint-disable-line react-hooks/exhaustive-deps

  // A clip, or the next in a "Show me" list: start just before it and play it through.
  useEffect(() => {
    if (!bothReady || !clips) return;
    const clip = clips.list[clips.index];
    if (!clip) return;
    seekAll(Math.max(0, clip.start - 1));
    stopAt.current = Math.min(duration, clip.end + 0.6);
    playAll();
  }, [bothReady, clips, seekAll, playAll, duration]);

  useEffect(() => {
    for (const v of all()) v.playbackRate = rate;
  }, [rate, footage]); // eslint-disable-line react-hooks/exhaustive-deps

  const clipEnded = () => {
    if (!clips) return;
    if (clips.index < clips.list.length - 1) {
      window.setTimeout(() => setClips((c) => (c ? { ...c, index: c.index + 1 } : c)), 900);
    } else setFinished(true);
  };

  const drawOverlay = (time: number, dt: number) => {
    const canvas = overlay.current;
    if (!canvas || !footage || size.w === 0) return;
    const ctx = prepare(canvas, size);
    if (!ctx) return;
    ctx.clearRect(0, 0, size.w, size.h);
    const [fw, fh] = footage.frame;
    const scale = Math.min(size.w / fw, size.h / fh);
    const ox = (size.w - fw * scale) / 2;
    const oy = (size.h - fh * scale) / 2;
    const cam = activeRef.current;
    const target = boxAt(footage.boxes[cam], time, footage.hz);
    const s = smooth.current;
    if (target) {
      s.box = !s.box || s.cam !== cam ? [...target] : s.box.map((v, i) => v + (target[i] - v) * follow(0.4, dt));
      s.cam = cam;
      s.missing = 0;
      s.alpha = Math.min(1, s.alpha + dt * 4);
    } else {
      s.missing += dt;
      if (s.missing > 0.4) s.alpha = Math.max(0, s.alpha - dt * 3);
    }
    const isLost = !target && s.missing > 0.4;
    setLost((prev) => (prev === isLost ? prev : isLost));
    if (!s.box || s.alpha < 0.01) return;
    const [x0, y0, x1, y1] = s.box.map((v, i) => (i % 2 === 0 ? ox + v * scale : oy + v * scale));
    const bw = x1 - x0;
    const bh = y1 - y0;
    const cx = (x0 + x1) / 2;
    const cy = (y0 + y1) / 2;
    const a = s.alpha;
    // The light finds you: everything else steps back.
    ctx.fillStyle = `rgba(6,9,11,${0.36 * a})`;
    ctx.fillRect(ox, oy, fw * scale, fh * scale);
    ctx.globalCompositeOperation = "destination-out";
    const r = Math.max(bh * 1.6, 44);
    const glow = ctx.createRadialGradient(cx, cy, 0, cx, cy, r);
    glow.addColorStop(0, "rgba(0,0,0,1)");
    glow.addColorStop(0.55, "rgba(0,0,0,0.9)");
    glow.addColorStop(1, "rgba(0,0,0,0)");
    ctx.fillStyle = glow;
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.fill();
    ctx.globalCompositeOperation = "source-over";
    ctx.save();
    ctx.strokeStyle = `rgba(215,255,83,${0.95 * a})`;
    ctx.lineWidth = 2.5;
    ctx.shadowColor = "rgba(215,255,83,0.7)";
    ctx.shadowBlur = 10;
    ctx.beginPath();
    ctx.ellipse(cx, y1, Math.max(bw * 0.7, 10), Math.max(bw * 0.22, 4), 0, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
    if (name !== "you") {
      ctx.save();
      ctx.font = "600 12px 'Geist Variable', system-ui, sans-serif";
      const label = name;
      const w = ctx.measureText(label).width + 16;
      const ty = Math.max(oy + 12, y0 - 14);
      ctx.globalAlpha = a;
      ctx.fillStyle = "#D7FF53";
      ctx.beginPath();
      ctx.roundRect(cx - w / 2, ty - 11, w, 20, 10);
      ctx.fill();
      ctx.fillStyle = "#20242B";
      ctx.textAlign = "center";
      ctx.fillText(label, cx, ty + 3);
      ctx.restore();
    }
  };

  useFrame(
    (dt) => {
      const v = videos.current[activeRef.current];
      if (!v || !footage) return;
      const time = v.currentTime;
      tRef.current = time;
      if (!v.paused) {
        for (const c of CAMS) {
          const o = videos.current[c];
          if (o && o !== v && !o.seeking && Math.abs(o.currentTime - time) > 0.3) o.currentTime = time;
        }
      }
      if (stopAt.current !== null && time >= stopAt.current) {
        stopAt.current = null;
        pauseAll();
        clipEnded();
      }
      if (mode === "auto") {
        const want = footage.auto[Math.min(footage.n - 1, Math.floor(time * footage.hz))];
        if (want && want !== activeRef.current) {
          activeRef.current = want;
          setActive(want);
        }
      }
      pitch.current?.seek(time);
      drawOverlay(time, dt);
      const now = performance.now();
      if (!scrubbing.current && now - lastSet.current > 80) {
        lastSet.current = now;
        setT(time);
      }
    },
    !!footage && bothReady,
  );

  const chooseCam = (next: "auto" | Cam) => {
    setMode(next);
    if (next !== "auto") {
      activeRef.current = next;
      setActive(next);
    }
  };

  const toggle = () => {
    if (playing) pauseAll();
    else {
      stopAt.current = null;
      if (finished || tRef.current >= duration - 0.2) seekAll(0);
      playAll();
    }
  };

  const play = (m: KeyMoment) => {
    setFinished(false);
    setClips((c) => ({ list: [{ start: m.start, end: m.end, title: m.title }], index: 0, nonce: (c?.nonce ?? 0) + 1 }));
  };

  const onPitchTap = (e: MouseEvent<HTMLDivElement>) => {
    if (big === "footage" && !stacked) {
      setBig("pitch");
      return;
    }
    if (!view) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const v = fitPitch(rect.width, rect.height, data.bundle.match.field, PITCH_PAD);
    const fx = (e.clientX - rect.left - v.ox) / v.s;
    const fy = (e.clientY - rect.top - v.oy) / v.s;
    let best = -1;
    let bestD = 3; // metres: a tap counts when it lands on your trail
    for (let i = 0; i < view.track.x.length; i++) {
      const x = view.track.x[i];
      if (!Number.isFinite(x)) continue;
      const d = Math.hypot(x - fx, view.track.y[i] - fy);
      if (d < bestD) {
        bestD = d;
        best = i;
      }
    }
    if (best >= 0) {
      stopAt.current = null;
      setClips(null);
      seekAll(best / data.hz);
    }
  };

  const back = () => (window.history.length > 1 ? window.history.back() : navigate("/game"));

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") back();
      else if (e.key === " ") {
        e.preventDefault();
        toggle();
      } else if (e.key === "ArrowRight" || e.key === "ArrowLeft") seekAll(tRef.current + (e.key === "ArrowRight" ? 2 : -2));
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }); // re-bound each render so it sees the current state

  if (!view || matchId !== data.bundle.match.id) {
    return (
      <main className="lr">
        <p className="t-small">We couldn't find that match.</p>
      </main>
    );
  }

  const caption = captionAt(data, view, moments, t);
  const clip = clips && !finished ? clips.list[clips.index] : null;

  return (
    <main className="lr">
      <header className="lr-top">
        <button type="button" className="lr-back" onClick={back} aria-label="Back">
          ←
        </button>
        <span className="lr-title">
          <strong>{data.bundle.match.title}</strong>
          <span>Real footage</span>
        </span>
        {footage && (
          <span className="lr-cams" role="radiogroup" aria-label="Camera">
            {(["auto", ...CAMS] as const).map((c) => (
              <button key={c} type="button" role="radio" aria-checked={mode === c} className={mode === c ? "is-on" : ""} onClick={() => chooseCam(c)}>
                {c === "auto" ? "Auto" : c === "left" ? "Left" : "Right"}
              </button>
            ))}
          </span>
        )}
      </header>

      {footage === null ? (
        <div className="lr-missing">
          <p className="t-small">The footage for this match isn't on this device, so here's the replay from above.</p>
          <Timeline data={data} view={view} moments={moments} request={null} activeId={null} onPick={() => {}} onEnded={() => {}} />
        </div>
      ) : (
        <>
          <div className={`lr-stage is-${stacked ? "stacked" : big} ${finished ? "is-done" : ""}`}>
            <div className="lr-footage" ref={stage} onClick={() => !stacked && big === "pitch" && setBig("footage")}>
              {footage &&
                CAMS.map((c) => (
                  <video
                    key={c}
                    ref={(el) => {
                      videos.current[c] = el;
                    }}
                    className={c === active ? "is-on" : ""}
                    src={footage.src[c]}
                    muted
                    playsInline
                    preload="auto"
                    onLoadedData={() => setReady((n) => n + 1)}
                    onEnded={() => setPlaying(false)}
                    aria-label={`${footage.label[c]} footage`}
                  />
                ))}
              <canvas ref={overlay} className="lr-overlay" aria-hidden="true" />
              {footage && <span className="lr-cam-tag">{footage.label[active]}</span>}
              {lost && <span className="lr-lost">The cameras lost you here</span>}
              {!bothReady && <span className="lr-loading">Loading the footage…</span>}
              {clip && clips && (
                <span className="lr-clip-tag">
                  {clips.list.length > 1 && <b>{clips.index + 1} of {clips.list.length}</b>}
                  {clip.title}
                </span>
              )}
              {finished && clips && (
                <div className="lr-done">
                  <p>{clips.list.length > 1 ? `That's all ${clips.list.length}.` : "That's the moment."}</p>
                  <div className="row">
                    <button type="button" className="btn btn-cta btn-sm" onClick={() => setClips((c) => (c ? { ...c, index: 0, nonce: c.nonce + 1 } : c))}>
                      Watch again
                    </button>
                    <button type="button" className="btn btn-ghost btn-sm" onClick={() => { setClips(null); setFinished(false); }}>
                      Keep exploring
                    </button>
                  </div>
                </div>
              )}
            </div>
            <div className="lr-pitch" ref={pitchWrap} onClick={onPitchTap} title={big === "footage" && !stacked ? "Make the pitch big" : "Tap your trail to jump there"}>
              <PitchCanvas
                ref={pitch}
                data={data}
                focusKey={view.report.key}
                mode="replay"
                showBall
                others="all"
                trailSeconds={4}
                fullPath
                pad={PITCH_PAD}
                initialTime={request.t ?? firstSeen}
                ariaLabel="The same moment from above. Tap your trail to jump there."
                className="lr-pitch-canvas"
              />
              {(big === "pitch" || stacked) && <span className="lr-hint">Tap your trail to jump there</span>}
            </div>
          </div>

          <div className="lr-panel">
            <p className="lr-caption" aria-live="polite">
              <span className="tl-clock">{formatClock(t)}</span>
              <span>{caption}</span>
            </p>
            <div className="tl-controls">
              <button type="button" className="tl-play" onClick={toggle} disabled={!bothReady} aria-label={playing ? "Pause" : "Play"}>
                {playing ? <span className="tl-pause" aria-hidden="true" /> : <span className="play-glyph" aria-hidden="true" />}
              </button>
              <button type="button" className="tl-speed" onClick={() => seekAll(tRef.current - 5)} aria-label="Back five seconds">
                −5 s
              </button>
              <button type="button" className="tl-speed" onClick={() => setRate((r) => (r === 1 ? 0.5 : 1))} aria-label={`Playback speed ${rate} times`}>
                {rate === 1 ? "1×" : "½×"}
              </button>
              <span className="tl-time">
                {formatClock(t)} / {formatClock(duration)}
              </span>
            </div>
            <LaneScrubber
              data={data}
              view={view}
              moments={moments}
              t={t}
              activeId={null}
              caption={caption}
              onSeek={(time) => {
                stopAt.current = null;
                seekAll(time);
              }}
              onScrub={(on) => {
                scrubbing.current = on;
                if (on) {
                  stopAt.current = null;
                  setClips(null);
                  pauseAll();
                }
              }}
              onPick={play}
            />
            {moments.length > 0 && (
              <div className="lr-chips" role="list" aria-label="Show me">
                {moments.map((m) => (
                  <button key={m.id} type="button" role="listitem" className={`lr-chip ${clip?.title === m.title && clip.start === m.start ? "is-on" : ""}`} onClick={() => play(m)}>
                    <span>{formatClock(m.at)}</span>
                    {m.title}
                  </button>
                ))}
              </div>
            )}
          </div>
        </>
      )}
    </main>
  );
}
