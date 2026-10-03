import { type MouseEvent, useCallback, useEffect, useId, useMemo, useRef, useState } from "react";
import { LightBadge } from "../components/LightBadge";
import { PitchCanvas, type PitchHandle } from "../components/PitchCanvas";
import { LaneScrubber, Timeline } from "../components/game/Timeline";
import { type NextEdge, edgeTarget } from "../data/edge";
import { displayName, useIdentity } from "../data/identity";
import { useMatch, usePlayer } from "../data/match";
import { type KeyMoment, captionAt, keyMoments } from "../data/moments";
import { type Cam, CAMS, type Footage, boxAt, loadFootage } from "../data/replay";
import { formatClock } from "../data/trust";
import type { Field } from "../data/types";
import { type CanvasSize, prepare, useElementSize } from "../lib/canvas";
import { follow, useFrame, useMediaQuery, useReducedMotion } from "../lib/motion";
import { fitPitch } from "../lib/pitch";
import { type Pt, type ShowMeClip, showMeClips, showMeLines } from "../lib/showme";
import { Link, useRouter } from "../router";

// The Living Replay: the real footage and the pitch on one clock. The light finds you in
// the footage, your trail draws on the pitch, and the lanes underneath let you walk back
// through the match. Every "Show me" in the app lands here.
//
// "Show me what you mean" (`?edge=1`) walks the next edge through your own moments: each
// clip plays, then the pitch shows what you did, then a ghost of you tries the edge once
// from where you were. It's an experiment to try, never the run you "should" have made.

interface Clip {
  start: number;
  end: number;
  title: string;
}

const PITCH_PAD = 14;
/** how long each beat of "Show me what you mean" holds before moving on */
const SHOW_MS = 3000;
const TRY_MS = 4600;

type Phase = "watch" | "show" | "try";

/** `?edge=1`, `?m=id`, `?ms=id,id`, `?w=1.1-3.6,49.7-53.7&label=…` or `?t=48`. */
function readRequest(moments: KeyMoment[], edgeClips: ShowMeClip[], duration: number): { clips: Clip[]; t: number | null; edge: boolean } {
  const params = new URLSearchParams(window.location.search);
  if (params.get("edge") === "1" && edgeClips.length) return { clips: edgeClips.map((c) => ({ start: c.start, end: c.end, title: c.title })), t: null, edge: true };
  const ids = (params.get("ms") ?? params.get("m") ?? "").split(",").filter(Boolean);
  const byId = ids.map((id) => moments.find((m) => m.id === id)).filter((m): m is KeyMoment => !!m);
  if (byId.length) return { clips: byId.map((m) => ({ start: m.start, end: m.end, title: m.title })), t: null, edge: false };
  const label = params.get("label") ?? "";
  const windows = (params.get("w") ?? "")
    .split(",")
    .map((w) => w.split("-").map(Number))
    .filter(([a, b]) => Number.isFinite(a) && Number.isFinite(b) && b > a && a >= 0 && a < duration)
    .map(([start, end]) => ({ start, end: Math.min(duration, end), title: label }));
  if (windows.length) return { clips: windows, t: null, edge: false };
  const t = Number(params.get("t"));
  return { clips: [], t: Number.isFinite(t) && params.has("t") ? Math.max(0, Math.min(duration, t)) : null, edge: false };
}

/** The pitch overlay for "Show me what you mean": what you did, then the experiment. */
function ShowMeLayer({ clip, phase, edge, field, size }: { clip: ShowMeClip; phase: "show" | "try"; edge: NextEdge; field: Field; size: CanvasSize }) {
  const uid = useId().replace(/:/g, "");
  const reduced = useReducedMotion();
  if (size.w === 0) return null;
  const v = fitPitch(size.w, size.h, field, PITCH_PAD);
  const X = (p: Pt) => v.ox + p.x * v.s;
  const Y = (p: Pt) => v.oy + p.y * v.s;
  const line = (pts: Pt[]) => pts.map((p, i) => `${i ? "L" : "M"}${X(p).toFixed(1)} ${Y(p).toFixed(1)}`).join(" ");
  const overlay = edgeTarget(edge, field);
  const bands = overlay.kind === "band" ? [[overlay.from, overlay.to] as [number, number]] : overlay.kind === "bands" ? overlay.ranges : [];
  const axis = overlay.kind === "band" || overlay.kind === "bands" ? overlay.axis : "y";
  const end = clip.path[clip.path.length - 1];
  const ghost = Math.max(7, 0.6 * v.s);
  let tryD = "";
  if (clip.to) {
    // a gentle curve, the way a run bends, rather than a ruler line
    const [fx, fy, tx, ty] = [X(clip.from), Y(clip.from), X(clip.to), Y(clip.to)];
    const len = Math.hypot(tx - fx, ty - fy) || 1;
    const bend = len * 0.16;
    const cx = (fx + tx) / 2 - ((ty - fy) / len) * bend;
    const cy = (fy + ty) / 2 + ((tx - fx) / len) * bend;
    tryD = `M${fx.toFixed(1)} ${fy.toFixed(1)} Q${cx.toFixed(1)} ${cy.toFixed(1)} ${tx.toFixed(1)} ${ty.toFixed(1)}`;
  }
  const label =
    phase === "show"
      ? "Your path through this moment, in lime" + (clip.ball.length ? ", and where the ball went, dotted." : ".")
      : clip.to
        ? "A run to try once, dashed, from where you were."
        : "Where you were when it started.";
  return (
    <svg key={phase} className={`lr-showme is-${phase}`} width={size.w} height={size.h} viewBox={`0 0 ${size.w} ${size.h}`} role="img" aria-label={label}>
      {tryD && (
        <defs>
          <mask id={`try-${uid}`} maskUnits="userSpaceOnUse" x="0" y="0" width={size.w} height={size.h}>
            <path d={tryD} pathLength={1} className="lr-draw lr-draw--try" stroke="#fff" strokeWidth={14} fill="none" strokeLinecap="round" />
          </mask>
        </defs>
      )}
      {bands.map(([from, to]) =>
        axis === "y" ? (
          <rect key={from} className="lr-sm-band" x={v.ox} y={v.oy + from * v.s} width={v.w} height={(to - from) * v.s} />
        ) : (
          <rect key={from} className="lr-sm-band" x={v.ox + from * v.s} y={v.oy} width={(to - from) * v.s} height={v.h} />
        ),
      )}
      {clip.ball.length > 1 && <path d={line(clip.ball)} className={`lr-sm-ball ${phase === "try" ? "is-faded" : ""}`} />}
      <path d={line(clip.path)} pathLength={1} className={`lr-sm-path ${phase === "show" ? "lr-draw" : "is-faded"}`} />
      {phase === "show" && <circle className="lr-sm-you lr-sm-late" cx={X(end)} cy={Y(end)} r={6} />}
      <circle className="lr-sm-start" cx={X(clip.from)} cy={Y(clip.from)} r={5} />
      {phase === "try" && clip.to && (
        <>
          {clip.passFrom && <line className="lr-sm-pass" x1={X(clip.passFrom)} y1={Y(clip.passFrom)} x2={X(clip.to)} y2={Y(clip.to)} />}
          <path d={tryD} className="lr-sm-try" mask={`url(#try-${uid})`} />
          <circle className="lr-sm-target" cx={X(clip.to)} cy={Y(clip.to)} r={ghost + 5} />
          {reduced ? (
            <circle className="lr-sm-ghost is-still" cx={X(clip.to)} cy={Y(clip.to)} r={ghost} />
          ) : (
            <circle className="lr-sm-ghost" cx={0} cy={0} r={ghost}>
              <animateMotion path={tryD} begin="0.5s" dur="2.2s" fill="freeze" calcMode="spline" keyTimes="0;1" keySplines="0.45 0 0.25 1" />
            </circle>
          )}
        </>
      )}
    </svg>
  );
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
  const edgeClips = useMemo(() => (view ? showMeClips(data, view) : []), [data, view]);
  const [request] = useState(() => readRequest(moments, edgeClips, duration));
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
  // "Show me what you mean": on while we walk the edge's clips, off once you take over
  const [sequence, setSequence] = useState(request.edge);
  const [phase, setPhase] = useState<Phase>("watch");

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
  const timers = useRef<number[]>([]);
  const size = useElementSize(stage);
  const pitchSize = useElementSize(pitchWrap);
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

  const later = (fn: () => void, ms: number) => {
    timers.current.push(window.setTimeout(fn, ms));
  };
  const clearTimers = () => {
    for (const id of timers.current) window.clearTimeout(id);
    timers.current = [];
  };
  useEffect(() => clearTimers, []);

  /** You took over (scrubbed, tapped, picked a moment): the walkthrough steps aside. */
  const leaveSequence = () => {
    clearTimers();
    setSequence(false);
    setPhase("watch");
  };

  // The beats after each edge clip: what you did, then the experiment, then the next clip.
  const toShow = () => {
    clearTimers();
    setPhase("show");
    if (!stacked) setBig("pitch");
    later(() => toTry(), SHOW_MS);
  };
  const toTry = () => {
    clearTimers();
    setPhase("try");
    if (!stacked) setBig("pitch");
    const c = clips ? edgeClips[clips.index] : null;
    if (c) seekAll(c.start); // back to the moment it started, where the ghost sets off from
    later(() => advance(), TRY_MS);
  };
  const advance = () => {
    clearTimers();
    setPhase("watch");
    setBig("footage");
    if (clips && clips.index < clips.list.length - 1) setClips((c) => (c ? { ...c, index: c.index + 1 } : c));
    else setFinished(true);
  };
  const next = () => {
    if (phase === "watch") {
      stopAt.current = null;
      pauseAll();
      toShow();
    } else if (phase === "show") toTry();
    else advance();
  };

  const clipEnded = () => {
    if (!clips) return;
    if (sequence) toShow();
    else if (clips.index < clips.list.length - 1) {
      later(() => setClips((c) => (c ? { ...c, index: c.index + 1 } : c)), 900);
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
    if (playing) {
      pauseAll();
      return;
    }
    const clip = clips && !finished ? clips.list[clips.index] : null;
    if (finished) {
      setClips(null);
      leaveSequence();
    } else if (sequence && phase !== "watch") leaveSequence();
    // a paused clip carries on to its end; anything else plays on freely
    stopAt.current = clip && phase === "watch" && tRef.current < clip.end + 0.6 ? clip.end + 0.6 : null;
    if (finished || tRef.current >= duration - 0.2) seekAll(0);
    playAll();
  };

  const play = (m: KeyMoment) => {
    leaveSequence();
    setFinished(false);
    setClips((c) => ({ list: [{ start: m.start, end: m.end, title: m.title }], index: 0, nonce: (c?.nonce ?? 0) + 1 }));
  };

  const onPitchTap = (e: MouseEvent<HTMLDivElement>) => {
    if (sequence && phase !== "watch") return; // the walkthrough is drawing here; Next moves it on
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
      leaveSequence();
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
  const edge = view.edge;
  const lines = showMeLines(edge);
  const explaining = sequence && !finished && phase !== "watch";
  const edgeClip = sequence && clips ? edgeClips[clips.index] : null;
  const beat = { watch: "Watch", show: "What you did", try: "Try this once" }[phase];

  return (
    <main className="lr">
      <header className="lr-top">
        <button type="button" className="lr-back" onClick={back} aria-label="Back">
          ←
        </button>
        <span className="lr-title">
          <strong>{data.bundle.match.title}</strong>
          <span>{sequence ? "What we mean" : "Real footage"}</span>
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
          {request.edge && (
            <p className="lr-missing-cue">
              {edge.cue[0]} <em>{edge.cue[1]}</em>
            </p>
          )}
          <Timeline data={data} view={view} moments={moments} request={null} activeId={null} onPick={() => {}} onEnded={() => {}} />
        </div>
      ) : (
        <>
          <div className={`lr-stage is-${stacked ? "stacked" : big} ${finished ? "is-done" : ""} ${explaining ? "is-explain" : ""}`}>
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
              {clip && clips && !sequence && (
                <span className="lr-clip-tag">
                  {clips.list.length > 1 && <b>{clips.index + 1} of {clips.list.length}</b>}
                  {clip.title}
                </span>
              )}
              {finished && clips && sequence && (
                <div className="lr-done lr-done--edge">
                  <span className="lr-done-kicker">That's the experiment</span>
                  <p>
                    {edge.cue[0]} <em>{edge.cue[1]}</em>
                  </p>
                  <span className="t-small">{edge.missionNote}</span>
                  <div className="row">
                    <Link to="/train" className="btn btn-cta btn-sm">
                      Your week
                    </Link>
                    <button type="button" className="btn btn-ghost btn-sm" onClick={() => { setPhase("watch"); setClips((c) => (c ? { ...c, index: 0, nonce: c.nonce + 1 } : c)); }}>
                      Watch again
                    </button>
                  </div>
                </div>
              )}
              {finished && clips && !sequence && (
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
            {sequence && clips && !finished && edgeClip && (
              <div className={`lr-explain is-${phase}`} aria-live="polite">
                <span className="lr-explain-kicker">
                  {clips.list.length > 1 && <b>{clips.index + 1} of {clips.list.length}</b>}
                  {beat}
                  {phase === "show" && <LightBadge light={edge.light} />}
                </span>
                <p className="lr-explain-line">{phase === "watch" ? lines.watch : phase === "show" ? lines.did : edgeClip.to ? lines.tryIt : edge.cue.join(" ")}</p>
                <span className="lr-explain-sub">
                  {phase === "try" ? "An experiment, not a correction. You might have had a good reason." : `${edgeClip.title}`}
                </span>
                {phase !== "watch" && (
                  <>
                    <button type="button" className="lr-explain-next" onClick={next}>
                      {phase === "try" && clips.index === clips.list.length - 1 ? "Done" : "Next"} <span aria-hidden="true">→</span>
                    </button>
                    <i key={`${clips.index}-${phase}-${clips.nonce}`} className="lr-explain-timer" style={{ animationDuration: `${phase === "show" ? SHOW_MS : TRY_MS}ms` }} aria-hidden="true" />
                  </>
                )}
              </div>
            )}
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
              {explaining && edgeClip && <ShowMeLayer key={`${clips?.index}-${clips?.nonce}`} clip={edgeClip} phase={phase === "try" ? "try" : "show"} edge={edge} field={data.bundle.match.field} size={pitchSize} />}
              {explaining ? (
                <span className="lr-legend" aria-hidden="true">
                  <span className="lr-legend-you">You</span>
                  {edgeClip?.ball.length ? <span className="lr-legend-ball">Ball</span> : null}
                  {phase === "try" && edgeClip?.to && <span className="lr-legend-try">Try this</span>}
                </span>
              ) : (
                (big === "pitch" || stacked) && <span className="lr-hint">Tap your trail to jump there</span>
              )}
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
