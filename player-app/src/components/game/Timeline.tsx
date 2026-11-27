import { clockTicks, isWholeMatch, matchNoun } from "../../data/duration";
import { type KeyboardEvent, type PointerEvent, useEffect, useId, useMemo, useRef, useState } from "react";
import type { PlayerView } from "../../data/match";
import { type KeyMoment, captionAt, paceOf } from "../../data/moments";
import { formatClock } from "../../data/trust";
import type { MatchData } from "../../data/types";
import { kitColor } from "../../lib/pitch";
import { PitchCanvas, type PitchHandle } from "../PitchCanvas";

// Your 90 seconds: the replay on top, three lanes underneath (who held the ground, your
// pace, where the ball was), and a playhead you can drag. Moments sit on the lanes as
// markers; tapping one plays it.

const VW = 1000;
const LANE_H = 116;
/** Pace bars across the lane: half a second each in a sample, about this many across a whole match. */
const PACE_BINS = 400;
const PACE_FILL = { walk: "rgba(232,237,240,0.3)", jog: "rgba(215,255,83,0.45)", run: "rgba(215,255,83,0.85)", sprint: "#f4ffd0" } as const;

export interface PlayRequest {
  moment: KeyMoment;
  nonce: number;
}

function Lanes({ data, view, uid, showBall }: { data: MatchData; view: PlayerView; uid: string; showBall: boolean }) {
  const duration = data.bundle.match.duration_s;
  const X = (t: number) => (t / duration) * VW;
  const { arc, spells } = view.context;
  const mine = kitColor(data.bundle.teams[view.report.team].kit);
  const theirs = kitColor(data.bundle.teams[view.report.team === "team_a" ? "team_b" : "team_a"].kit);

  const ground = useMemo(() => {
    const mid = 19;
    const n = arc.share.length;
    const pts: string[] = [];
    for (let i = 0; i < n; i++) pts.push(`${((i / (n - 1)) * VW).toFixed(1)},${(mid - (arc.share[i] - 0.5) * 2 * 14).toFixed(1)}`);
    return { mid, d: `M0,${mid} L${pts.join(" L")} L${VW},${mid} Z` };
  }, [arc.share]);

  const pace = useMemo(() => {
    const bins: { x: number; w: number; h: number; fill: string }[] = [];
    const step = Math.max(1, Math.round(Math.max(0.5, duration / PACE_BINS) * data.hz));
    for (let i = 0; i < view.analysis.speed.length; i += step) {
      let sum = 0;
      let n = 0;
      for (let k = i; k < Math.min(view.analysis.speed.length, i + step); k++) {
        const s = view.analysis.speed[k];
        if (Number.isFinite(s)) {
          sum += s;
          n += 1;
        }
      }
      if (!n) continue;
      const s = sum / n;
      const h = Math.max(3, Math.min(1, s / 7) * 26);
      bins.push({ x: X(i / data.hz), w: X(step / data.hz) - 0.8, h, fill: PACE_FILL[paceOf(s)] });
    }
    return bins;
  }, [view.analysis.speed, data.hz]); // eslint-disable-line react-hooks/exhaustive-deps

  const busiest = view.analysis.busiest;
  return (
    <svg className="tl-svg" viewBox={`0 0 ${VW} ${LANE_H}`} preserveAspectRatio="none" aria-hidden="true">
      <defs>
        <clipPath id={`${uid}-up`}>
          <rect x={0} y={0} width={VW} height={ground.mid} />
        </clipPath>
        <clipPath id={`${uid}-down`}>
          <rect x={0} y={ground.mid} width={VW} height={40} />
        </clipPath>
      </defs>
      <path d={ground.d} fill={mine} opacity={0.9} clipPath={`url(#${uid}-up)`} />
      <path d={ground.d} fill={theirs} opacity={0.7} clipPath={`url(#${uid}-down)`} />
      <line x1={0} x2={VW} y1={ground.mid} y2={ground.mid} className="tl-base" vectorEffect="non-scaling-stroke" />

      <line x1={0} x2={VW} y1={72} y2={72} className="tl-base" vectorEffect="non-scaling-stroke" />
      {pace.map((b) => (
        <rect key={b.x} x={b.x} y={72 - b.h} width={Math.max(1, b.w)} height={b.h} fill={b.fill} />
      ))}
      {busiest && <rect x={X(busiest.start)} y={42} width={X(busiest.end - busiest.start)} height={32} className="tl-busy" vectorEffect="non-scaling-stroke" />}

      {showBall && (
        <>
          <line x1={0} x2={VW} y1={98} y2={98} className="tl-base tl-base--faint" vectorEffect="non-scaling-stroke" />
          {spells.map((s) => (
            <rect
              key={`${s.side}-${s.start}`}
              x={X(s.start)}
              y={s.side === "far" ? 84 : 100}
              width={Math.max(2, X(s.end - s.start))}
              height={12}
              className={`tl-spell tl-spell--${s.response}`}
              vectorEffect="non-scaling-stroke"
            />
          ))}
        </>
      )}
      {arc.turn !== null && <line x1={X(arc.turn)} x2={X(arc.turn)} y1={0} y2={LANE_H} className="tl-turn" vectorEffect="non-scaling-stroke" />}
    </svg>
  );
}

/** The lanes with markers and a draggable playhead. The owner keeps the clock. */
export function LaneScrubber({
  data,
  view,
  moments,
  t,
  activeId,
  caption,
  onSeek,
  onScrub,
  onPick,
}: {
  data: MatchData;
  view: PlayerView;
  moments: KeyMoment[];
  t: number;
  activeId: string | null;
  caption: string;
  onSeek: (time: number) => void;
  onScrub: (active: boolean) => void;
  onPick: (moment: KeyMoment) => void;
}) {
  const uid = useId().replace(/[^a-zA-Z0-9_-]/g, "");
  const lanes = useRef<HTMLDivElement>(null);
  const scrubbing = useRef(false);
  const duration = data.bundle.match.duration_s;
  const showBall = moments.some((m) => m.kind === "ball");

  const seekFromPointer = (clientX: number) => {
    const rect = lanes.current?.getBoundingClientRect();
    if (!rect) return;
    onSeek(Math.max(0, Math.min(duration, ((clientX - rect.left) / rect.width) * duration)));
  };
  const onDown = (e: PointerEvent<HTMLDivElement>) => {
    if ((e.target as HTMLElement).closest("button")) return;
    scrubbing.current = true;
    onScrub(true);
    e.currentTarget.setPointerCapture(e.pointerId);
    seekFromPointer(e.clientX);
  };
  const onMove = (e: PointerEvent<HTMLDivElement>) => scrubbing.current && seekFromPointer(e.clientX);
  const onUp = () => {
    if (!scrubbing.current) return;
    scrubbing.current = false;
    onScrub(false);
  };
  const onKey = (e: KeyboardEvent<HTMLDivElement>) => {
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    e.preventDefault();
    const jump = isWholeMatch(duration) ? 10 : 2;
    onSeek(Math.max(0, Math.min(duration, t + (e.key === "ArrowRight" ? jump : -jump))));
  };

  return (
    <>
      <div className="tl-lanes-wrap">
        <div className="tl-labels" aria-hidden="true">
          <span>Ground</span>
          <span>You</span>
          {showBall && <span>Ball</span>}
        </div>
        <div
          ref={lanes}
          className="tl-lanes"
          role="slider"
          tabIndex={0}
          aria-label="Scrub through the match"
          aria-valuemin={0}
          aria-valuemax={Math.round(duration)}
          aria-valuenow={Math.round(t)}
          aria-valuetext={`${formatClock(t)}: ${caption}`}
          onPointerDown={onDown}
          onPointerMove={onMove}
          onPointerUp={onUp}
          onPointerCancel={onUp}
          onKeyDown={onKey}
        >
          <Lanes data={data} view={view} uid={uid} showBall={showBall} />
          {moments.map((m) => (
            <button
              key={m.id}
              type="button"
              className={`tl-marker tl-marker--${m.kind} ${m.id === activeId ? "is-active" : ""}`}
              style={{ left: `${(m.at / duration) * 100}%` }}
              onClick={() => onPick(m)}
              aria-label={`${formatClock(m.at)}: ${m.title}`}
              title={`${formatClock(m.at)} · ${m.title}`}
            />
          ))}
          <span className="tl-head" style={{ left: `${(t / duration) * 100}%` }} aria-hidden="true" />
        </div>
      </div>
      <div className="tl-axis" aria-hidden="true">
        {clockTicks(duration).map((s) => (
          <span key={s} style={{ left: `${(s / duration) * 100}%` }}>
            {formatClock(s)}
          </span>
        ))}
      </div>
    </>
  );
}

export function Timeline({
  data,
  view,
  moments,
  request,
  activeId,
  onPick,
  onEnded,
  onFootage,
}: {
  data: MatchData;
  view: PlayerView;
  moments: KeyMoment[];
  request: PlayRequest | null;
  activeId: string | null;
  onPick: (moment: KeyMoment) => void;
  onEnded: () => void;
  /** open the real footage at this second */
  onFootage?: (time: number) => void;
}) {
  const pitch = useRef<PitchHandle>(null);
  const scrubbing = useRef(false);
  const stopAt = useRef<number | null>(null);
  const duration = data.bundle.match.duration_s;
  // Open on the first second the cameras have you, not on the tracking warm-up.
  const firstSeen = useMemo(() => {
    const i = view.track.x.findIndex((x) => Number.isFinite(x));
    return i < 0 ? 0 : Math.min(duration, i / data.hz + 0.5);
  }, [view.track, data.hz, duration]);
  const [t, setT] = useState(firstSeen);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState<1 | 2>(1);
  const showBall = moments.some((m) => m.kind === "ball");

  // A moment card asked for a moment: jump just before it and play it through.
  useEffect(() => {
    if (!request || !pitch.current) return;
    const { moment } = request;
    pitch.current.seek(Math.max(0, moment.start - 1));
    stopAt.current = Math.min(duration, moment.end + 0.6);
    pitch.current.play();
  }, [request, duration]);

  const onTime = (time: number, isPlaying: boolean) => {
    if (!scrubbing.current) setT(time);
    setPlaying(isPlaying);
    if (stopAt.current !== null && time >= stopAt.current) {
      stopAt.current = null;
      pitch.current?.pause();
      onEnded();
    }
  };

  const seek = (time: number) => {
    pitch.current?.seek(time);
    setT(time);
  };
  const scrub = (active: boolean) => {
    scrubbing.current = active;
    if (active) {
      stopAt.current = null;
      pitch.current?.pause();
    }
  };

  const toggle = () => {
    if (!pitch.current) return;
    if (pitch.current.isPlaying()) pitch.current.pause();
    else {
      stopAt.current = null;
      pitch.current.play();
    }
  };

  const caption = captionAt(data, view, moments, t);

  return (
    <div className="tl night night-card">
      <div className="tl-stage">
        <PitchCanvas
          ref={pitch}
          data={data}
          focusKey={view.report.key}
          mode="replay"
          showBall
          others="all"
          trailSeconds={4}
          speed={speed}
          initialTime={firstSeen}
          onTime={onTime}
          ariaLabel={`Replay of the whole ${matchNoun(duration)} from above. You are the lime dot; the ball is white.`}
          className="tl-pitch"
        />
        <p className="tl-caption" aria-live="polite">
          <span className="tl-clock">{formatClock(t)}</span>
          <span>{caption}</span>
        </p>
      </div>

      <div className="tl-panel">
        <div className="tl-controls">
          <button type="button" className="tl-play" onClick={toggle} aria-label={playing ? "Pause replay" : "Play replay"}>
            {playing ? <span className="tl-pause" aria-hidden="true" /> : <span className="play-glyph" aria-hidden="true" />}
          </button>
          <button type="button" className="tl-speed" onClick={() => setSpeed((s) => (s === 1 ? 2 : 1))} aria-label={`Playback speed ${speed} times`}>
            {speed}×
          </button>
          <span className="tl-time">
            {formatClock(t)} / {formatClock(duration)}
          </span>
          {onFootage && (
            <button type="button" className="tl-footage" onClick={() => onFootage(t)}>
              <span className="play-glyph" aria-hidden="true" />
              Real footage
            </button>
          )}
        </div>

        <LaneScrubber data={data} view={view} moments={moments} t={t} activeId={activeId} caption={caption} onSeek={seek} onScrub={scrub} onPick={onPick} />
        <ul className="tl-legend">
          <li>
            <i className="tl-key tl-key--mine" style={{ background: kitColor(data.bundle.teams[view.report.team].kit) }} />
            Your team's ground
          </li>
          <li>
            <i className="tl-key tl-key--pace" />
            Your pace, walk to sprint
          </li>
          {showBall && (
            <li>
              <i className="tl-key tl-key--followed" />
              Ball: you went with it
              <i className="tl-key tl-key--stayed" />
              you stayed
            </li>
          )}
        </ul>
      </div>
    </div>
  );
}
