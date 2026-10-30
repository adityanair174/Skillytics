import { formatClock } from "../data/trust";

interface Props {
  t: number;
  duration: number;
  playing: boolean;
  speed: number;
  everyone: boolean;
  caption?: string | null;
  onToggle: () => void;
  onSeek: (t: number) => void;
  onSpeed: (s: number) => void;
  onEveryone: (v: boolean) => void;
  onRelease?: () => void;
}

const SPEEDS = [1, 2, 4];

export function ReplayControls({ t, duration, playing, speed, everyone, caption, onToggle, onSeek, onSpeed, onEveryone, onRelease }: Props) {
  const progress = Math.min(1, t / duration);
  return (
    <div className="replay-controls">
      <div className="replay-row">
        <button type="button" className="replay-play" onClick={onToggle} aria-label={playing ? "Pause replay" : "Play replay"}>
          {playing ? (
            <svg viewBox="0 0 20 20" aria-hidden="true"><rect x="5" y="4" width="3.4" height="12" rx="1" /><rect x="11.6" y="4" width="3.4" height="12" rx="1" /></svg>
          ) : (
            <svg viewBox="0 0 20 20" aria-hidden="true"><path d="M6 4.2v11.6a.8.8 0 0 0 1.2.7l9.3-5.8a.8.8 0 0 0 0-1.4L7.2 3.5A.8.8 0 0 0 6 4.2Z" /></svg>
          )}
        </button>
        <label className="replay-scrub" style={{ ["--p" as string]: progress }}>
          <span className="visually-hidden">Match time</span>
          <input
            type="range"
            min={0}
            max={duration}
            step={0.1}
            value={t}
            onChange={(e) => onSeek(Number(e.currentTarget.value))}
            aria-valuetext={`${formatClock(t)} of ${formatClock(duration)}`}
          />
        </label>
        <span className="t-burn replay-time">
          {formatClock(t, true)} / {formatClock(duration)}
        </span>
      </div>
      <div className="replay-row replay-row--sub">
        {caption ? (
          <span className="replay-caption">
            <span className="replay-caption-text">
              <span className="t-label warm">Showing</span> {caption}
            </span>
            {onRelease && (
              <button type="button" className="btn-text" onClick={onRelease}>
                Free play
              </button>
            )}
          </span>
        ) : (
          <span className="replay-caption t-small">The light follows you.</span>
        )}
        <div className="replay-options">
          <div className="seg" role="group" aria-label="Playback speed">
            {SPEEDS.map((s) => (
              <button key={s} type="button" aria-pressed={speed === s} onClick={() => onSpeed(s)}>
                {s}×
              </button>
            ))}
          </div>
          <div className="seg" role="group" aria-label="Who to show">
            <button type="button" aria-pressed={everyone} onClick={() => onEveryone(true)}>
              Everyone
            </button>
            <button type="button" aria-pressed={!everyone} onClick={() => onEveryone(false)}>
              Just me
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
