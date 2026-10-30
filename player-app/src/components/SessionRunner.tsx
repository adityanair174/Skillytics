import { useCallback, useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { type Session, sessionMinutes } from "../data/edge";
import { FEELS, type Feel, useLog } from "../data/log";
import { todayISO } from "../data/plan";
import { useBlockProgress } from "../data/progress";
import { useFrame } from "../lib/motion";
import { DrillDemo } from "./DrillDemo";

// A guided session for the phone propped against your bag: one drill at a time, shown as
// a demo, a big clock, a chime when time's up, and the screen kept awake. When it's done,
// one tap for how it felt goes into the practice log.

const SOUND_KEY = "skillytics.sound.v1";

function soundPreference(): boolean {
  try {
    return window.localStorage.getItem(SOUND_KEY) !== "off";
  } catch {
    return true;
  }
}

type WakeLockNavigator = Navigator & { wakeLock?: { request: (type: "screen") => Promise<{ release: () => Promise<void> }> } };
type AudioWindow = Window & { webkitAudioContext?: typeof AudioContext };

function Check() {
  return (
    <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M3.5 8.4 6.6 11.4 12.6 4.8" />
    </svg>
  );
}

export function SessionRunner({
  session,
  blockId,
  player,
  mission,
  cue,
  onClose,
}: {
  session: Session;
  blockId: string;
  /** the claimed player, so the log entry is theirs */
  player: string;
  mission: string;
  cue?: string;
  onClose: () => void;
}) {
  const progress = useBlockProgress(blockId);
  const log = useLog();
  const [index, setIndex] = useState(0);
  const [running, setRunning] = useState(false);
  const [finished, setFinished] = useState(false);
  const [entryId, setEntryId] = useState<string | null>(null);
  const [feel, setFeel] = useState<Feel | null>(null);
  const [note, setNote] = useState("");
  const [sound, setSound] = useState(soundPreference);
  const remaining = useRef(session.drills[0].minutes * 60);
  const audio = useRef<AudioContext | null>(null);
  const [, force] = useState(0);
  const drill = session.drills[index];
  const total = drill.minutes * 60;
  const last = index === session.drills.length - 1;
  const timeUp = remaining.current === 0;

  useEffect(() => {
    remaining.current = session.drills[index].minutes * 60;
    force((n) => n + 1);
  }, [index, session]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    document.body.style.overflow = "hidden";
    return () => {
      window.removeEventListener("keydown", onKey);
      document.body.style.overflow = "";
    };
  }, [onClose]);

  // Keep the screen awake while the clock runs: the phone is on the grass, not in a hand.
  useEffect(() => {
    if (!running) return;
    let lock: { release: () => Promise<void> } | null = null;
    let cancelled = false;
    (navigator as WakeLockNavigator).wakeLock
      ?.request("screen")
      .then((l) => {
        if (cancelled) l.release().catch(() => {});
        else lock = l;
      })
      .catch(() => {});
    return () => {
      cancelled = true;
      lock?.release().catch(() => {});
    };
  }, [running]);

  useEffect(() => () => void audio.current?.close().catch(() => {}), []);

  const chime = useCallback(() => {
    navigator.vibrate?.([160, 90, 160]);
    const ctx = audio.current;
    if (!ctx || !sound) return;
    [0, 0.2].forEach((delay, i) => {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      const start = ctx.currentTime + delay;
      osc.type = "sine";
      osc.frequency.value = i ? 1175 : 880;
      gain.gain.setValueAtTime(0.0001, start);
      gain.gain.exponentialRampToValueAtTime(0.22, start + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.0001, start + 0.32);
      osc.connect(gain).connect(ctx.destination);
      osc.start(start);
      osc.stop(start + 0.34);
    });
  }, [sound]);

  useFrame(
    (dt) => {
      const before = remaining.current;
      remaining.current = Math.max(0, remaining.current - dt);
      force((n) => (n + 1) % 1000);
      if (before > 0 && remaining.current === 0) {
        setRunning(false);
        chime();
      }
    },
    running,
  );

  const toggleClock = () => {
    // Audio can only start from a tap, so the first Start also wakes the speaker.
    if (!audio.current) {
      const Ctx = window.AudioContext ?? (window as AudioWindow).webkitAudioContext;
      if (Ctx) audio.current = new Ctx();
    }
    audio.current?.resume().catch(() => {});
    setRunning((r) => !r);
  };

  const toggleSound = () => {
    setSound((on) => {
      try {
        window.localStorage.setItem(SOUND_KEY, on ? "off" : "on");
      } catch {
        // preference lasts for this visit
      }
      return !on;
    });
  };

  const finish = () => {
    setRunning(false);
    setFinished(true);
    progress.markDone(session.id);
    setEntryId(
      log.add({
        player,
        kind: "session",
        day: todayISO(),
        blockId,
        sessionId: session.id,
        title: session.id === "primer" ? "Match-day primer" : session.title,
        minutes: sessionMinutes(session),
      }),
    );
  };

  const next = () => {
    setRunning(false);
    if (!last) setIndex(index + 1);
    else finish();
  };

  const save = () => {
    if (entryId) log.update(entryId, { feel: feel ?? undefined, note: note.trim() || undefined });
    onClose();
  };

  const mins = Math.floor(Math.ceil(remaining.current) / 60);
  const secs = Math.ceil(remaining.current) % 60;
  const done = 1 - remaining.current / total;
  const upNext = session.drills[index + 1];

  return createPortal(
    <div className="runner" role="dialog" aria-modal="true" aria-label={`${session.title} session`}>
      <div className="runner-top">
        <span className="t-label warm runner-title">{session.id === "primer" ? "Match-day primer" : session.title}</span>
        <span className="row runner-top-actions">
          {!finished && (
            <button type="button" className="runner-sound" aria-pressed={sound} onClick={toggleSound}>
              {sound ? "Chime on" : "Chime off"}
            </button>
          )}
          <button type="button" className="btn-text" onClick={finished ? save : onClose}>
            Close
          </button>
        </span>
      </div>

      {finished ? (
        <div className="runner-body runner-done">
          <span className="check-mark check-mark--big" aria-hidden="true">
            <Check />
          </span>
          <h2 className="t-headline">Session done.</h2>
          <p className="t-lede">Completion is a start. Transfer is the goal.</p>
          <div className="checkin">
            <p className="checkin-q">How did it feel?</p>
            <div className="feel-row" role="radiogroup" aria-label="How did it feel?">
              {FEELS.map((f) => (
                <button key={f.id} type="button" role="radio" aria-checked={feel === f.id} className={`feel ${feel === f.id ? "is-on" : ""}`} onClick={() => setFeel(f.id)}>
                  {f.label}
                </button>
              ))}
            </div>
            <label className="checkin-note">
              <span>One line for yourself, if you like</span>
              <input value={note} onChange={(e) => setNote(e.target.value)} maxLength={80} placeholder="Calling for it early helped" />
            </label>
          </div>
          <button type="button" className="btn btn-cta" onClick={save}>
            Save to your log
          </button>
          <p className="t-small runner-mission">Next match: {cue ? `“${cue}”` : mission}</p>
        </div>
      ) : (
        <div className="runner-body">
          <div className="runner-main">
            <div className="runner-pips" aria-label={`Drill ${index + 1} of ${session.drills.length}`}>
              {session.drills.map((d, i) => (
                <i key={d.name} className={i < index ? "done" : i === index ? "now" : ""} />
              ))}
              <span>
                Drill {index + 1} of {session.drills.length}
              </span>
            </div>
            <DrillDemo demo={drill.demo} label={drill.how} className="runner-demo" />
            <h2 className="t-title runner-name">{drill.name}</h2>
            <p className="t-body runner-how">{drill.how}</p>
            <p className="runner-why">{drill.why}</p>
            <div className="runner-needs">
              {drill.needs.map((n) => (
                <span key={n} className="chip chip--sage">
                  {n}
                </span>
              ))}
            </div>
          </div>

          <div className="runner-side">
            <div className={`runner-clock card ${timeUp ? "is-up" : ""}`}>
              <span className="num runner-time" aria-live="off">
                {timeUp ? "Time!" : `${mins}:${String(secs).padStart(2, "0")}`}
              </span>
              <div className="runner-bar" aria-hidden="true">
                <i style={{ width: `${done * 100}%` }} />
              </div>
              {timeUp ? (
                <button type="button" className="btn btn-cta runner-go" onClick={next}>
                  {last ? "Finish session" : "Next drill"}
                </button>
              ) : (
                <button type="button" className="btn btn-cta runner-go" onClick={toggleClock}>
                  {!running && <span className="play-glyph" aria-hidden="true" />}
                  {running ? "Pause" : remaining.current < total ? "Resume" : "Start"}
                </button>
              )}
            </div>
            <div className="runner-next">
              {!timeUp && (
                <button type="button" className="btn btn-quiet btn-sm" onClick={next}>
                  {last ? "Finish now" : "Skip to next"}
                </button>
              )}
              {upNext && (
                <span className="t-small">
                  Up next: {upNext.name} · {upNext.minutes} min
                </span>
              )}
            </div>
          </div>
        </div>
      )}
    </div>,
    document.body,
  );
}
