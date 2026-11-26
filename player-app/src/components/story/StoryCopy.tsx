import { type CSSProperties, Fragment, useEffect, useRef, useState } from "react";
import type { Flaps as FlapsSpec, StoryBeat, StoryScene } from "../../data/storyScenes";
import { linesAt } from "../../data/storyScenes";

// The words of a story beat. Lines rise out of a mask one word at a time, and stay while
// the scene builds; the next scene's words replace them on the cut.

function Words({ text, delay = 0 }: { text: string; delay?: number }) {
  const words = text.split(/\s+/).filter(Boolean);
  return (
    <>
      {words.map((word, i) => (
        <Fragment key={i}>
          <span className="cs-w" style={{ "--i": i, "--d": `${delay}ms` } as CSSProperties}>
            <span>{word}</span>
          </span>
          {i < words.length - 1 ? " " : null}
        </Fragment>
      ))}
    </>
  );
}

export function StoryCopy({ scene, beat, leaving }: { scene: StoryScene; beat: number; leaving: boolean }) {
  const lines = linesAt(scene, beat);
  const kicker = lines.find((l) => l.part === "kicker");
  const sub = lines.find((l) => l.part === "sub");
  const serif = lines.filter((l) => l.part === "lead" || l.part === "lit");
  return (
    <div className={`cs-copy${leaving ? " is-leaving" : ""}`} aria-live="polite">
      {kicker && (
        <p key={`k${kicker.beat}${kicker.text}`} className="cs-kicker">
          <Words text={kicker.text} />
        </p>
      )}
      {serif.length > 0 && (
        <h1 className="cs-lead">
          {serif.map((l) => (
            <span key={`${l.beat}${l.part}`} className={l.part === "lit" ? "cs-lit" : "cs-lead-line"}>
              <Words text={l.text} delay={l.part === "lit" && l.beat === beat && serif.some((o) => o.part === "lead" && o.beat === beat) ? 260 : 0} />
            </span>
          ))}
        </h1>
      )}
      {sub && (
        <p key={`s${sub.beat}`} className="cs-sub">
          {sub.text}
        </p>
      )}
    </div>
  );
}

/** One number for a beat. Counted up while the beat builds; a slam lands it at once. */
export function BigNumber({ big, valueRef }: { big: NonNullable<StoryBeat["big"]>; valueRef: React.RefObject<HTMLSpanElement | null> }) {
  const final = big.decimals ? big.value.toFixed(big.decimals) : Math.round(big.value).toLocaleString("en-GB");
  return (
    <div className={`cs-big${big.slam ? " is-slam" : ""}`}>
      {big.qualifier && <span className="cs-big-q">{big.qualifier}</span>}
      <span ref={valueRef} className="cs-big-n" data-final={final}>
        {big.slam ? final : "0"}
      </span>
      <span className="cs-big-u">{big.unit}</span>
    </div>
  );
}

const GLYPHS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";

/** A split-flap board, the kind that hangs over a stand: each tile clatters to its letter. */
export function Flaps({ flaps, reduced }: { flaps: FlapsSpec; reduced: boolean }) {
  const target = flaps.value;
  const [shown, setShown] = useState(() => (reduced ? target : target.replace(/[^ ]/g, " ")));
  const [flipping, setFlipping] = useState<boolean[]>(() => Array.from(target, () => false));
  const timers = useRef<number[]>([]);
  useEffect(() => {
    if (reduced) {
      setShown(target);
      return;
    }
    const chars = Array.from(target);
    const current = chars.map(() => " ");
    chars.forEach((ch, i) => {
      if (ch === " ") return;
      const flips = 5 + Math.round(i * 1.4);
      for (let f = 0; f <= flips; f++) {
        timers.current.push(
          window.setTimeout(
            () => {
              current[i] = f === flips ? ch : GLYPHS[Math.floor(Math.random() * GLYPHS.length)];
              setShown(current.join(""));
              setFlipping((prev) => prev.map((v, k) => (k === i ? f % 2 === 0 : v)));
            },
            120 + i * 40 + f * 52,
          ),
        );
      }
    });
    const pending = timers.current;
    return () => {
      pending.forEach((t) => window.clearTimeout(t));
      timers.current = [];
    };
  }, [target, reduced]);
  return (
    <div className={`cs-flaps cs-flaps--${flaps.tone}`} role="img" aria-label={`${flaps.label}: ${target}`}>
      <span className="cs-flaps-label">{flaps.label}</span>
      <span className="cs-flaps-row">
        {Array.from(shown).map((ch, i) =>
          target[i] === " " ? (
            <span key={i} className="cs-flap-gap" />
          ) : (
            <span key={i} className={`cs-flap${flipping[i] ? " is-flip" : ""}`}>
              {ch}
            </span>
          ),
        )}
      </span>
    </div>
  );
}

/** Walk, jog, run, sprint as one bar that fills in. */
export function Zones({ zones }: { zones: NonNullable<StoryBeat["zones"]> }) {
  return (
    <div className="cs-zones">
      <div className="cs-zones-bar">
        {zones.map((z, i) => (
          <i key={z.zone} className={`cs-zone cs-zone--${z.zone}`} style={{ "--w": `${z.share}%`, "--i": i } as CSSProperties} />
        ))}
      </div>
      <div className="cs-zones-key">
        {zones.map((z) => (
          <span key={z.zone}>
            <i className={`cs-zone-dot cs-zone--${z.zone}`} />
            {z.zone.charAt(0).toUpperCase() + z.zone.slice(1)} {z.share}%
          </span>
        ))}
      </div>
    </div>
  );
}
