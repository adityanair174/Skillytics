import { useState } from "react";
import { OTHER_KINDS, useLog } from "../data/log";
import { addDays, todayISO } from "../data/plan";
import { Sheet } from "./Sheet";

// Logging the rest of your football: team training, a kickabout, practice on your own.
// Three taps and it's in.

const MINUTES = [15, 30, 45, 60, 90];

export function LogSheet({ open, onClose, player }: { open: boolean; onClose: () => void; player: string }) {
  const { add } = useLog();
  const [kind, setKind] = useState<string>(OTHER_KINDS[0]);
  const [minutes, setMinutes] = useState(60);
  const [when, setWhen] = useState<0 | -1>(0);
  const [note, setNote] = useState("");

  const save = () => {
    add({ player, kind: "other", day: addDays(todayISO(), when), title: kind, minutes, note: note.trim() || undefined });
    setNote("");
    onClose();
  };

  return (
    <Sheet open={open} onClose={onClose} label="Log other practice">
      <div className="logsheet">
        <p className="picker-title">Log other practice</p>
        <div className="logsheet-group" role="radiogroup" aria-label="What was it?">
          {OTHER_KINDS.map((k) => (
            <button key={k} type="button" role="radio" aria-checked={kind === k} className={`pill ${kind === k ? "is-on" : ""}`} onClick={() => setKind(k)}>
              {k}
            </button>
          ))}
        </div>
        <p className="logsheet-label">How long</p>
        <div className="logsheet-group" role="radiogroup" aria-label="How long?">
          {MINUTES.map((m) => (
            <button key={m} type="button" role="radio" aria-checked={minutes === m} className={`pill ${minutes === m ? "is-on" : ""}`} onClick={() => setMinutes(m)}>
              {m} min
            </button>
          ))}
        </div>
        <p className="logsheet-label">When</p>
        <div className="logsheet-group" role="radiogroup" aria-label="When?">
          {(
            [
              [0, "Today"],
              [-1, "Yesterday"],
            ] as const
          ).map(([value, label]) => (
            <button key={label} type="button" role="radio" aria-checked={when === value} className={`pill ${when === value ? "is-on" : ""}`} onClick={() => setWhen(value)}>
              {label}
            </button>
          ))}
        </div>
        <label className="logsheet-note">
          <span>A note, if you like</span>
          <input value={note} onChange={(e) => setNote(e.target.value)} maxLength={80} placeholder="Played on the left side" />
        </label>
        <button type="button" className="btn btn-cta" onClick={save}>
          Add to your log
        </button>
      </div>
    </Sheet>
  );
}
