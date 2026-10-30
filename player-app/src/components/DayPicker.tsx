import { dayLabel, dayNumber, todayISO, weekday } from "../data/plan";
import { Sheet } from "./Sheet";

// Picking a day is one tap: the days that make sense, laid out like a calendar strip.

export function DayPicker({
  open,
  title,
  note,
  days,
  selected,
  onPick,
  onClose,
  noneLabel,
}: {
  open: boolean;
  title: string;
  note?: string;
  days: string[];
  selected: string | null;
  onPick: (day: string | null) => void;
  onClose: () => void;
  noneLabel?: string;
}) {
  const today = todayISO();
  return (
    <Sheet open={open} onClose={onClose} label={title}>
      <div className="picker">
        <p className="picker-title">{title}</p>
        {note && <p className="t-small">{note}</p>}
        <div className="picker-days">
          {days.map((day) => {
            const label = dayLabel(day, today);
            const named = label === "Today" || label === "Tomorrow";
            return (
              <button
                key={day}
                type="button"
                className={`picker-day ${day === selected ? "is-on" : ""}`}
                aria-pressed={day === selected}
                onClick={() => {
                  onPick(day);
                  onClose();
                }}
              >
                <span>{weekday(day)}</span>
                <strong>{dayNumber(day)}</strong>
                {named && <small>{label}</small>}
              </button>
            );
          })}
        </div>
        {noneLabel && (
          <button
            type="button"
            className="btn btn-quiet btn-sm picker-none"
            onClick={() => {
              onPick(null);
              onClose();
            }}
          >
            {noneLabel}
          </button>
        )}
      </div>
    </Sheet>
  );
}
