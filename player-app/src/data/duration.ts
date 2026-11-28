// How long things read. A whole match reads in minutes and its two halves are minutes too;
// the short samples (90 seconds of Game 4) keep their seconds. Every screen asks here, so a
// 50-minute pilot match never says "a 3000-second sample" or "the first 45 seconds".

/** From this long, a recording is a match: minutes, "the match", halves in minutes. */
export const WHOLE_MATCH_S = 150;

export const isWholeMatch = (seconds: number): boolean => seconds >= WHOLE_MATCH_S;

/** "24 minutes", "1 minute", or "90 seconds". */
export function spanWords(seconds: number, whole = isWholeMatch(seconds)): string {
  if (whole) {
    const m = Math.max(1, Math.round(seconds / 60));
    return `${m} minute${m === 1 ? "" : "s"}`;
  }
  const s = Math.round(seconds);
  return `${s} second${s === 1 ? "" : "s"}`;
}

/** "20 of the 24 minutes" or "78 of the 90 seconds": both numbers in the match's unit. */
export function seenOfWords(seen: number, duration: number): string {
  if (isWholeMatch(duration)) return `${Math.round(seen / 60)} of the ${Math.round(duration / 60)} minutes`;
  return `${Math.round(seen)} of the ${Math.round(duration)} seconds`;
}

/** The number and unit for a compact "seen" figure: { value: "20", unit: "min" } or { value: "78", unit: "s" }. */
export function seenFigure(seen: number, duration: number): { value: string; unit: "min" | "s"; total: string } {
  if (isWholeMatch(duration)) return { value: String(Math.round(seen / 60)), unit: "min", total: String(Math.round(duration / 60)) };
  return { value: String(Math.round(seen)), unit: "s", total: String(Math.round(duration)) };
}

/** "match" for a whole match, "sample" for a short one. */
export const matchNoun = (duration: number): "match" | "sample" => (isWholeMatch(duration) ? "match" : "sample");

/**
 * The two halves of what was recorded, in words: "first 12 minutes" / "last 12 minutes", or
 * "first 45 seconds" / "last 45 seconds". Never "first half": the recording is split at its
 * middle, which is not necessarily the referee's half-time.
 */
export function halfWords(duration: number, which: "first" | "last"): string {
  const half = duration / 2;
  return `${which} ${spanWords(half, isWholeMatch(duration))}`;
}

/** The same, for a button: "First 12 min" / "Last 45 s". */
export function halfLabel(duration: number, which: "first" | "last"): string {
  const half = duration / 2;
  const word = which === "first" ? "First" : "Last";
  return isWholeMatch(duration) ? `${word} ${Math.max(1, Math.round(half / 60))} min` : `${word} ${Math.round(half)} s`;
}

const TICK_STEPS = [15, 30, 60, 120, 300, 600, 900, 1200, 1800];

/** Clock ticks for a time axis at a round step, never more than `max` labels (0:30s for a sample, 5 or 15 minutes for a match). */
export function clockTicks(duration: number, max = 6): number[] {
  const step = TICK_STEPS.find((s) => Math.floor(duration / s) + 1 <= max) ?? TICK_STEPS[TICK_STEPS.length - 1];
  const out: number[] = [];
  for (let t = 0; t <= duration + 1e-6; t += step) out.push(t);
  return out;
}

/** Seconds per pace bar: one a second for a sample, about 180 bars for a whole match (10 s each for 24 minutes). */
export function paceBinS(duration: number): number {
  if (!isWholeMatch(duration)) return 1;
  return Math.max(5, Math.ceil(duration / 180 / 5) * 5);
}
