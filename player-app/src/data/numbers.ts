import { type Pace, paceOf } from "./moments";
import type { Frame } from "./story";

// Your numbers, read like a sentence before they're read like numbers: the line on top
// comes from the story's own words (so the page and the story never disagree), the pace
// strip is your match one bar at a time (a second a bar for a 90-second sample, about 180
// bars for a whole match), and top speed sits on the pipeline's own walk / jog / run /
// sprint boundaries, the one documented yardstick that needs no other player to make a
// number mean something.

/** The pipeline's zone boundaries (2 / 4 / 6 m/s) in km/h, and the end of the scale. */
export const ZONE_KMH = { jog: 7.2, run: 14.4, sprint: 21.6, max: 28 } as const;

/** The one sentence over the numbers, or null when the story has no where or rhythm frame. */
export function numbersRead(frames: Frame[]): { lead: string; lit: string } | null {
  const where = frames.find((f) => f.kind === "where");
  const found = frames.find((f) => f.kind === "rhythm");
  // without a pace mix the rhythm frame only says "your pace, second by second": not a read
  const rhythm = found && found.short !== "Your pace" ? found : null;
  if (where && rhythm) return { lead: `${where.short}. ${rhythm.lead}`, lit: rhythm.lit };
  if (rhythm) return { lead: rhythm.lead, lit: rhythm.lit };
  if (where) return { lead: where.lead, lit: where.lit };
  return null;
}

export interface PaceSecond {
  t: number;
  /** seconds this bar covers: 1 for a sample, more for a whole match (data/duration.ts paceBinS) */
  dur: number;
  /** mean m/s over the bar, null when the cameras had you for less than half of it */
  speed: number | null;
  pace: Pace | null;
}

/** Your pace in bars of `bin` seconds: a gap stays a gap. */
export function paceBars(speed: Float32Array, hz: number, duration: number, bin = 1): PaceSecond[] {
  const out: PaceSecond[] = [];
  for (let s = 0; s < Math.floor(duration); s += bin) {
    const end = Math.min(duration, s + bin);
    const from = Math.round(s * hz);
    const to = Math.min(speed.length, Math.round(end * hz));
    let sum = 0;
    let k = 0;
    for (let i = from; i < to; i++) {
      if (Number.isFinite(speed[i])) {
        sum += speed[i];
        k += 1;
      }
    }
    const mean = k > 0 && k >= (to - from) / 2 ? sum / k : null;
    out.push({ t: s, dur: end - s, speed: mean, pace: mean === null ? null : paceOf(mean) });
  }
  return out;
}

/** Your pace one second at a time: a gap stays a gap. */
export function paceSeconds(speed: Float32Array, hz: number, duration: number): PaceSecond[] {
  return paceBars(speed, hz, duration, 1);
}

/** A tidy end for a scale that has to fit both values with room to spare. */
export function scaleMax(...values: number[]): number {
  const top = Math.max(1, ...values) * 1.25;
  const step = top > 100 ? 20 : top > 40 ? 10 : 5;
  return Math.ceil(top / step) * step;
}
