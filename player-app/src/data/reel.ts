import { seenShare } from "../lib/followcam";
import type { KeyMoment, MomentKind } from "./moments";
import type { Footage } from "./replay";

// Your highlights: the moments of yours worth watching again, cut to a few seconds each and
// played in the real footage with the follow-cam. Chosen by what they say about your game
// (your edge's moments first), then put back in match order so they play like the match did.

export interface ReelItem {
  moment: KeyMoment;
  /** the stretch of footage to play */
  start: number;
  end: number;
}

export const REEL_MAX = 8;
/** each highlight plays at most this long, and at least this long (s) */
const MAX_LEN = 8;
const MIN_LEN = 4;
/** start this long before the moment's key second (s) */
const LEAD = 1.6;
/** a highlight needs the cameras on you for at least this share of it */
const MIN_SEEN = 0.5;
/** the same repeated ball pattern plays at most this many times */
const MAX_REPEATS = 2;

const RANK: Record<MomentKind, number> = { ball: 5, fastest: 1, "near-ball": 2, run: 3, busiest: 4, turn: 6 };
const rankOf = (m: KeyMoment) => (m.kind === "ball" && m.edge ? 0 : RANK[m.kind]);

/** The stretch to play for one moment: a little before its key second, a few seconds long. */
export function clipFor(m: KeyMoment, duration: number): { start: number; end: number } {
  const start = Math.max(0, Math.max(m.start - 0.5, m.at - LEAD));
  let end = Math.min(duration, m.end + 0.5, start + MAX_LEN);
  if (end - start < MIN_LEN) end = Math.min(duration, start + MIN_LEN);
  return { start, end };
}

const overlap = (a: { start: number; end: number }, b: { start: number; end: number }) =>
  Math.max(0, Math.min(a.end, b.end) - Math.max(a.start, b.start)) / Math.max(1e-6, Math.min(a.end - a.start, b.end - b.start));

/** Up to REEL_MAX highlights in match order, or none when there's nothing of you to show. */
export function reelItems(moments: KeyMoment[], footage: Footage | null, duration: number): ReelItem[] {
  const repeats = new Map<string, number>();
  const picked: ReelItem[] = [];
  const candidates = [...moments].sort((a, b) => rankOf(a) - rankOf(b) || a.start - b.start);
  for (const moment of candidates) {
    if (picked.length >= REEL_MAX) break;
    const clip = clipFor(moment, duration);
    if (clip.end - clip.start < 1) continue;
    if (footage && seenShare(footage, clip.start, clip.end) < MIN_SEEN) continue;
    if (moment.kind === "ball") {
      const seen = repeats.get(moment.title) ?? 0;
      if (seen >= MAX_REPEATS) continue;
      repeats.set(moment.title, seen + 1);
    }
    if (picked.some((p) => overlap(p, clip) > 0.5)) continue;
    picked.push({ moment, ...clip });
  }
  return picked.sort((a, b) => a.start - b.start);
}

/** "6 moments · about 40 s": what the highlights hold, for the card that opens them. */
export function reelLength(items: ReelItem[]): string {
  const seconds = items.reduce((sum, i) => sum + (i.end - i.start), 0);
  const length = seconds < 60 ? `about ${Math.max(10, Math.round(seconds / 5) * 5)} s` : `about ${Math.round(seconds / 60)} min`;
  return `${items.length} ${items.length === 1 ? "moment" : "moments"} · ${length}`;
}
