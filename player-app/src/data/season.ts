// An illustrative season so the long-term experience is visible before the data exists.
// Only match 1 is real. Every other point is flagged `illustrative` and must be drawn
// differently (hollow, dashed) and labelled as not the player's data.

export interface SeasonPoint {
  match: number;
  value: number;
  illustrative: boolean;
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function hash(text: string): number {
  let h = 2166136261;
  for (let i = 0; i < text.length; i++) h = Math.imul(h ^ text.charCodeAt(i), 16777619);
  return h >>> 0;
}

/** Work rate (m/min) across twenty matches: a slow climb with honest bad weeks. */
export function illustrativeSeason(playerKey: string, realValue: number | null, matches = 20): SeasonPoint[] {
  const rand = mulberry32(hash(playerKey));
  const start = realValue ?? 68;
  const points: SeasonPoint[] = [{ match: 1, value: start, illustrative: realValue == null }];
  let level = start;
  for (let m = 2; m <= matches; m++) {
    const drift = 0.55 + rand() * 0.5; // the shape of getting better: small, uneven
    const dip = rand() < 0.18 ? -(4 + rand() * 6) : 0; // the months you'd rather not talk about
    level = level + drift + dip * 0.6;
    points.push({ match: m, value: level + (rand() - 0.5) * 5 + dip, illustrative: true });
  }
  return points;
}
