// The footage layer for the Living Replay: the two camera clips and where each player is
// in them. Exported separately (scripts/export_replay.py) because it is real footage of
// real players: when it isn't on this device, the replay falls back to the pitch view.

export type Cam = "left" | "right";
export const CAMS: Cam[] = ["left", "right"];

export interface ReplayDoc {
  schema: string;
  hz: number;
  frame: [number, number];
  cameras: Record<Cam, { src: string; label: string }>;
  players: Record<string, Record<Cam, number[]>>;
}

export interface Footage {
  hz: number;
  frame: [number, number];
  src: Record<Cam, string>;
  label: Record<Cam, string>;
  /** flat [x0, y0, x1, y1] per sample, -1 where that camera has no box */
  boxes: Record<Cam, Int16Array>;
  /** the camera that sees the player best at each sample, steadied so it doesn't flicker */
  auto: (Cam | null)[];
  n: number;
}

export type Box = [number, number, number, number];

/** Where a "Show me" goes: the edge's own moments, moments by id, or windows with a caption. */
export function replayHref(matchId: string, q: { moments?: string[]; windows?: { start: number; end: number }[]; label?: string; t?: number; edge?: boolean }): string {
  const params = new URLSearchParams();
  if (q.edge) params.set("edge", "1");
  else if (q.moments?.length) params.set(q.moments.length > 1 ? "ms" : "m", q.moments.join(","));
  else if (q.windows?.length) {
    params.set("w", q.windows.map((w) => `${w.start.toFixed(1)}-${w.end.toFixed(1)}`).join(","));
    if (q.label) params.set("label", q.label);
  } else if (q.t !== undefined) params.set("t", q.t.toFixed(1));
  return `/replay/${matchId}?${params.toString()}`;
}

export async function loadFootage(base: string, playerKey: string): Promise<Footage | null> {
  try {
    const res = await fetch(`${base}replay.json`);
    if (!res.ok) return null;
    const doc = (await res.json()) as ReplayDoc;
    const mine = doc.players[playerKey];
    if (!mine) return null;
    const boxes = { left: Int16Array.from(mine.left), right: Int16Array.from(mine.right) };
    const n = boxes.left.length / 4;
    return {
      hz: doc.hz,
      frame: doc.frame,
      src: { left: `${base}${doc.cameras.left.src}`, right: `${base}${doc.cameras.right.src}` },
      label: { left: doc.cameras.left.label, right: doc.cameras.right.label },
      boxes,
      auto: autoCameras(boxes, n, doc.frame),
      n,
    };
  } catch {
    return null;
  }
}

function boxScore(b: Int16Array, i: number, frame: [number, number]): number {
  if (b[4 * i] < 0) return 0;
  const [x0, y0, x1, y1] = [b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]];
  const touchesEdge = x0 < 12 || x1 > frame[0] - 12 || y1 > frame[1] - 6;
  return (y1 - y0) * (touchesEdge ? 0.45 : 1);
}

/** Prefer the camera with the bigger, unclipped view; only switch after 0.8 s of clear preference. */
export function autoCameras(boxes: Record<Cam, Int16Array>, n: number, frame: [number, number], hold = 8): (Cam | null)[] {
  const out: (Cam | null)[] = new Array(n).fill(null);
  let current: Cam | null = null;
  let streak = 0;
  for (let i = 0; i < n; i++) {
    const l = boxScore(boxes.left, i, frame);
    const r = boxScore(boxes.right, i, frame);
    const preferred: Cam | null = l === 0 && r === 0 ? null : l >= r ? "left" : "right";
    if (!preferred) {
      out[i] = null;
      continue;
    }
    if (!current || boxes[current][4 * i] < 0) {
      current = preferred;
      streak = 0;
    } else if (preferred !== current) {
      streak += 1;
      if (streak >= hold) {
        current = preferred;
        streak = 0;
      }
    } else streak = 0;
    out[i] = current;
  }
  return out;
}

/** The player's box at time t in one camera, eased between samples; null when it can't see them. */
export function boxAt(b: Int16Array, t: number, hz: number): Box | null {
  const n = b.length / 4;
  const f = t * hz;
  const i = Math.max(0, Math.min(n - 1, Math.floor(f)));
  const j = Math.min(n - 1, i + 1);
  const has = (k: number) => b[4 * k] >= 0;
  const at = (k: number): Box => [b[4 * k], b[4 * k + 1], b[4 * k + 2], b[4 * k + 3]];
  if (has(i) && has(j)) {
    const u = f - i;
    const a = at(i);
    const c = at(j);
    return [a[0] + (c[0] - a[0]) * u, a[1] + (c[1] - a[1]) * u, a[2] + (c[2] - a[2]) * u, a[3] + (c[3] - a[3]) * u];
  }
  if (has(i)) return at(i);
  if (has(j) && f - i > 0.5) return at(j);
  return null;
}
