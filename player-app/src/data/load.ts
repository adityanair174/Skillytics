import { matchBase } from "./matches";
import type { Ball, MatchBundle, MatchData, Track, TracksDoc } from "./types";

export function decodeTracks(doc: TracksDoc): { tracks: Track[]; ball: Ball; n: number } {
  const n = doc.ball.length;
  const scale = doc.unit === "dm" ? 0.1 : 1;
  const tracks = doc.entities.map((entity) => {
    const x = new Float32Array(n).fill(Number.NaN);
    const y = new Float32Array(n).fill(Number.NaN);
    entity.track.forEach((point, i) => {
      if (point) {
        x[i] = point[0] * scale;
        y[i] = point[1] * scale;
      }
    });
    return { key: entity.key, role: entity.role, team: entity.team, x, y };
  });
  const ball: Ball = {
    x: new Float32Array(n).fill(Number.NaN),
    y: new Float32Array(n).fill(Number.NaN),
    measured: new Uint8Array(n),
  };
  doc.ball.forEach((point, i) => {
    if (point) {
      ball.x[i] = point[0] * scale;
      ball.y[i] = point[1] * scale;
      ball.measured[i] = point[2];
    }
  });
  return { tracks, ball, n };
}

export async function loadMatch(matchId: string): Promise<MatchData> {
  const base = matchBase(matchId);
  const [bundle, doc] = await Promise.all([
    fetch(`${base}match.json`).then((r) => {
      if (!r.ok) throw new Error(`match.json ${r.status}`);
      return r.json() as Promise<MatchBundle>;
    }),
    fetch(`${base}tracks.json`).then((r) => {
      if (!r.ok) throw new Error(`tracks.json ${r.status}`);
      return r.json() as Promise<TracksDoc>;
    }),
  ]);
  const { tracks, ball, n } = decodeTracks(doc);
  return { bundle, tracks, byKey: new Map(tracks.map((t) => [t.key, t])), ball, hz: doc.sample_hz, n, base };
}

const bundles = new Map<string, Promise<MatchBundle>>();

/** Just a match's summary (match.json): what your season reads, without the much bigger tracks. Once per match. */
export function loadBundle(matchId: string): Promise<MatchBundle> {
  const cached = bundles.get(matchId);
  if (cached) return cached;
  const pending = fetch(`${matchBase(matchId)}match.json`).then((r) => {
    if (!r.ok) throw new Error(`match.json ${r.status}`);
    return r.json() as Promise<MatchBundle>;
  });
  pending.catch(() => bundles.delete(matchId));
  bundles.set(matchId, pending);
  return pending;
}

/** Position at time t (seconds), linearly interpolated; null across real gaps. */
export function positionAt(track: { x: Float32Array; y: Float32Array }, t: number, hz: number): [number, number] | null {
  const s = t * hz;
  const i0 = Math.floor(s);
  const f = s - i0;
  const x0 = track.x[i0];
  const y0 = track.y[i0];
  const x1 = track.x[i0 + 1];
  const y1 = track.y[i0 + 1];
  const has0 = Number.isFinite(x0);
  const has1 = Number.isFinite(x1);
  if (has0 && has1) return [x0 + (x1 - x0) * f, y0 + (y1 - y0) * f];
  if (has0 && f < 0.5) return [x0, y0];
  if (has1 && f >= 0.5) return [x1, y1];
  return null;
}

/** Most recent sighting at or before sample i, with how many samples ago it was. */
export function lastSeen(track: Track, i: number, maxBack: number): { x: number; y: number; ago: number } | null {
  for (let k = 0; k <= maxBack && i - k >= 0; k++) {
    const x = track.x[i - k];
    if (Number.isFinite(x)) return { x, y: track.y[i - k], ago: k };
  }
  return null;
}

/**
 * Display-only smoothing for drawn lines (trails, exposures): a centred moving
 * average over `half` samples each side, only where every sample in the window
 * was seen. Analysis and every shown number always use the raw track.
 */
export function smoothForDisplay(track: { x: Float32Array; y: Float32Array }, half = 2): { x: Float32Array; y: Float32Array } {
  const n = track.x.length;
  const x = new Float32Array(track.x);
  const y = new Float32Array(track.y);
  for (let i = half; i < n - half; i++) {
    let sx = 0;
    let sy = 0;
    let ok = true;
    for (let k = -half; k <= half; k++) {
      const v = track.x[i + k];
      if (!Number.isFinite(v)) {
        ok = false;
        break;
      }
      sx += v;
      sy += track.y[i + k];
    }
    if (ok) {
      x[i] = sx / (2 * half + 1);
      y[i] = sy / (2 * half + 1);
    }
  }
  return { x, y };
}
