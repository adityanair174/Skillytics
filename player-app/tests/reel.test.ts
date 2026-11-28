import { describe, expect, it } from "vitest";
import { playerView } from "../src/data/match";
import { allMoments, keyMoments, nearBallMoments, runMoments } from "../src/data/moments";
import { REEL_MAX, clipFor, reelItems, reelLength } from "../src/data/reel";
import { type Cam, type Footage, autoCameras } from "../src/data/replay";
import { movementShown } from "../src/data/trust";
import type { MatchData, Track } from "../src/data/types";
import { bundle, data } from "./fixture";

/** Game 4 played back to back `times` over: a longer match with the same football in it. */
function tiled(d: MatchData, times: number): MatchData {
  const rep = (a: Float32Array) => {
    const out = new Float32Array(a.length * times);
    for (let k = 0; k < times; k++) out.set(a, k * a.length);
    return out;
  };
  const tracks: Track[] = d.tracks.map((t) => ({ ...t, x: rep(t.x), y: rep(t.y) }));
  const measured = new Uint8Array(d.ball.measured.length * times);
  for (let k = 0; k < times; k++) measured.set(d.ball.measured, k * d.ball.measured.length);
  return {
    ...d,
    tracks,
    byKey: new Map(tracks.map((t) => [t.key, t])),
    ball: { x: rep(d.ball.x), y: rep(d.ball.y), measured },
    n: d.n * times,
    bundle: { ...d.bundle, match: { ...d.bundle.match, duration_s: d.bundle.match.duration_s * times } },
  };
}

const long = tiled(data, 8);

describe.each(bundle.players.map((p) => p.key))("more moments for %s", (key) => {
  const view = playerView(long, key);
  if (!view) return;
  const all = allMoments(long, view);
  const duration = long.bundle.match.duration_s;

  it("keep every key moment, add more in time order, ids unique", () => {
    const ids = all.map((m) => m.id);
    expect(new Set(ids).size).toBe(ids.length);
    for (const m of keyMoments(long, view)) expect(ids).toContain(m.id);
    for (let i = 1; i < all.length; i++) expect(all[i].start).toBeGreaterThanOrEqual(all[i - 1].start);
    for (const m of all) {
      expect(m.start).toBeGreaterThanOrEqual(0);
      expect(m.end).toBeLessThanOrEqual(duration);
      expect(m.at).toBeGreaterThanOrEqual(m.start);
      expect(m.at).toBeLessThanOrEqual(m.end);
    }
  });

  it("only add runs and ball moments for a player whose movement shows", () => {
    if (!movementShown(view.report)) expect(all.some((m) => m.kind === "run" || m.kind === "near-ball")).toBe(false);
  });

  it("pick runs at running pace or faster, from stretches seen whole", () => {
    for (const m of all.filter((x) => x.kind === "run")) {
      const i = Math.round(m.at * long.hz);
      let held = 0;
      for (let k = i - 5; k < i + 5; k++) held += view.analysis.speed[k] / 10;
      expect(held).toBeGreaterThanOrEqual(3.9);
      for (let k = i - 20; k <= i + 20; k++) expect(Number.isFinite(view.analysis.speed[k])).toBe(true);
    }
  });

  it("pick ball moments where the ball really came within a couple of metres, and never claim a touch", () => {
    for (const m of all.filter((x) => x.kind === "near-ball")) {
      let closest = Number.POSITIVE_INFINITY;
      for (let i = Math.round(m.start * long.hz); i <= Math.round(m.end * long.hz); i++) {
        const d = Math.hypot(view.track.x[i] - long.ball.x[i], view.track.y[i] - long.ball.y[i]);
        if (Number.isFinite(d)) closest = Math.min(closest, d);
      }
      expect(closest).toBeLessThanOrEqual(2.5);
    }
    for (const m of all) expect(`${m.title} ${m.detail}`).not.toMatch(/\btouch(es)?\b|\bpass(es)?\b|\btackles?\b|\bp\d+\b/i);
  });

  it("keep extra moments apart from each other", () => {
    for (const kind of ["run", "near-ball"] as const) {
      const ats = all.filter((m) => m.kind === kind).map((m) => m.at);
      for (let i = 1; i < ats.length; i++) for (let j = 0; j < i; j++) expect(Math.abs(ats[i] - ats[j])).toBeGreaterThanOrEqual(20);
    }
  });
});

describe("a 90-second sample", () => {
  it("keeps its key moments and adds only a couple more", () => {
    const view = playerView(data, "p8")!;
    const key = keyMoments(data, view).map((m) => m.id);
    const all = allMoments(data, view).map((m) => m.id);
    for (const id of key) expect(all).toContain(id);
    expect(all.length - key.length).toBeLessThanOrEqual(3);
  });
});

describe("a whole match", () => {
  it("finds runs and ball moments that a 90-second sample can't hold", () => {
    const view = playerView(long, "p8")!;
    expect(allMoments(long, view).some((m) => m.kind === "run" || m.kind === "near-ball")).toBe(true);
    // on their own, with nothing taken: p14 runs (about 4.2 m/s held for a second), the ball comes to p8
    expect(runMoments(long, playerView(long, "p14")!, []).length).toBeGreaterThan(0);
    expect(nearBallMoments(long, view, []).length).toBeGreaterThan(0);
  });
});

describe("your highlights", () => {
  const view = playerView(data, "p8")!;
  const moments = allMoments(data, view);
  const duration = data.bundle.match.duration_s;

  it("play at most eight moments, in match order, a few seconds each, never on top of each other", () => {
    const items = reelItems(allMoments(long, playerView(long, "p8")!), null, long.bundle.match.duration_s);
    expect(items.length).toBeGreaterThan(0);
    expect(items.length).toBeLessThanOrEqual(REEL_MAX);
    for (let i = 0; i < items.length; i++) {
      const it = items[i];
      expect(it.end - it.start).toBeGreaterThanOrEqual(1);
      expect(it.end - it.start).toBeLessThanOrEqual(8);
      if (i) expect(it.start).toBeGreaterThanOrEqual(items[i - 1].start);
    }
  });

  it("put your edge's moments in, and a repeated ball pattern at most twice", () => {
    const items = reelItems(moments, null, duration);
    expect(items.some((i) => i.moment.edge)).toBe(true);
    const counts = new Map<string, number>();
    for (const i of items.filter((x) => x.moment.kind === "ball")) counts.set(i.moment.title, (counts.get(i.moment.title) ?? 0) + 1);
    for (const c of counts.values()) expect(c).toBeLessThanOrEqual(2);
  });

  it("start a little before each moment's key second", () => {
    for (const m of moments) {
      const c = clipFor(m, duration);
      expect(c.start).toBeLessThanOrEqual(m.at);
      expect(c.end).toBeGreaterThan(m.at);
    }
  });

  it("leave out moments the cameras barely saw you in", () => {
    // the player is only in view for the second half of the sample
    const n = data.n;
    const boxes: Record<Cam, Int16Array> = { left: new Int16Array(4 * n).fill(-1), right: new Int16Array(4 * n).fill(-1) };
    for (let i = Math.floor(n / 2); i < n; i++) boxes.left.set([800, 500, 830, 560], 4 * i);
    const footage: Footage = { hz: data.hz, frame: [1920, 1080], src: { left: "", right: "" }, label: { left: "", right: "" }, boxes, auto: autoCameras(boxes, n, [1920, 1080]), n };
    const items = reelItems(moments, footage, duration);
    for (const i of items) expect(i.end).toBeGreaterThan(duration / 2);
  });

  it("say what they hold", () => {
    const items = reelItems(moments, null, duration);
    expect(reelLength(items)).toMatch(/^\d+ moments? · about \d+ (s|min)$/);
  });
});
