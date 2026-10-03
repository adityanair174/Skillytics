import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { decodeTracks } from "../src/data/load";
import { playerView } from "../src/data/match";
import { captionAt, keyMoments, paceOf } from "../src/data/moments";
import { formatSpeed } from "../src/data/trust";
import type { MatchBundle, MatchData, TracksDoc } from "../src/data/types";

const dir = fileURLToPath(new URL("../public/data/game4", import.meta.url));
const bundle = JSON.parse(readFileSync(resolve(dir, "match.json"), "utf8")) as MatchBundle;
const doc = JSON.parse(readFileSync(resolve(dir, "tracks.json"), "utf8")) as TracksDoc;
const { tracks, ball, n } = decodeTracks(doc);
const data: MatchData = { bundle, tracks, byKey: new Map(tracks.map((t) => [t.key, t])), ball, hz: doc.sample_hz, n, base: "" };
const duration = bundle.match.duration_s;

describe("pace zones", () => {
  it("use the pipeline's boundaries", () => {
    expect(paceOf(1.9)).toBe("walk");
    expect(paceOf(2)).toBe("jog");
    expect(paceOf(4)).toBe("run");
    expect(paceOf(6.2)).toBe("sprint");
  });
});

describe.each(bundle.players.map((p) => p.key))("moments for %s", (key) => {
  const view = playerView(data, key);
  if (!view) return;
  const moments = keyMoments(data, view);

  it("sit inside the sample, in time order, with stable unique ids", () => {
    expect(new Set(moments.map((m) => m.id)).size).toBe(moments.length);
    for (let i = 1; i < moments.length; i++) expect(moments[i].start).toBeGreaterThanOrEqual(moments[i - 1].start);
    for (const m of moments) {
      expect(m.start).toBeGreaterThanOrEqual(0);
      expect(m.end).toBeLessThanOrEqual(duration + 3);
      expect(m.end).toBeGreaterThan(m.start);
      expect(m.at).toBeGreaterThanOrEqual(m.start);
      expect(m.at).toBeLessThanOrEqual(m.end);
    }
  });

  it("pass the same gates as the story", () => {
    const families = new Set(view.findings.map((f) => f.family));
    if (!families.has("ball")) expect(moments.some((m) => m.kind === "ball")).toBe(false);
    if (!families.has("intensity")) expect(moments.some((m) => m.kind === "busiest")).toBe(false);
    if (!formatSpeed(view.report.metrics.sustained_top_speed)) expect(moments.some((m) => m.kind === "fastest")).toBe(false);
  });

  it("only use a camera crop taken near the moment", () => {
    for (const m of moments) {
      if (!m.photo) continue;
      const crop = view.report.moments.find((c) => c.src === m.photo);
      expect(crop).toBeTruthy();
      expect(crop!.t).toBeGreaterThanOrEqual(m.start - 1.5);
      expect(crop!.t).toBeLessThanOrEqual(m.end + 1.5);
    }
  });

  it("never leak internal ids into moment text", () => {
    for (const m of moments) expect(`${m.title} ${m.detail}`).not.toMatch(/\bp\d+\b|G:\d|global/);
  });

  it("captions every second of the sample", () => {
    for (let t = 0; t <= duration; t += 5) expect(captionAt(data, view, moments, t).length).toBeGreaterThan(0);
  });
});
