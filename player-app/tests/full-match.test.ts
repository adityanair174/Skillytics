import { describe, expect, it } from "vitest";
import { clockTicks, halfLabel, halfWords, isWholeMatch, matchNoun, paceBinS, seenFigure, seenOfWords, spanWords } from "../src/data/duration";
import { computeTerritory, gameArc, territoryStep } from "../src/data/game";
import { playerView } from "../src/data/match";
import { paceBars, paceSeconds } from "../src/data/numbers";
import { buildStory } from "../src/data/story";
import { displayText, formatDistance } from "../src/data/trust";
import type { MatchData } from "../src/data/types";
import { data } from "./fixture";

// The app was built on 90-second samples; pilot matches run 50 minutes or more. These pin what
// a whole match should read like, and that the short samples read exactly as before.

const QF1_S = 1465.6;

/** Game 4, as if its recording had been a whole match (the positions stay the same 90 seconds). */
function asWholeMatch(d: MatchData, seconds = QF1_S): MatchData {
  return { ...d, bundle: { ...d.bundle, match: { ...d.bundle.match, duration_s: seconds } } };
}

/** The territory as it was computed before (a full exponential per cell, three copies of the keyframes). */
function referenceTerritory(d: MatchData) {
  const { field } = d.bundle.match;
  const nx = Math.ceil(field.length_m);
  const ny = Math.ceil(field.width_m);
  const players = d.tracks.filter((t) => t.team === "team_a" || t.team === "team_b");
  const inv = 1 / (2 * 3.2 * 3.2);
  const raw: Float32Array[] = [];
  for (let i = 0; i < d.n; i += 2) {
    const a = new Float32Array(nx * ny);
    const b = new Float32Array(nx * ny);
    for (const p of players) {
      const x = p.x[i];
      if (!Number.isFinite(x)) continue;
      const y = p.y[i];
      const target = p.team === "team_a" ? a : b;
      for (let gy = 0; gy < ny; gy++)
        for (let gx = 0; gx < nx; gx++) {
          const dx = gx + 0.5 - x;
          const dy = gy + 0.5 - y;
          target[gy * nx + gx] += Math.exp(-(dx * dx + dy * dy) * inv);
        }
    }
    const c = new Float32Array(nx * ny);
    for (let k = 0; k < c.length; k++) c[k] = (a[k] - b[k]) / (a[k] + b[k] + 0.15);
    raw.push(c);
  }
  const fwd = raw.map((f) => new Float32Array(f));
  for (let t = 1; t < fwd.length; t++) for (let k = 0; k < fwd[t].length; k++) fwd[t][k] = fwd[t - 1][k] + 0.22 * (raw[t][k] - fwd[t - 1][k]);
  const frames = fwd.map((f) => new Float32Array(f));
  for (let t = frames.length - 2; t >= 0; t--) for (let k = 0; k < frames[t].length; k++) frames[t][k] = frames[t + 1][k] + 0.22 * (fwd[t][k] - frames[t + 1][k]);
  return frames;
}

describe("how long things read", () => {
  it("keeps the short samples in seconds and a whole match in minutes", () => {
    expect(isWholeMatch(90)).toBe(false);
    expect(isWholeMatch(QF1_S)).toBe(true);
    expect(spanWords(90)).toBe("90 seconds");
    expect(spanWords(QF1_S)).toBe("24 minutes");
    expect(spanWords(1219)).toBe("20 minutes");
    expect(seenOfWords(78, 90)).toBe("78 of the 90 seconds");
    expect(seenOfWords(1219, QF1_S)).toBe("20 of the 24 minutes");
    expect(seenFigure(1219, QF1_S)).toEqual({ value: "20", unit: "min", total: "24" });
    expect(matchNoun(90)).toBe("sample");
    expect(matchNoun(QF1_S)).toBe("match");
  });

  it("names the halves of the recording, never the referee's halves", () => {
    expect(halfWords(90, "first")).toBe("first 45 seconds");
    expect(halfWords(QF1_S, "last")).toBe("last 12 minutes");
    expect(halfLabel(90, "first")).toBe("First 45 s");
    expect(halfLabel(QF1_S, "last")).toBe("Last 12 min");
  });

  it("ticks a time axis at round steps that fit a phone", () => {
    expect(clockTicks(90)).toEqual([0, 30, 60, 90]);
    expect(clockTicks(QF1_S)).toEqual([0, 300, 600, 900, 1200]);
    expect(clockTicks(3600)).toEqual([0, 900, 1800, 2700, 3600]);
    for (const d of [45, 90, 600, QF1_S, 3000, 3600, 5400]) expect(clockTicks(d).length).toBeLessThanOrEqual(6);
  });
});

describe("pace bars", () => {
  const view = playerView(data, "p8");
  if (!view) throw new Error("fixture player p8 missing");

  it("are one a second for a sample, exactly as before", () => {
    const d = data.bundle.match.duration_s;
    expect(paceBinS(d)).toBe(1);
    const bars = paceBars(view.analysis.speed, data.hz, d, 1);
    const before = paceSeconds(view.analysis.speed, data.hz, d);
    expect(bars.map((b) => [b.t, b.speed])).toEqual(before.map((b) => [b.t, b.speed]));
    expect(bars.every((b) => b.dur === 1)).toBe(true);
  });

  it("are about 180 for a whole match, the last one partial, gaps kept", () => {
    const n = Math.round(QF1_S * 10);
    const speed = new Float32Array(n).fill(3);
    for (let i = 3000; i < 3600; i++) speed[i] = Number.NaN;
    const bin = paceBinS(QF1_S);
    expect(bin).toBe(10);
    const bars = paceBars(speed, 10, QF1_S, bin);
    expect(bars.length).toBe(147);
    expect(bars[bars.length - 1].dur).toBeCloseTo(5.6, 1);
    expect(bars[31].speed).toBeNull();
    expect(bars[0].speed).toBeCloseTo(3);
    expect(paceBinS(3600)).toBe(20);
  });
});

describe("territory on a whole match", () => {
  it("draws the same blankets as before on a short sample", () => {
    const now = computeTerritory(data);
    const before = referenceTerritory(data);
    expect(now.hz).toBe(5);
    expect(now.frames.length).toBe(before.length);
    let worst = 0;
    now.frames.forEach((f, t) => {
      for (let k = 0; k < f.length; k++) worst = Math.max(worst, Math.abs(f[k] - before[t][k]));
    });
    expect(worst).toBeLessThan(1e-4);
  });

  it("keeps one keyframe a second for a whole match, and still reads the game's shape", () => {
    const whole = asWholeMatch(data);
    expect(territoryStep(whole)).toBe(10);
    const t = computeTerritory(whole);
    expect(t.hz).toBe(1);
    expect(t.frames.length).toBe(Math.ceil(data.n / 10));
    expect(["lost-grip", "took-over", "held", "chased", "level"]).toContain(gameArc(whole, "team_b").kind);
  });
});

describe("distance over a kilometre", () => {
  it("keeps its own unit in words instead of being read as metres", () => {
    const km = formatDistance({ status: "available", value: 2270.7, unit: "m", user_message: null, reason_codes: [] });
    expect(km && displayText(km)).toBe("2.27 km");
    const about = formatDistance({ status: "directional", value: 2270.7, unit: "m", user_message: null, reason_codes: [] });
    expect(about && displayText(about)).toBe("about 2270 m");
  });

  it("tells a measured whole-match distance in km and in lengths of the real pitch", () => {
    const view = playerView(data, "p8");
    if (!view) throw new Error("fixture player p8 missing");
    const measured = { ...view.report.metrics.distance, status: "available" as const, value: 2270.7 };
    const report = { ...view.report, metrics: { ...view.report.metrics, distance: measured } };
    const rhythm = buildStory(data, { ...view, report }).find((f) => f.kind === "rhythm");
    expect(rhythm?.sub).toBe("2.27 km: about 61 lengths of this pitch.");
  });
});
