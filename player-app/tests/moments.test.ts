import { describe, expect, it } from "vitest";
import { bundle, data } from "./fixture";
import { playerView } from "../src/data/match";
import { captionAt, groupMoments, keyMoments, paceOf } from "../src/data/moments";
import { formatSpeed } from "../src/data/trust";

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

  it("group into cards that cover every moment once, your edge first", () => {
    const groups = groupMoments(moments);
    expect(groups.flatMap((g) => g.moments.map((m) => m.id)).sort()).toEqual(moments.map((m) => m.id).sort());
    expect(new Set(groups.map((g) => g.id)).size).toBe(groups.length);
    for (const g of groups) {
      expect(g.id).toBe(g.moments[0].id);
      for (const m of g.moments) expect([m.kind, m.title]).toEqual([g.kind, g.title]);
      if (g.kind !== "ball") expect(g.moments).toHaveLength(1);
      for (let i = 1; i < g.moments.length; i++) expect(g.moments[i].start).toBeGreaterThanOrEqual(g.moments[i - 1].start);
    }
    const firstPlain = groups.findIndex((g) => !g.edge);
    if (firstPlain >= 0) expect(groups.slice(firstPlain).some((g) => g.edge)).toBe(false);
    const plain = groups.filter((g) => !g.edge);
    for (let i = 1; i < plain.length; i++) expect(plain[i].moments[0].start).toBeGreaterThanOrEqual(plain[i - 1].moments[0].start);
  });

  it("captions every second of the sample", () => {
    for (let t = 0; t <= duration; t += 5) expect(captionAt(data, view, moments, t).length).toBeGreaterThan(0);
  });
});

describe("Arjun's moments as cards", () => {
  it("turn eight moments into five, the repeats counted once", () => {
    const view = playerView(data, "p8")!;
    const groups = groupMoments(keyMoments(data, view));
    expect(groups.map((g) => [g.title, g.moments.length, g.edge])).toEqual([
      ["Ball near, you stayed central", 3, true],
      ["Ball far, you went with it", 2, false],
      ["Your busiest fifteen seconds", 1, false],
      ["Your fastest second", 1, false],
      ["The game turned", 1, false],
    ]);
  });
});
