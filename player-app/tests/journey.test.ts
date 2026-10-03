import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { traits } from "../src/data/journey";
import { decodeTracks } from "../src/data/load";
import { playerView } from "../src/data/match";
import type { MatchBundle, MatchData, TracksDoc } from "../src/data/types";

const dir = fileURLToPath(new URL("../public/data/game4", import.meta.url));
const bundle = JSON.parse(readFileSync(resolve(dir, "match.json"), "utf8")) as MatchBundle;
const doc = JSON.parse(readFileSync(resolve(dir, "tracks.json"), "utf8")) as TracksDoc;
const { tracks, ball, n } = decodeTracks(doc);
const data: MatchData = { bundle, tracks, byKey: new Map(tracks.map((t) => [t.key, t])), ball, hz: doc.sample_hz, n, base: "" };

describe.each(bundle.players.map((p) => p.key))("who %s is becoming", (key) => {
  const view = playerView(data, key);
  if (!view) return;
  const list = traits(data, view);

  it("builds every trait from evidence that passed its gate", () => {
    const families = new Set(view.findings.map((f) => f.family));
    for (const t of list) {
      expect(t.light).not.toBe("dark");
      if (t.id.startsWith("ball")) expect(families.has("ball")).toBe(true);
      if (t.id === "big-moments") expect(families.has("intensity")).toBe(true);
      if (t.id === "where") expect(view.report.metrics.movement_heatmap.status).not.toBe("withheld");
      if (t.id === "rhythm") expect(view.report.metrics.speed_zones.status).not.toBe("withheld");
    }
  });

  it("marks at most one trait as the edge, and only a ball trait", () => {
    const edges = list.filter((t) => t.edge);
    expect(edges.length).toBeLessThanOrEqual(1);
    for (const t of edges) expect(t.id.startsWith("ball")).toBe(true);
  });

  it("states its evidence and leaks no internal ids", () => {
    for (const t of list) {
      expect(t.evidence.length).toBeGreaterThan(0);
      expect(`${t.label} ${t.statement} ${t.evidence}`).not.toMatch(/\bp\d+\b|G:\d|global/);
    }
  });
});
