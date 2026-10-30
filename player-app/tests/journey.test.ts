import { describe, expect, it } from "vitest";
import { bundle, data } from "./fixture";
import { traits } from "../src/data/journey";
import { playerView } from "../src/data/match";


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
