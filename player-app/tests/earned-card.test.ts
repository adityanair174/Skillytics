import { describe, expect, it } from "vitest";
import { bundle, data } from "./fixture";
import { cardContent } from "../src/components/PlayerCard";
import { playerView } from "../src/data/match";
import { defaultPassport } from "../src/data/passport";
import { TIERS, platesFor, tierIndex, tierLine } from "../src/data/tiers";
import { heatFor } from "../src/lib/heat";
import { LEVELS, RELIEF_HEIGHT, reliefModel, sampleAt, terraces } from "../src/lib/relief";

describe("the card's levels come only from matches on camera", () => {
  it("uses the website's four levels at 1, 10, 50 and 100 matches", () => {
    expect(TIERS.map((t) => [t.label, t.from])).toEqual([["Beginner", 1], ["Amateur", 10], ["Rising", 50], ["Advanced", 100]]);
    expect([1, 9, 10, 49, 50, 99, 100, 300].map(tierIndex)).toEqual([0, 0, 1, 1, 2, 2, 3, 3]);
    expect(tierIndex(0)).toBe(0);
  });

  it("says where you are and when the next level comes", () => {
    expect(tierLine(1)).toBe("One match in. Your card starts here.");
    expect(tierLine(4)).toBe("4 matches in. Amateur at 10.");
    expect(tierLine(120)).toBe("120 matches in. Still becoming.");
  });

  it("raises the model with every match, from one plate to all seven", () => {
    expect(platesFor(1)).toBe(1);
    let last = 0;
    for (const n of [1, 2, 5, 9, 10, 30, 50, 80, 100, 200]) {
      expect(platesFor(n)).toBeGreaterThanOrEqual(last);
      last = platesFor(n);
    }
    expect(platesFor(100)).toBe(LEVELS.length);
  });
});

describe("the card's picture is the player's own zones", () => {
  const key = bundle.players.find((p) => data.byKey.has(p.key))?.key ?? bundle.players[0].key;
  const view = playerView(data, key);
  const field = bundle.match.field;

  it("cuts one plate per zone, every wall facing out of its plate", () => {
    if (!view) return;
    const model = reliefModel(heatFor(view.track, field), field);
    expect(model.walls).toHaveLength(LEVELS.length);
    model.walls.forEach((walls, k) => {
      if (!walls.length) return;
      let out = 0;
      for (const w of walls) {
        const mx = (w.ax + w.bx) / 2;
        const my = (w.ay + w.by) / 2;
        const step = model.grid.step * 2;
        if (sampleAt(model.grid, mx + w.nx * step, my + w.ny * step) < LEVELS[k] && sampleAt(model.grid, mx - w.nx * step, my - w.ny * step) >= LEVELS[k]) out += 1;
      }
      expect(out / walls.length).toBeGreaterThan(0.85);
    });
    // the busiest spot is on the pitch
    expect(model.peak[0]).toBeGreaterThan(0);
    expect(model.peak[0]).toBeLessThan(field.length_m);
  });

  it("stacks each plate on the one below, up to the model's full height", () => {
    const full = terraces(LEVELS.length);
    full.forEach((plate, k) => {
      if (k) expect(plate.bottom).toBeCloseTo(full[k - 1].top);
    });
    expect(full.at(-1)?.top).toBeCloseTo(RELIEF_HEIGHT);
    expect(terraces(1).slice(1).every((p) => p.grow === 0)).toBe(true);
  });
});

describe("the card's words and numbers", () => {
  const view = playerView(data, bundle.players[0].key);
  it("counts the player's record and keeps estimates off until asked", () => {
    if (!view) return;
    const team = bundle.teams[view.report.team];
    const base = defaultPassport();
    const content = cardContent(view, "Sam Doe", team, bundle.match.title, 1, { ...base, number: "7" }, { moments: 3, sessions: 1 });
    expect(content.record).toEqual([
      { label: "Matches", value: "01" },
      { label: "Moments kept", value: "03" },
      { label: "Sessions", value: "01" },
    ]);
    expect(content.stats).toBeNull();
    expect(content.idLine).toBe("SAM · NO. 7");
    expect(content.tierLabel).toBe("Beginner");
    // the signature line is the title; switched off, the level speaks instead
    expect(content.title).toBe(content.signature);
    const quiet = cardContent(view, "Sam", team, bundle.match.title, 12, { ...base, show: { ...base.show, signature: false } });
    expect(quiet.title).toBe("A pattern is taking shape.");
    expect(quiet.idLine).toBe("SAM");
  });
});
