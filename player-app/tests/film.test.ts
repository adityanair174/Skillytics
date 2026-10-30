import { describe, expect, it } from "vitest";
import { bundle, data } from "./fixture";
import { playerView } from "../src/data/match";
import { buildFilm } from "../src/lib/film";

const p8 = playerView(data, "p8")!;
const views = bundle.players.map((p) => playerView(data, p.key)).filter((v) => v !== null);
const off = { name: "Arjun", numbers: false, edge: false };
const words = (f: ReturnType<typeof buildFilm>) => f.scenes.map((s) => [s.kicker, s.lead, s.lit, s.sub, ...(s.stats ?? []).map((x) => `${x.value} ${x.label}`)].join(" ")).join(" | ");

describe("the match film", () => {
  it("is a short film: back-to-back scenes, title first, end card last", () => {
    for (const view of views) {
      const film = buildFilm(data, view, off);
      expect(film.scenes[0].kind).toBe("title");
      expect(film.scenes[film.scenes.length - 1].kind).toBe("end");
      film.scenes.forEach((s, i) => i && expect(s.start).toBe(film.scenes[i - 1].end));
      expect(film.duration).toBeGreaterThan(15);
      expect(film.duration).toBeLessThanOrEqual(45);
    }
  });

  it("keeps the next edge and the numbers out unless the player adds them", () => {
    const film = buildFilm(data, p8, off);
    expect(film.scenes.map((s) => s.kind)).not.toContain("edge");
    expect(film.scenes.map((s) => s.kind)).not.toContain("numbers");
    expect(words(film)).not.toContain(p8.edge.story[1]);
    expect(words(film)).not.toMatch(/km\/h|metres a minute/);
  });

  it("adds the edge in the story's own words, and numbers only as rounded estimates", () => {
    const film = buildFilm(data, p8, { ...off, numbers: true, edge: true });
    const edge = film.scenes.find((s) => s.kind === "edge")!;
    expect([edge.lead, edge.lit]).toEqual(p8.edge.story);
    const numbers = film.scenes.find((s) => s.kind === "numbers");
    for (const stat of numbers?.stats ?? []) expect(stat.value.startsWith("~")).toBe(true);
  });

  it("drops where you played when the movement map is held back", () => {
    const held = { ...p8, report: { ...p8.report, metrics: { ...p8.report.metrics, movement_heatmap: { ...p8.report.metrics.movement_heatmap, status: "withheld" as const } } } };
    expect(buildFilm(data, held, off).scenes.map((s) => s.kind)).not.toContain("where");
    expect(buildFilm(data, p8, off).scenes.map((s) => s.kind)).toContain("where");
  });

  it("leaves the name off when asked, and never says where the match was", () => {
    const anon = buildFilm(data, p8, { ...off, name: null });
    expect(anon.scenes[0].lead).toBe("My game");
    expect(anon.tag).toBe(bundle.match.title.toUpperCase());
    for (const view of views) expect(words(buildFilm(data, view, { ...off, numbers: true, edge: true }))).not.toContain(bundle.match.venue);
  });
});
