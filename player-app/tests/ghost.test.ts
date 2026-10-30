import { describe, expect, it } from "vitest";
import { data, data2 } from "./fixture";
import { playerView } from "../src/data/match";
import { ghostRows, ghostSide } from "../src/lib/ghost";

const p8 = playerView(data, "p8")!;
const game = (view = p8, title = "Game 4") => ({ view, title, duration: 90 });
const words = (rows: ReturnType<typeof ghostRows>) => rows.map((r) => [r.title, r.then, r.now, r.verdict].join(" ")).join(" | ");

describe("you vs you", () => {
  it("asks the same questions of both games, about the side your edge is about", () => {
    const rows = ghostRows(game(p8, "Game 2"), game());
    expect(rows.map((r) => r.id)).toEqual(["ball", "ball-other", "where", "work", "seen"]);
    expect(ghostSide(p8, p8)).toBe(p8.edge.side);
    expect(rows[0].title).toBe(`When the ball went to the ${p8.edge.side} side`);
  });

  it("calls two identical games the same, never a change", () => {
    const rows = ghostRows(game(p8, "Game 2"), game());
    for (const row of rows) expect(row.then).toBe(row.now);
    expect(rows.find((r) => r.id === "where")?.verdict).toBe("Much the same in both games.");
    expect(rows.find((r) => r.id === "work")?.verdict).toBe("About the same in both games.");
  });

  it("only calls a difference at 15% or more", () => {
    const busier = (rate: number) => ({ ...p8, report: { ...p8.report, metrics: { ...p8.report.metrics, work_rate: { ...p8.report.metrics.work_rate, value: rate } } } });
    const base = p8.report.metrics.work_rate.value ?? 60;
    expect(ghostRows(game(busier(base), "Game 2"), game(busier(base * 1.1))).find((r) => r.id === "work")?.verdict).toBe("About the same in both games.");
    expect(ghostRows(game(busier(base), "Game 2"), game(busier(base * 1.3))).find((r) => r.id === "work")?.verdict).toBe("Busier in Game 4.");
  });

  it("drops the movement rows when either game's movement map is held back", () => {
    const held = { ...p8, report: { ...p8.report, metrics: { ...p8.report.metrics, movement_heatmap: { ...p8.report.metrics.movement_heatmap, status: "withheld" as const } } } };
    const ids = ghostRows(game(held, "Game 2"), game()).map((r) => r.id);
    expect(ids).not.toContain("ball");
    expect(ids).not.toContain("where");
  });

  it("never claims progress: no training happened between the games", () => {
    expect(words(ghostRows(game(p8, "Game 2"), game()))).not.toMatch(/improv|progress|better|worse|getting/i);
  });
});

describe("you vs you on the real pair: Game 4's p8 is Game 2's p14", () => {
  const then = playerView(data2, "p14")!;
  const rows = ghostRows({ view: then, title: "Game 2", duration: 90 }, game());
  const row = (id: string) => rows.find((r) => r.id === id)!;

  it("finds the same red-bib player, seen for most of both games", () => {
    expect(then.report.team).toBe("team_b");
    expect(data2.bundle.teams.team_b.name).toBe("Red bibs");
    expect(row("seen").then).toBe("84 of 90 seconds");
  });

  it("won't compare the near side on one spell, but will on the far side", () => {
    expect(row("ball").then).toBe("Went towards it 0 of 1");
    expect(row("ball").verdict).toBe("Not enough of the ball on that side in Game 2 to compare.");
    expect(row("ball-other").title).toBe("When the ball went to the far side");
    expect(row("ball-other").verdict).toBe("You went towards it more in Game 4.");
  });

  it("says where you played and how hard you worked as they were, estimates and all", () => {
    expect(row("where").verdict).toBe("Much the same in both games.");
    expect(row("work").verdict).toBe("Busier in Game 2.");
    expect(row("work").light).toBe("soft");
    expect(words(rows)).not.toMatch(/improv|progress|better|worse|getting/i);
  });
});
