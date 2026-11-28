import { describe, expect, it } from "vitest";
import { edgeFor } from "../src/data/edge";
import { focusInput } from "../src/data/focus";
import { playerView } from "../src/data/match";
import {
  PER_DAY,
  type Pools,
  type ReadQuestion,
  biggestGap,
  byIds,
  dailySet,
  findQuestions,
  focusQuestions,
  gapAt,
  gradeRun,
  gradeSpace,
  gradeWhen,
  snapshot,
  spaceQuestions,
  usedBefore,
  weekOf,
} from "../src/data/read";
import type { TagMoment, TagSlot } from "../src/data/tags";
import type { MatchData, Role, TeamId, Track } from "../src/data/types";
import { data } from "./fixture";

const field = data.bundle.match.field;
const view = playerView(data, "p8")!;

/** A full small-sided pitch for a minute, everyone standing still: Game 4's own tracking is too sparse (4-5 players a moment) for a believable gap. */
function scene(): MatchData {
  const n = 600;
  const still = (key: string, team: TeamId | null, x: number, y: number, role: Role = "player"): Track => ({ key, role, team, x: new Float32Array(n).fill(x), y: new Float32Array(n).fill(y) });
  const tracks = [
    still("p8", "team_b", 12, 14),
    still("m1", "team_b", 8, 8),
    still("m2", "team_b", 16, 20),
    still("m3", "team_b", 22, 10),
    still("o1", "team_a", 14, 10),
    still("o2", "team_a", 18, 16),
    still("o3", "team_a", 24, 18),
    still("o4", "team_a", 10, 20),
    still("o5", "team_a", 28, 7),
    still("ref", null, 20, 14, "official"),
  ];
  const ball = { x: new Float32Array(n).fill(20), y: new Float32Array(n).fill(12), measured: new Uint8Array(n).fill(1) };
  return { ...data, tracks, byKey: new Map(tracks.map((t) => [t.key, t])), ball, n, hz: 10, bundle: { ...data.bundle, match: { ...data.bundle.match, duration_s: 60 } } };
}

const fakeSpace = (i: number): Extract<ReadQuestion, { kind: "space" }> => ({ kind: "space", id: `space-${i}`, t: i, gap: { centre: { x: 10, y: 10 }, radius: 5 }, ball: null, around: { x: 10, y: 10 } });

describe("the biggest gap", () => {
  it("is the point furthest from everyone, inside the lines", () => {
    // four players boxing in the middle of the pitch, nobody near its centre
    const c = { x: field.length_m / 2, y: field.width_m / 2 };
    const players = [
      { x: c.x - 6, y: c.y - 6 },
      { x: c.x + 6, y: c.y - 6 },
      { x: c.x - 6, y: c.y + 6 },
      { x: c.x + 6, y: c.y + 6 },
    ];
    const gap = biggestGap(players, field, c, 5)!;
    expect(gap.centre.x).toBeCloseTo(c.x, 0);
    expect(gap.centre.y).toBeCloseTo(c.y, 0);
    expect(gap.radius).toBeCloseTo(Math.hypot(6, 6), 0);
  });

  it("never sits on the touchline", () => {
    const gap = biggestGap([{ x: 20, y: 13 }], field, { x: 20, y: 13 }, 30)!;
    expect(gap.centre.x).toBeGreaterThanOrEqual(2);
    expect(gap.centre.y).toBeGreaterThanOrEqual(2);
    expect(gap.centre.x).toBeLessThanOrEqual(field.length_m - 2);
    expect(gap.centre.y).toBeLessThanOrEqual(field.width_m - 2);
  });

  it("calls a tap spot on when it's nearly as open, close when it's half way there", () => {
    const players = [{ x: 0, y: 0 }];
    const gap = { centre: { x: 10, y: 0 }, radius: 10 };
    expect(gradeSpace(players, gap, { x: 9, y: 0 })).toBe("spot");
    expect(gradeSpace(players, gap, { x: 6, y: 0 })).toBe("close");
    expect(gradeSpace(players, gap, { x: 2, y: 0 })).toBe("miss");
    expect(gapAt(players, { x: 3, y: 4 })).toBe(5);
  });
});

describe("rehearsing a run", () => {
  const from = { x: 10, y: 10 };
  const to = { x: 10, y: 20 };
  it("is spot on near the run, close heading the same way, else it shows the run", () => {
    expect(gradeRun(from, to, { x: 11, y: 19 })).toBe("spot");
    expect(gradeRun(from, to, { x: 11, y: 14 })).toBe("close");
    expect(gradeRun(from, to, { x: 10, y: 2 })).toBe("miss");
    // a tap on the spot you already stood isn't a run
    expect(gradeRun(from, to, { x: 10.5, y: 10.5 })).toBe("miss");
  });

  it("times a busy spell by the minute on a whole match, by seconds on a clip", () => {
    expect(gradeWhen(600, 615, 660, 1500)).toBe("spot");
    expect(gradeWhen(600, 615, 900, 1500)).toBe("close");
    expect(gradeWhen(600, 615, 1300, 1500)).toBe("miss");
    expect(gradeWhen(42, 57, 52, 90)).toBe("spot");
    expect(gradeWhen(42, 57, 20, 90)).toBe("close");
  });
});

describe("what a match can ask", () => {
  it("freezes moments with you in view, six others on the pitch, and a believable gap", () => {
    // the demo's sparse tracking asks nothing rather than call missing players a gap
    expect(spaceQuestions(data, view)).toEqual([]);
    const d = scene();
    const qs = spaceQuestions(d, playerView(d, "p8")!);
    expect(qs.length).toBeGreaterThan(3);
    expect(new Set(qs.map((q) => q.id)).size).toBe(qs.length);
    for (const q of qs) {
      expect(q.gap.radius).toBeGreaterThanOrEqual(3);
      expect(q.gap.radius).toBeLessThanOrEqual(9);
      const people = snapshot(d, q.t);
      expect(people.some((p) => p.key === "p8")).toBe(true);
      expect(people.filter((p) => p.key !== "p8").length).toBeGreaterThanOrEqual(6);
      expect(people.some((p) => p.key === "ref")).toBe(false);
      expect(q.ball).toEqual({ x: 20, y: 12 });
      expect(Math.hypot(q.gap.centre.x - 20, q.gap.centre.y - 12)).toBeLessThanOrEqual(12);
    }
  });

  it("rehearses Arjun's focus on its own moments", () => {
    const qs = focusQuestions(data, view);
    expect(qs.length).toBeGreaterThan(0);
    for (const q of qs) {
      expect(q.kind).toBe("run");
      if (q.kind === "run") expect(q.prompt).toMatch(/near side/);
    }
  });

  it("asks a busy-spell player when it was, and a fading one whether they were quicker early or late", () => {
    const input = focusInput(data, "p8")!;
    const busy = { ...view, edge: edgeFor("busy-fifteen", { ...input, findings: [...input.findings, { ...input.findings[0], family: "intensity" as const, id: "intensity-busiest" }] })! };
    expect(focusQuestions(data, busy).map((q) => q.kind)).toEqual(view.analysis.busiest ? ["when"] : []);
    const faded = { ...view, analysis: { ...view.analysis, halves: { firstRate: 100, secondRate: 70, firstSeen: 0.8, secondSeen: 0.8 } }, edge: { ...view.edge, id: "finish-strong" as const } };
    const [fade] = focusQuestions(data, faded);
    expect(fade.kind).toBe("fade");
    if (fade.kind === "fade") expect(fade.kept).toBeCloseTo(0.7, 6);
  });

  it("offers one frame per stretch you haven't tapped yourself in yet", () => {
    const m = (id: string): TagMoment => ({ id, slot: 0, camera: "left", frame_index: 0, t: 1, crop_xyxy: [0, 0, 10, 10], people: [], guess: 0, image: "" });
    const slots: TagSlot[] = [
      { slot: 0, start_s: 0, end_s: 10, moments: [m("a1"), m("a2")] },
      { slot: 1, start_s: 10, end_s: 20, moments: [m("b1")] },
      { slot: 2, start_s: 20, end_s: 30, moments: [m("c1"), m("c2")] },
    ];
    // a1: not in it (so a2 next); b1: tapped (stretch done); c untouched
    const qs = findQuestions(slots, { a1: "not_here", b1: 2 });
    expect(qs.map((q) => q.id)).toEqual(["find-a2", "find-c1"]);
  });
});

describe("today's three", () => {
  const pools: Pools = { find: [], space: Array.from({ length: 20 }, (_, i) => fakeSpace(i)), focus: focusQuestions(data, view) };

  it("are the same all day and new the next", () => {
    const a = dailySet(pools, view.edge, "game4|p8|2026-12-01", new Set());
    const again = dailySet(pools, view.edge, "game4|p8|2026-12-01", new Set());
    expect(a.map((q) => q.id)).toEqual(again.map((q) => q.id));
    expect(a).toHaveLength(PER_DAY);
    expect(new Set(a.map((q) => q.id)).size).toBe(PER_DAY);
    // with yesterday's questions used up, today's are all new
    const b = dailySet(pools, view.edge, "game4|p8|2026-12-02", new Set(a.map((q) => q.id)));
    for (const q of b) expect(a.map((x) => x.id)).not.toContain(q.id);
  });

  it("put a gap to spot first and the focus after it", () => {
    const [first, second] = dailySet(pools, view.edge, "s", new Set());
    expect(first.kind).toBe("space");
    expect(second.kind).toBe("run");
  });

  it("lead with finding yourself while there are stretches to tap, and are all frames for a player we couldn't follow", () => {
    const m: TagMoment = { id: "x1", slot: 0, camera: "left", frame_index: 0, t: 1, crop_xyxy: [0, 0, 10, 10], people: [], guess: 0, image: "" };
    const finds = ["x1", "x2", "x3", "x4"].map((id) => ({ kind: "find" as const, id: `find-${id}`, moment: { ...m, id } }));
    const withFinds = { ...pools, find: finds };
    expect(dailySet(withFinds, view.edge, "s", new Set())[0].kind).toBe("find");
    const help = edgeFor("help-cameras", focusInput(data, "p8")!)!;
    expect(dailySet(withFinds, help, "s", new Set()).map((q) => q.kind)).toEqual(["find", "find", "find"]);
  });

  it("come back by id later the same day", () => {
    const set = dailySet(pools, view.edge, "s", new Set());
    expect(byIds(pools, set.map((q) => q.id)).map((q) => q.id)).toEqual(set.map((q) => q.id));
  });
});

describe("the days you came back", () => {
  it("runs Monday to Sunday, with today marked", () => {
    const week = weekOf({ "2026-12-01": { ids: ["a"], results: { a: "spot" }, done: true } }, "2026-12-03");
    expect(week.map((d) => d.day)).toEqual(["2026-11-30", "2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04", "2026-12-05", "2026-12-06"]);
    expect(week.map((d) => d.done)).toEqual([false, true, false, false, false, false, false]);
    expect(week.find((d) => d.today)?.day).toBe("2026-12-03");
  });

  it("remembers what was asked before today, not today", () => {
    const used = usedBefore({ "2026-12-01": { ids: ["a"], results: {}, done: false }, "2026-12-03": { ids: ["b"], results: {}, done: false } }, "2026-12-03");
    expect([...used]).toEqual(["a"]);
  });
});
