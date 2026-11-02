import { describe, expect, it } from "vitest";
import { buildHistory } from "../src/data/history";
import type { Claim } from "../src/data/identity";
import { MATCHES, catalogProblems } from "../src/data/matches";

const claim: Claim = { matchId: "game4", playerKey: "p8", name: "Arjun", claimedAt: "2026-10-04T00:00:00Z" };
const linked = { game2: { playerKey: "p14", linkedAt: "2026-10-04T00:01:00Z" } };

describe("your match history", () => {
  it("is just your first match until you find yourself in another", () => {
    const h = buildHistory(claim, {});
    expect(h.count).toBe(1);
    expect(h.set?.id).toBe("game4");
    expect(h.unfound.map((m) => m.id)).toEqual(["game2"]);
  });

  it("puts linked matches in the order they were played, with who you are in each", () => {
    const h = buildHistory(claim, linked);
    expect(h.matches.map((m) => [m.id, m.playerKey, m.role])).toEqual([
      ["game2", "p14", "before"],
      ["game4", "p8", "set"],
    ]);
    expect(h.count).toBe(2);
    expect(h.unfound).toEqual([]);
  });

  it("never treats an earlier match as a test of your mission", () => {
    expect(buildHistory(claim, linked).tests).toEqual([]);
  });

  it("would test the mission with a match played after the one that set it", () => {
    const later = { ...MATCHES[0], id: "game9", title: "Game 9", order: 20260126190000 };
    MATCHES.push(later);
    try {
      const h = buildHistory(claim, { ...linked, game9: { playerKey: "p3", linkedAt: "2026-10-11T00:00:00Z" } });
      expect(h.tests.map((m) => m.id)).toEqual(["game9"]);
      expect(h.matches.map((m) => m.role)).toEqual(["before", "set", "test"]);
    } finally {
      MATCHES.pop();
    }
  });

  it("is empty before you've found yourself", () => {
    expect(buildHistory(null, linked).count).toBe(0);
  });
});

describe("a match after your block began", () => {
  const later = { ...MATCHES[0], id: "game9", title: "Game 9", order: 20260126190000 };

  it("waits for you to find yourself in it, then becomes a test of your mission", () => {
    MATCHES.push(later);
    try {
      expect(buildHistory(claim, linked).next?.id).toBe("game9");
      const found = buildHistory(claim, { ...linked, game9: { playerKey: "p3", linkedAt: "2026-10-11T00:00:00Z" } });
      expect(found.next).toBeNull();
      expect(found.tests.map((m) => m.id)).toEqual(["game9"]);
    } finally {
      MATCHES.pop();
    }
  });

  it("stops asking once you say you weren't in it, and never counts it", () => {
    MATCHES.push(later);
    try {
      const h = buildHistory(claim, { ...linked, game9: { playerKey: "", linkedAt: "2026-10-11T00:00:00Z", absent: true } });
      expect(h.next).toBeNull();
      expect(h.tests).toEqual([]);
      expect(h.count).toBe(2);
      expect(h.absent.map((m) => m.id)).toEqual(["game9"]);
      expect(h.unfound).toEqual([]);
    } finally {
      MATCHES.pop();
    }
  });

  it("never asks about an earlier match as if it were your next one", () => {
    expect(buildHistory(claim, {}).next).toBeNull();
  });
});

describe("the match list", () => {
  it("is sound as shipped", () => {
    expect(catalogProblems({ main: "game4", matches: MATCHES })).toEqual([]);
  });

  it("catches the mistakes adding a match by hand could make", () => {
    const base = { id: "game5", title: "Game 5", order: 20260126190000, when: "A week later" };
    expect(catalogProblems({ main: "game4", matches: [...MATCHES, { ...base, id: "game4" }] })).toContain("two matches share an id");
    expect(catalogProblems({ main: "game4", matches: [...MATCHES, { ...base, order: 20260119000004 }] })).toContain("two matches share an order");
    expect(catalogProblems({ main: "game7", matches: MATCHES })[0]).toMatch(/main match/);
    expect(catalogProblems({ main: "game4", matches: [...MATCHES, { ...base, id: "Game 5" }] })[0]).toMatch(/usable id/);
  });
});
