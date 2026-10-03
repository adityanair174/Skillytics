import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { cardContent } from "../src/components/PlayerCard";
import { decodeTracks } from "../src/data/load";
import { playerView } from "../src/data/match";
import { defaultPassport } from "../src/data/passport";
import type { MatchBundle, MatchData, TracksDoc } from "../src/data/types";

const dir = fileURLToPath(new URL("../public/data/game4", import.meta.url));
const bundle = JSON.parse(readFileSync(resolve(dir, "match.json"), "utf8")) as MatchBundle;
const doc = JSON.parse(readFileSync(resolve(dir, "tracks.json"), "utf8")) as TracksDoc;
const { tracks, ball, n } = decodeTracks(doc);
const data: MatchData = { bundle, tracks, byKey: new Map(tracks.map((t) => [t.key, t])), ball, hz: doc.sample_hz, n, base: "" };

describe("the passport card", () => {
  it("keeps numbers off the card until the player turns them on", () => {
    expect(defaultPassport().show.numbers).toBe(false);
  });

  describe.each(bundle.players.map((p) => p.key))("for %s", (key) => {
    const view = playerView(data, key);
    if (!view) return;
    const team = bundle.teams[view.report.team];
    const content = (change: Partial<ReturnType<typeof defaultPassport>["show"]>, extra: Partial<ReturnType<typeof defaultPassport>> = {}) => {
      const base = defaultPassport();
      return cardContent(view, "Sam Doe", team, bundle.match.title, 1, { ...base, ...extra, show: { ...base.show, ...change } });
    };

    it("shows only what the player switched on", () => {
      const off = content({ team: false, place: false, signature: false, numbers: false }, { place: "Bengaluru" });
      expect(off.foot).toBeNull();
      expect(off.signature).toBeNull();
      expect(off.stats).toBeNull();
      const on = content({ team: true, place: true, signature: true, numbers: true }, { place: "Bengaluru" });
      expect(on.foot).toBe(`${team.name} · Bengaluru`);
      expect(on.signature).toBeTruthy();
      expect(on.stats?.length).toBeGreaterThan(0);
    });

    it("puts the player's number first, then their initial", () => {
      expect(content({}, { number: "7" }).mark).toBe("7");
      expect(content({}).mark).toBe("S");
      expect(content({}).name).toEqual(["Sam", "Doe"]);
    });

    it("never prints a held-back number", () => {
      const stats = content({ numbers: true }).stats ?? [];
      const m = view.report.metrics;
      if (m.work_rate.status === "withheld") expect(stats.some((s) => s.label.includes("work rate"))).toBe(false);
      if (m.sustained_top_speed.status === "withheld") expect(stats.some((s) => s.label.includes("top speed"))).toBe(false);
      for (const s of stats) expect(s.light).not.toBe("dark");
    });
  });
});
