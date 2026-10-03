import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { decodeTracks } from "../src/data/load";
import { playerView } from "../src/data/match";
import { buildStory } from "../src/data/story";
import type { MatchBundle, MatchData, MetricKey, TracksDoc } from "../src/data/types";

const dir = fileURLToPath(new URL("../public/data/game4", import.meta.url));
const raw = readFileSync(resolve(dir, "match.json"), "utf8");
const bundle = JSON.parse(raw) as MatchBundle;
const doc = JSON.parse(readFileSync(resolve(dir, "tracks.json"), "utf8")) as TracksDoc;
const { tracks, ball, n } = decodeTracks(doc);
const data: MatchData = { bundle, tracks, byKey: new Map(tracks.map((t) => [t.key, t])), ball, hz: doc.sample_hz, n, base: "" };
const W = bundle.match.field.width_m;

describe("the shipped Game 4 bundle", () => {
  it("never claims a verified number (demo rule)", () => {
    expect(raw).not.toContain('"available"');
  });

  it("never exposes match-local tracker ids", () => {
    expect(raw).not.toContain("global_player_id");
    expect(raw).not.toMatch(/G:\d/);
  });

  it("records every preview assumption it relies on", () => {
    expect(bundle.source.preview_assumptions.map((a) => a.code)).toContain("calibration_accuracy_validated_assumed");
  });

  it("carries no value for any withheld metric", () => {
    for (const player of bundle.players) {
      for (const metric of Object.values(player.metrics)) {
        if (metric.status === "withheld") expect(metric.value ?? null).toBeNull();
      }
    }
  });

  it("does not offer a player whose kit contradicts their team label", () => {
    const review = bundle.claim.people.filter((p) => p.role === "player_review");
    for (const person of review) expect(bundle.players.some((p) => p.key === person.key)).toBe(false);
  });
});

const FAMILY_METRIC: Record<string, MetricKey> = {
  ball: "movement_heatmap",
  space: "movement_heatmap",
  intensity: "work_rate",
  tempo: "work_rate",
  pace: "speed_zones",
};

describe.each(bundle.players.map((p) => [p.key, p] as const))("player %s", (key, report) => {
  const view = playerView(data, key);
  if (!view) throw new Error(`no view for ${key}`);
  const { findings, edge, context } = view;

  it("stays within three findings, one per primary metric", () => {
    expect(findings.length).toBeLessThanOrEqual(3);
    const primary = findings.map((f) => FAMILY_METRIC[f.family]);
    expect(new Set(primary).size).toBe(primary.length);
  });

  it("never builds a finding on a withheld metric", () => {
    for (const finding of findings) expect(report.metrics[FAMILY_METRIC[finding.family]].status).not.toBe("withheld");
  });

  it("links every finding to a review window", () => {
    for (const finding of findings) {
      expect(finding.evidence.length).toBeGreaterThan(0);
      for (const span of finding.evidence) expect(span.end).toBeGreaterThan(span.start);
    }
  });

  it("speaks in review language while directional", () => {
    for (const finding of findings.filter((f) => f.light === "soft")) {
      expect(`${finding.tag} ${finding.title} ${finding.body}`.toLowerCase()).toMatch(/review|appear|estimat/);
    }
  });

  it("only claims a ball pattern the ball positions actually show", () => {
    if (!context.pattern) return;
    expect(context.pattern.spells.length).toBeGreaterThanOrEqual(2);
    for (const spell of context.pattern.spells) {
      const from = Math.round(spell.start * data.hz);
      const to = Math.round(spell.end * data.hz);
      let onSide = 0;
      let seen = 0;
      for (let i = from; i < to; i++) {
        const y = data.ball.y[i];
        if (!Number.isFinite(y)) continue;
        seen += 1;
        if ((spell.side === "far" && y < W / 3) || (spell.side === "near" && y > (2 * W) / 3)) onSide += 1;
      }
      expect(onSide / seen).toBeGreaterThan(0.8);
    }
  });

  it("turns the evidence into exactly one next edge with work attached", () => {
    expect(edge.title.length).toBeGreaterThan(0);
    expect(edge.mission.length).toBeGreaterThan(0);
    expect(edge.headline.every((part) => part.length > 0)).toBe(true);
    expect(edge.cue.every((part) => part.length > 0)).toBe(true);
    expect(edge.proof.next.length).toBeGreaterThan(0);
    expect(edge.sessions.length).toBeGreaterThan(0);
    if (edge.id !== "baseline") expect(edge.evidence.length).toBeGreaterThan(0);
    if (edge.id === "show-for-ball") expect(edge.proof.baseline).toBe(`0 of ${context.pattern?.spells.length}`);
  });

  describe("story", () => {
    const frames = buildStory(data, view);
    const kinds = frames.map((f) => f.kind);

    it("opens, sets the game, and ends in a plan and a promise", () => {
      expect(kinds[0]).toBe("open");
      expect(kinds).toContain("game");
      expect(kinds.slice(-4)).toEqual(["edge", "week", "promise", "end"]);
    });

    it("skips frames whose evidence is held back", () => {
      const m = report.metrics;
      if (m.movement_heatmap.status === "withheld") expect(kinds).not.toContain("where");
      if (m.sustained_top_speed.status === "withheld" && m.speed_zones.status === "withheld") expect(kinds).not.toContain("rhythm");
      if (m.work_rate.status === "withheld" && m.sustained_top_speed.status === "withheld") expect(kinds).not.toContain("moment");
      if (!findings.some((f) => f.family === "ball")) expect(kinds).not.toContain("pattern");
    });

    it("never shows a raw metre value where distance is held back", () => {
      if (report.metrics.distance.status !== "withheld") return;
      for (const frame of frames) expect(`${frame.lead} ${frame.lit} ${frame.short} ${frame.sub}`).not.toMatch(/\d+ m(?! a minute)\b/);
    });

    it("never leaks internal ids into story text", () => {
      for (const frame of frames) expect(`${frame.label} ${frame.lead} ${frame.lit} ${frame.short} ${frame.sub}`).not.toMatch(/\bp\d+\b|G:\d|global/);
    });

    it("gives every frame a glanceable line of six words or fewer", () => {
      for (const frame of frames.filter((f) => f.kind !== "end")) {
        expect(frame.short.length).toBeGreaterThan(0);
        expect(frame.short.split(/\s+/).length).toBeLessThanOrEqual(6);
      }
    });

    it("gives every clip a real window", () => {
      for (const frame of frames) for (const clip of frame.clips) expect(clip.end).toBeGreaterThan(clip.start);
    });
  });
});
