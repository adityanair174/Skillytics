import { describe, expect, it } from "vitest";
import { bundle, data } from "./fixture";
import { playerView } from "../src/data/match";
import { withheldReason } from "../src/data/trust";
import type { MatchData, PlayerReport } from "../src/data/types";

// From post_game_report gates 0.9.0 a top speed is held back (identity_not_tag_anchored) until the player's own
// tags name their row: an untagged row can hold other players' sightings, and a top speed is the row's single
// fastest moment. The app says why, and does not point at that row's fastest second either.
const untagged = (report: PlayerReport): PlayerReport => ({
  ...report,
  metrics: {
    ...report.metrics,
    sustained_top_speed: { status: "withheld", value: null, reason_codes: ["identity_not_tag_anchored"] },
  },
});

describe("a top speed nobody has pinned to you", () => {
  const key = "p8";
  const report = bundle.players.find((p) => p.key === key)!;

  it("says why it is dark", () => {
    expect(withheldReason("sustained_top_speed", untagged(report), bundle)).toMatch(/can't yet be sure that moment was you/);
  });

  it("still names a coverage gap first, which tags would not fix", () => {
    const both = untagged(report);
    both.metrics.sustained_top_speed.reason_codes = ["coverage_below_minimum", "identity_not_tag_anchored"];
    const low: PlayerReport = { ...both, coverage: { ...both.coverage, pct: 20 } };
    expect(withheldReason("sustained_top_speed", low, bundle)).toMatch(/^We saw you for 20%/);
  });

  it("drops the fastest second with the number", () => {
    expect(playerView(data, key)!.context.fastest).not.toBeNull();
    const players = bundle.players.map((p) => (p.key === key ? untagged(p) : p));
    const held: MatchData = { ...data, bundle: { ...bundle, players } };
    expect(playerView(held, key)!.context.fastest).toBeNull();
  });
});
