import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { decodeTracks } from "../src/data/load";
import type { MatchBundle, MatchData, TracksDoc } from "../src/data/types";

// The Game 4 (and Game 2) data the tests run against. It is committed (positions, metrics and statuses
// only: no images, no names) so a fresh checkout can run the suite. Refresh it after
// re-exporting the bundle with `npm run fixtures:update`.

function load(match: string): { raw: string; data: MatchData } {
  const dir = fileURLToPath(new URL(`./fixtures/${match}`, import.meta.url));
  const raw = readFileSync(resolve(dir, "match.json"), "utf8");
  const bundle = JSON.parse(raw) as MatchBundle;
  const doc = JSON.parse(readFileSync(resolve(dir, "tracks.json"), "utf8")) as TracksDoc;
  const { tracks, ball, n } = decodeTracks(doc);
  return { raw, data: { bundle, tracks, byKey: new Map(tracks.map((t) => [t.key, t])), ball, hz: doc.sample_hz, n, base: "" } };
}

const game4 = load("game4");
export const raw = game4.raw;
export const data: MatchData = game4.data;
export const bundle = data.bundle;
/** Game 2: the same red-bib team earlier the same day, for you vs you. */
export const data2: MatchData = load("game2").data;
