import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { decodeTracks } from "../src/data/load";
import type { MatchBundle, MatchData, TracksDoc } from "../src/data/types";

// The Game 4 data the tests run against. It is committed (positions, metrics and statuses
// only: no images, no names) so a fresh checkout can run the suite. Refresh it after
// re-exporting the bundle with `npm run fixtures:update`.

const dir = fileURLToPath(new URL("./fixtures/game4", import.meta.url));
export const raw = readFileSync(resolve(dir, "match.json"), "utf8");
export const bundle = JSON.parse(raw) as MatchBundle;
const doc = JSON.parse(readFileSync(resolve(dir, "tracks.json"), "utf8")) as TracksDoc;
const { tracks, ball, n } = decodeTracks(doc);
export const data: MatchData = { bundle, tracks, byKey: new Map(tracks.map((t) => [t.key, t])), ball, hz: doc.sample_hz, n, base: "" };
