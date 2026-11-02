import { createLocalJWKSet, exportJWK, generateKeyPair, SignJWT } from "jose";
import { beforeAll, describe, expect, it } from "vitest";
import { type TeamKeys } from "../edge/access";
import { checkTags, playerIdFor, tagsHandler, type TagBucket, type TagsEnv } from "../edge/tags";
import type { Claim } from "../src/data/identity";
import { type MatchTags, type TagSlot, resolveClaim, sendTags, tagDocument, tagProgress } from "../src/data/tags";
import type { MatchIdentity } from "../src/data/types";

// ---- the tag store (edge/tags.ts) -----------------------------------------------------------------
const TEAM = "https://skillytics.cloudflareaccess.com";
const AUD = "4714c1358e65fe4b408ad6d432a5f878f08194bdb4752441fd56faefa9b2b6f2";

let signingKey: CryptoKey;
let keys: TeamKeys;

beforeAll(async () => {
  const team = await generateKeyPair("RS256", { extractable: true });
  signingKey = team.privateKey;
  const jwk = { ...(await exportJWK(team.publicKey)), kid: "team-key", alg: "RS256" };
  keys = () => createLocalJWKSet({ keys: [jwk] });
});

const token = (email = "player@example.com") =>
  new SignJWT({ email })
    .setProtectedHeader({ alg: "RS256", kid: "team-key" })
    .setIssuer(TEAM)
    .setAudience(AUD)
    .setIssuedAt()
    .setExpirationTime("1h")
    .sign(signingKey);

class MemoryBucket implements TagBucket {
  objects = new Map<string, string>();
  async get(key: string) {
    const value = this.objects.get(key);
    return value === undefined ? null : { text: async () => value };
  }
  async put(key: string, value: string) {
    this.objects.set(key, value);
  }
}

const tagFile = (extra: Record<string, unknown> = {}) => ({
  schema: "player_tags/1",
  match_id: "qf1",
  tags: [{ camera: "left", frame_index: 1200, bbox_xyxy: [10, 20, 40, 110], t: 40, moment: "7-1a" }],
  not_here: ["7-2a"],
  ...extra,
});

const put = async (body: unknown, jwt?: string, match = "qf1") =>
  new Request(`https://app.skillytics.pro/api/tags/${match}`, {
    method: "PUT",
    headers: { "Content-Type": "application/json", ...(jwt ? { "Cf-Access-Jwt-Assertion": jwt } : {}) },
    body: typeof body === "string" ? body : JSON.stringify(body),
  });

describe("the tag store", () => {
  const now = () => new Date("2026-10-31T12:00:00Z");
  const setup = () => {
    const bucket = new MemoryBucket();
    const env: TagsEnv = { ACCESS_TEAM_DOMAIN: TEAM, ACCESS_AUD: AUD, TAGS: bucket, TAGS_SALT: "pepper" };
    return { bucket, env, handle: tagsHandler(keys, now) };
  };

  it("names a player by a salted hash of their email, the same in every match", async () => {
    const id = await playerIdFor("Arjun@Example.com ", "pepper");
    expect(id).toMatch(/^[0-9a-f]{24}$/);
    expect(await playerIdFor("arjun@example.com", "pepper")).toBe(id);
    expect(await playerIdFor("arjun@example.com", "salt")).not.toBe(id);
  });

  it("keeps a signed-in player's own file, with the store's clock and no email", async () => {
    const { bucket, env, handle } = setup();
    const response = await handle(await put(tagFile(), await token("arjun@example.com")), env, "qf1");
    expect(response.status).toBe(200);
    const player = await playerIdFor("arjun@example.com", "pepper");
    expect(await response.json()).toEqual({ player, tags: 1, updated_at_utc: "2026-10-31T12:00:00.000Z" });
    const stored = JSON.parse(bucket.objects.get(`tags/qf1/${player}.json`)!);
    expect(stored).toEqual({ ...tagFile(), player, updated_at_utc: "2026-10-31T12:00:00.000Z" });
    expect(JSON.stringify(stored)).not.toContain("example.com");

    const get = new Request("https://app.skillytics.pro/api/tags/qf1", { headers: { "Cf-Access-Jwt-Assertion": await token("arjun@example.com") } });
    expect(await (await handle(get, env, "qf1")).json()).toEqual({ player, doc: stored });
    const other = new Request("https://app.skillytics.pro/api/tags/qf1", { headers: { "Cf-Access-Jwt-Assertion": await token("bo@example.com") } });
    expect((await (await handle(other, env, "qf1")).json()).doc).toBeNull();
  });

  it("turns away the signed-out, odd matches, bad files and other methods", async () => {
    const { bucket, env, handle } = setup();
    expect((await handle(await put(tagFile()), env, "qf1")).status).toBe(403);
    expect((await handle(await put(tagFile(), await token(), "../x"), env, "../x")).status).toBe(404);
    expect((await handle(await put("{nope", await token()), env, "qf1")).status).toBe(400);
    expect((await handle(await put(tagFile({ match_id: "qf2" }), await token()), env, "qf1")).status).toBe(400);
    expect((await handle(await put("x".repeat(40000), await token()), env, "qf1")).status).toBe(413);
    const del = new Request("https://app.skillytics.pro/api/tags/qf1", { method: "DELETE", headers: { "Cf-Access-Jwt-Assertion": await token() } });
    expect((await handle(del, env, "qf1")).status).toBe(405);
    expect(bucket.objects.size).toBe(0);
  });

  it("says so until the bucket and the salt are set up", async () => {
    const { handle } = setup();
    const response = await handle(await put(tagFile(), await token()), { ACCESS_TEAM_DOMAIN: TEAM, ACCESS_AUD: AUD }, "qf1");
    expect(response.status).toBe(503);
  });

  it("checks every tag", () => {
    const tag = { camera: "left", frame_index: 3, bbox_xyxy: [0, 0, 10, 40] };
    expect(checkTags(tagFile({ tags: [tag], not_here: [] }), "qf1")).toEqual({ ok: true, tags: [tag], notHere: [] });
    for (const bad of [
      { ...tag, camera: "middle" },
      { ...tag, frame_index: -1 },
      { ...tag, frame_index: 1.5 },
      { ...tag, bbox_xyxy: [10, 0, 5, 40] },
      { ...tag, bbox_xyxy: [0, 0, 10] },
      { ...tag, t: "soon" },
      { ...tag, moment: "a/b" },
    ]) {
      expect(checkTags(tagFile({ tags: [bad] }), "qf1").ok).toBe(false);
    }
    expect(checkTags(tagFile({ tags: Array(41).fill(tag) }), "qf1").ok).toBe(false);
    expect(checkTags(tagFile({ schema: "player_tags/2" }), "qf1").ok).toBe(false);
    expect(checkTags(tagFile({ not_here: [3] }), "qf1").ok).toBe(false);
  });
});

// ---- the app's side (src/data/tags.ts) ------------------------------------------------------------
const moment = (id: string, slot: number, people = 2) => ({
  id,
  slot,
  camera: "left" as const,
  frame_index: 100 + slot,
  t: 10 * slot,
  crop_xyxy: [0, 0, 640, 480] as [number, number, number, number],
  people: Array.from({ length: people }, (_, i) => [10 + 50 * i, 10, 40 + 50 * i, 100] as [number, number, number, number]),
  guess: 0,
  image: `tags/${id}.jpg`,
});

const SLOTS: TagSlot[] = [
  { slot: 0, start_s: 0, end_s: 10, moments: [moment("7-1a", 0), moment("7-1b", 0)] },
  { slot: 1, start_s: 10, end_s: 20, moments: [moment("7-2a", 1)] },
  { slot: 2, start_s: 20, end_s: 30, moments: [moment("7-3a", 2), moment("7-3b", 2)] },
];

const entry = (answers: MatchTags["answers"]): MatchTags => ({
  matchId: "qf1",
  playerKey: "p7",
  run: "r1",
  answers,
  updatedAt: "2026-10-31T10:00:00Z",
  sentAt: null,
  player: null,
});

describe("tapping yourself in", () => {
  it("asks one stretch at a time, back-ups after 'not here', and moves on after a tap", () => {
    expect(tagProgress(SLOTS, {})).toMatchObject({ current: { id: "7-1a" }, tagged: 0, answered: 0, total: 3 });
    expect(tagProgress(SLOTS, { "7-1a": "not_here" }).current?.id).toBe("7-1b");
    expect(tagProgress(SLOTS, { "7-1a": "not_here", "7-1b": 1 })).toMatchObject({ current: { id: "7-2a" }, tagged: 1, answered: 1 });
    // a stretch where you said no to every moment is answered, without a tag
    const all = tagProgress(SLOTS, { "7-1a": 0, "7-2a": "not_here", "7-3a": "not_here", "7-3b": 1 });
    expect(all).toMatchObject({ current: null, tagged: 2, answered: 3 });
  });

  it("sends the boxes you tapped, never anyone else's", () => {
    const doc = tagDocument(entry({ "7-1a": "not_here", "7-1b": 1, "7-2a": 0, "gone-1a": 0 }), SLOTS);
    expect(doc).toEqual({
      schema: "player_tags/1",
      match_id: "qf1",
      tags: [
        { camera: "left", frame_index: 100, bbox_xyxy: [60, 10, 90, 100], t: 0, moment: "7-1b" },
        { camera: "left", frame_index: 101, bbox_xyxy: [10, 10, 40, 100], t: 10, moment: "7-2a" },
      ],
      not_here: ["7-1a"],
    });
  });

  it("keeps the store's id once it has taken them, and keeps them here when it can't", async () => {
    const calls: [string, RequestInit | undefined][] = [];
    const ok = (async (url: string, init?: RequestInit) => {
      calls.push([url, init]);
      return new Response(JSON.stringify({ player: "abc", tags: 1 }), { status: 200 });
    }) as typeof fetch;
    const after = await sendTags(entry({ "7-1a": 0 }), SLOTS, ok);
    expect(after.player).toBe("abc");
    expect(after.sentAt).not.toBeNull();
    expect(calls[0][0]).toBe("/api/tags/qf1");
    expect(calls[0][1]?.method).toBe("PUT");

    const down = (async () => new Response("{}", { status: 503 })) as typeof fetch;
    expect(await sendTags(entry({ "7-1a": 0 }), SLOTS, down)).toEqual(entry({ "7-1a": 0 }));
    const offline = (async () => {
      throw new TypeError("offline");
    }) as typeof fetch;
    expect((await sendTags(entry({ "7-1a": 0 }), SLOTS, offline)).sentAt).toBeNull();
  });
});

describe("your claim after a run with tags", () => {
  const claim: Claim = { matchId: "qf1", playerKey: "p7", name: "Arjun", claimedAt: "2026-10-31T09:00:00Z", run: "r1", player: "abc" };
  const identity = (run: string, tagged: Record<string, string> = {}): MatchIdentity => ({ run, tagged, tag_moments: "tag_moments.json" });

  it("stays put in the run it was made in", () => {
    expect(resolveClaim(claim, identity("r1"))).toBe(claim);
    expect(resolveClaim(claim, undefined)).toBe(claim);
  });

  it("follows the name the new run gave your tags", () => {
    expect(resolveClaim(claim, identity("r2", { abc: "p12", other: "p7" }))).toEqual({ ...claim, playerKey: "p12", run: "r2" });
  });

  it("asks you to find yourself again when the new run has no tags of yours", () => {
    expect(resolveClaim(claim, identity("r2", { other: "p7" }))).toBeNull();
    expect(resolveClaim({ ...claim, player: undefined }, identity("r2"))).toBeNull();
  });

  it("lets a claim from before runs were tracked adopt this one", () => {
    const old: Claim = { matchId: "qf1", playerKey: "p7", name: "Arjun", claimedAt: "2026-10-01T09:00:00Z" };
    expect(resolveClaim(old, identity("r1"))).toEqual({ ...old, run: "r1" });
  });
});

describe("/api/tags/<match>", () => {
  it("is the tag store behind the sign-in", async () => {
    const { onRequest } = await import("../functions/api/tags/[match]");
    const env: TagsEnv = { ACCESS_TEAM_DOMAIN: TEAM, ACCESS_AUD: AUD, TAGS: new MemoryBucket(), TAGS_SALT: "pepper" };
    const response = await onRequest({ request: await put(tagFile()), env, params: { match: "qf1" } });
    expect(response.status).toBe(403);
  });
});
