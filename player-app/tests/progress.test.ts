import { describe, expect, it } from "vitest";
import { PROGRESS_SCHEMA, type ProgressDoc, checkProgress, emptyProgress, mergeProgress, progressHandler } from "../edge/progress";

const T1 = "2026-11-28T10:00:00.000Z";
const T2 = "2026-11-28T11:00:00.000Z";

const doc = (stores: Record<string, unknown>, stamps: Record<string, string>): ProgressDoc => ({ schema: PROGRESS_SCHEMA, stores, stamps });

describe("merging one player's progress from two devices", () => {
  it("fills in whatever only one side has", () => {
    const m = mergeProgress(doc({ "skillytics.saved.v1": { "g:p": ["a"] } }, { "skillytics.saved.v1": T1 }), doc({ "skillytics.read.v1": { x: 1 } }, { "skillytics.read.v1": T2 }));
    expect(Object.keys(m.stores).sort()).toEqual(["skillytics.read.v1", "skillytics.saved.v1"]);
    expect(m.stamps).toEqual({ "skillytics.saved.v1": T1, "skillytics.read.v1": T2 });
  });

  it("takes the newer device's claim whole", () => {
    const older = doc({ "skillytics.claim.v1": { matchId: "a", playerKey: "p1", name: "Old" } }, { "skillytics.claim.v1": T1 });
    const newer = doc({ "skillytics.claim.v1": { matchId: "b", playerKey: "p2" } }, { "skillytics.claim.v1": T2 });
    expect(mergeProgress(older, newer).stores["skillytics.claim.v1"]).toEqual({ matchId: "b", playerKey: "p2" });
    expect(mergeProgress(newer, older).stores["skillytics.claim.v1"]).toEqual({ matchId: "b", playerKey: "p2" });
  });

  it("takes the newer side per entry for things you change, so an unkept moment stays unkept", () => {
    const phone = doc({ "skillytics.saved.v1": { "g4:p8": ["m1"], "g2:p14": ["x"] } }, { "skillytics.saved.v1": T2 });
    const laptop = doc({ "skillytics.saved.v1": { "g4:p8": ["m1", "m2"], "qf:p3": ["y"] } }, { "skillytics.saved.v1": T1 });
    expect(mergeProgress(laptop, phone).stores["skillytics.saved.v1"]).toEqual({ "g4:p8": ["m1"], "g2:p14": ["x"], "qf:p3": ["y"] });
  });

  it("combines things that only grow: days read, sessions done, the practice log", () => {
    const a = doc(
      {
        "skillytics.read.v1": { "g4:p8": { "2026-11-27": { ids: ["s1"], results: { s1: "spot" }, done: true } } },
        "skillytics.block.v1": { b1: { s1: T1 } },
        "skillytics.log.v1": [{ id: "l1", minutes: 12 }],
      },
      { "skillytics.read.v1": T2, "skillytics.block.v1": T1, "skillytics.log.v1": T1 },
    );
    const b = doc(
      {
        "skillytics.read.v1": { "g4:p8": { "2026-11-28": { ids: ["s2"], results: {}, done: false } } },
        "skillytics.block.v1": { b1: { s2: T2 } },
        "skillytics.log.v1": [{ id: "l2", minutes: 20 }, { id: "l1", minutes: 99 }],
      },
      { "skillytics.read.v1": T1, "skillytics.block.v1": T2, "skillytics.log.v1": T2 },
    );
    const m = mergeProgress(a, b);
    expect(Object.keys((m.stores["skillytics.read.v1"] as Record<string, Record<string, unknown>>)["g4:p8"]).sort()).toEqual(["2026-11-27", "2026-11-28"]);
    expect(m.stores["skillytics.block.v1"]).toEqual({ b1: { s1: T1, s2: T2 } });
    // the same log entry on both: the newer side's copy, each entry once
    expect(m.stores["skillytics.log.v1"]).toEqual([{ id: "l2", minutes: 20 }, { id: "l1", minutes: 99 }]);
  });

  it("lets the first side win a tie, so the app's own copy stands", () => {
    const mine = doc({ "skillytics.passport.v2": { p8: { goal: "engine" } } }, { "skillytics.passport.v2": T1 });
    const theirs = doc({ "skillytics.passport.v2": { p8: { goal: "ball" } } }, { "skillytics.passport.v2": T1 });
    expect(mergeProgress(mine, theirs).stores["skillytics.passport.v2"]).toEqual({ p8: { goal: "engine" } });
  });
});

describe("what a device may send", () => {
  it("is only the stores that travel, each with a real time", () => {
    expect(checkProgress(doc({ "skillytics.saved.v1": {} }, { "skillytics.saved.v1": T1 })).ok).toBe(true);
    expect(checkProgress({ ...doc({}, {}), schema: "x" }).ok).toBe(false);
    expect(checkProgress(doc({ "skillytics.sound.v1": true }, {})).ok).toBe(false);
    expect(checkProgress(doc({ "skillytics.saved.v1": {} }, { "skillytics.saved.v1": "yesterday" })).ok).toBe(false);
  });
});

/** An in-memory bucket, standing in for R2. */
function bucket() {
  const files = new Map<string, string>();
  return {
    files,
    get: async (key: string) => (files.has(key) ? { text: async () => files.get(key)! } : null),
    put: async (key: string, value: string) => void files.set(key, value),
    delete: async (key: string) => void files.delete(key),
  };
}

const as = (email: string | null) => async () => (email ? { ok: true as const, email } : { ok: false as const, reason: "no token" });
const req = (method: string, body?: unknown) => new Request("https://app.skillytics.pro/api/progress", { method, body: body === undefined ? undefined : JSON.stringify(body) });
const now = () => new Date(T2);

describe("the progress store", () => {
  it("is only for signed-in players, and says so when it isn't set up", async () => {
    const b = bucket();
    expect((await progressHandler(undefined, now, as(null))(req("GET"), { TAGS: b, TAGS_SALT: "s" } as never)).status).toBe(403);
    expect((await progressHandler(undefined, now, as("a@b.co"))(req("GET"), {} as never)).status).toBe(503);
  });

  it("keeps each player's own file under progress/, named by the salted hash of their email", async () => {
    const b = bucket();
    const env = { TAGS: b, TAGS_SALT: "salt" } as never;
    const put = await progressHandler(undefined, now, as("Arjun@Example.com"))(req("PUT", doc({ "skillytics.saved.v1": { "g:p": ["m"] } }, { "skillytics.saved.v1": T1 })), env);
    expect(put.status).toBe(200);
    const [key] = [...b.files.keys()];
    expect(key).toMatch(/^progress\/[0-9a-f]{24}\.json$/);
    expect(b.files.get(key)).not.toMatch(/arjun|example/i);
    // the same email in any case is the same player; another email can't see it
    const mine = await (await progressHandler(undefined, now, as("arjun@example.com"))(req("GET"), env)).json();
    expect(mine.doc.stores["skillytics.saved.v1"]).toEqual({ "g:p": ["m"] });
    const someoneElse = await (await progressHandler(undefined, now, as("sam@example.com"))(req("GET"), env)).json();
    expect(someoneElse.doc).toBeNull();
  });

  it("merges what a second device sends with what the first one saved", async () => {
    const b = bucket();
    const env = { TAGS: b, TAGS_SALT: "salt" } as never;
    const handle = progressHandler(undefined, now, as("p@x.co"));
    await handle(req("PUT", doc({ "skillytics.story.v1": { "g:p": T1 } }, { "skillytics.story.v1": T1 })), env);
    const second = await (await handle(req("PUT", doc({ "skillytics.reel.v1": { "g:p": T2 } }, { "skillytics.reel.v1": T2 })), env)).json();
    expect(Object.keys(second.doc.stores).sort()).toEqual(["skillytics.reel.v1", "skillytics.story.v1"]);
    expect(second.doc.updated_at_utc).toBe(T2);
  });

  it("forgets everything on delete", async () => {
    const b = bucket();
    const env = { TAGS: b, TAGS_SALT: "salt" } as never;
    const handle = progressHandler(undefined, now, as("p@x.co"));
    await handle(req("PUT", emptyProgress()), env);
    expect(b.files.size).toBe(1);
    expect((await handle(req("DELETE"), env)).status).toBe(200);
    expect(b.files.size).toBe(0);
  });

  it("refuses files that aren't progress, or are too big", async () => {
    const env = { TAGS: bucket(), TAGS_SALT: "salt" } as never;
    const handle = progressHandler(undefined, now, as("p@x.co"));
    expect((await handle(req("PUT", { schema: "nope" }), env)).status).toBe(400);
    const huge = doc({ "skillytics.log.v1": [{ id: "x", note: "a".repeat(300 * 1024) }] }, {});
    expect((await handle(req("PUT", huge), env)).status).toBe(413);
  });
});
