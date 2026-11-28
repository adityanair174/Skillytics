import { beforeEach, describe, expect, it, vi } from "vitest";
import { PROGRESS_SCHEMA, type ProgressDoc } from "../edge/progress";

// The app's side of progress sync, against an in-memory stand-in for the browser's storage.

class MemoryStorage {
  map = new Map<string, string>();
  getItem(k: string) {
    return this.map.has(k) ? this.map.get(k)! : null;
  }
  setItem(k: string, v: string) {
    this.map.set(k, String(v));
  }
  removeItem(k: string) {
    this.map.delete(k);
  }
}

const storage = new MemoryStorage();
vi.stubGlobal("window", { localStorage: storage, setTimeout: globalThis.setTimeout.bind(globalThis), clearTimeout: globalThis.clearTimeout.bind(globalThis) });
// pushes after a pull go nowhere in a test
vi.stubGlobal("fetch", async () => new Response("{}", { status: 200, headers: { "Content-Type": "application/json" } }));
const sync = await import("../src/data/sync");

const T1 = "2026-11-28T10:00:00.000Z";
const T2 = "2026-11-28T11:00:00.000Z";
const set = (k: string, v: unknown) => storage.setItem(k, JSON.stringify(v));
const get = (k: string) => JSON.parse(storage.getItem(k) ?? "null");
const stamp = (stamps: Record<string, string>) => storage.setItem("skillytics.sync.v1", JSON.stringify(stamps));

const respond = (body: unknown, status = 200, type = "application/json") => (async () => new Response(JSON.stringify(body), { status, headers: { "Content-Type": type } })) as unknown as typeof fetch;

beforeEach(() => storage.map.clear());

describe("this device's progress", () => {
  it("is the stores that travel, never device preferences", () => {
    set("skillytics.saved.v1", { "g:p": ["m"] });
    set("skillytics.sound.v1", true);
    set("skillytics.reel.zoom", "wide");
    stamp({ "skillytics.saved.v1": T1 });
    const doc = sync.localDoc();
    expect(Object.keys(doc.stores)).toEqual(["skillytics.saved.v1"]);
    expect(doc.stamps).toEqual({ "skillytics.saved.v1": T1 });
  });

  it("notes when a store changes, and only stores that travel", () => {
    sync.noteWrite("skillytics.read.v1");
    sync.noteWrite("skillytics.sound.v1");
    expect(Object.keys(get("skillytics.sync.v1"))).toEqual(["skillytics.read.v1"]);
  });

  it("sends a clearing as a clearing, so it stays cleared on other phones", () => {
    set("skillytics.claim.v1", { matchId: "g", playerKey: "p" });
    sync.noteWrite("skillytics.claim.v1");
    storage.removeItem("skillytics.claim.v1");
    expect(sync.localDoc().stores["skillytics.claim.v1"]).toBeNull();
  });
});

describe("bringing in your sign-in's progress on start", () => {
  it("merges it with this device's: what only grows is combined, the newer claim wins", async () => {
    set("skillytics.read.v1", { "g:p": { "2026-11-27": { ids: ["a"], results: { a: "spot" }, done: true } } });
    set("skillytics.claim.v1", { matchId: "g", playerKey: "p", name: "Old" });
    stamp({ "skillytics.read.v1": T1, "skillytics.claim.v1": T1 });
    const remote: ProgressDoc = {
      schema: PROGRESS_SCHEMA,
      stores: {
        "skillytics.read.v1": { "g:p": { "2026-11-28": { ids: ["b"], results: {}, done: false } } },
        "skillytics.claim.v1": { matchId: "g", playerKey: "p", name: "Arjun" },
      },
      stamps: { "skillytics.read.v1": T2, "skillytics.claim.v1": T2 },
    };
    await sync.pullProgress(respond({ doc: remote }));
    expect(Object.keys(get("skillytics.read.v1")["g:p"]).sort()).toEqual(["2026-11-27", "2026-11-28"]);
    expect(get("skillytics.claim.v1").name).toBe("Arjun");
    expect(get("skillytics.sync.v1")["skillytics.claim.v1"]).toBe(T2);
  });

  it("knows you on a new phone: an empty device takes everything", async () => {
    const remote: ProgressDoc = { schema: PROGRESS_SCHEMA, stores: { "skillytics.claim.v1": { matchId: "g", playerKey: "p8" } }, stamps: { "skillytics.claim.v1": T1 } };
    await sync.pullProgress(respond({ doc: remote }));
    expect(get("skillytics.claim.v1")).toEqual({ matchId: "g", playerKey: "p8" });
  });

  it("clears what another phone cleared more recently", async () => {
    set("skillytics.claim.v1", { matchId: "g", playerKey: "p" });
    stamp({ "skillytics.claim.v1": T1 });
    await sync.pullProgress(respond({ doc: { schema: PROGRESS_SCHEMA, stores: { "skillytics.claim.v1": null }, stamps: { "skillytics.claim.v1": T2 } } }));
    expect(storage.getItem("skillytics.claim.v1")).toBeNull();
  });

  it("leaves this device alone without a progress store, offline, or on a sign-in page", async () => {
    set("skillytics.saved.v1", { "g:p": ["m"] });
    await sync.pullProgress(respond({ error: "not set up" }, 503));
    await sync.pullProgress((async () => {
      throw new Error("offline");
    }) as unknown as typeof fetch);
    await sync.pullProgress(respond("<html>sign in</html>", 200, "text/html"));
    expect(get("skillytics.saved.v1")).toEqual({ "g:p": ["m"] });
  });
});
