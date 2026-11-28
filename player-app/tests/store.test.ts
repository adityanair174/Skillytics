import { afterEach, describe, expect, it } from "vitest";
import {
  type Catalog,
  type MatchBucket,
  type StoreObjectBody,
  matchesHandler,
  mergeCatalog,
  publishedMatch,
  storeHandler,
} from "../edge/store";
import { MAIN_MATCH, MATCHES, loadCatalog, matchBase, setCatalog, yourMatchId } from "../src/data/matches";
import shippedJson from "../src/data/matches.json";

// ---- the store the cloud publishes to (edge/store.ts) --------------------------------------------
const shipped = shippedJson as Catalog;
const QF1 = "prokick-qf-2025-07-05-16-52-17-qf1";
const NEXT = "prokick-2026-11-15-19-02-11-a1b2c3";

const entry = (id: string, order: number, extra: Record<string, unknown> = {}) => ({
  schema: "skillytics_app_catalog_entry/1",
  id,
  title: "Sat 5 Jul",
  when: "Saturday 5 July 2025",
  order,
  path: `matches/${id}/runs/20261030222139/`,
  run: `${id}@2026-10-30T22:21:39+00:00`,
  ...extra,
});

const CLIP = Uint8Array.from({ length: 5000 }, (_, i) => i % 251);

/** An R2 bucket in memory, with the calls the store makes. */
class MemoryBucket implements MatchBucket {
  objects = new Map<string, Uint8Array>();
  gets: { key: string; range?: { offset: number; length: number } }[] = [];
  put(key: string, value: string | Uint8Array) {
    this.objects.set(key, typeof value === "string" ? new TextEncoder().encode(value) : value);
  }
  async head(key: string) {
    const value = this.objects.get(key);
    return value ? { size: value.byteLength, httpEtag: `"${key.length}"` } : null;
  }
  async get(key: string, options?: { range?: { offset: number; length: number } }): Promise<StoreObjectBody | null> {
    this.gets.push({ key, range: options?.range });
    const value = this.objects.get(key);
    if (!value) return null;
    const part = options?.range ? value.slice(options.range.offset, options.range.offset + options.range.length) : value;
    const body = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(part);
        controller.close();
      },
    });
    return { size: value.byteLength, body, text: async () => new TextDecoder().decode(part) };
  }
  async list({ prefix, cursor }: { prefix: string; cursor?: string }) {
    const keys = [...this.objects.keys()].filter((k) => k.startsWith(prefix)).sort();
    const start = cursor ? Number(cursor) : 0;
    const page = keys.slice(start, start + 2); // small pages, so paging is exercised
    return { objects: page.map((key) => ({ key })), truncated: start + 2 < keys.length, cursor: String(start + 2) };
  }
}

const get = (path: string, headers: Record<string, string> = {}, method = "GET") =>
  new Request(`https://app.skillytics.pro/${path}`, { method, headers });

describe("the list of matches", () => {
  it("adds the published matches after the shipped ones, and starts new players in the newest", async () => {
    const bucket = new MemoryBucket();
    bucket.put(`catalog/${QF1}.json`, JSON.stringify(entry(QF1, 20250705165217)));
    bucket.put(`catalog/${NEXT}.json`, JSON.stringify(entry(NEXT, 20261115190211)));
    bucket.put("catalog/broken.json", "{not json");
    bucket.put("catalog/game4.json", JSON.stringify(entry("game4", 1))); // can't replace a shipped match
    const res = await matchesHandler(shipped)(get("api/matches"), { MATCHES: bucket });
    expect(res.headers.get("Cache-Control")).toBe("no-store");
    const catalog = (await res.json()) as Catalog;
    expect(catalog.main).toBe(NEXT);
    expect(catalog.matches.map((m) => m.id)).toEqual(["game2", "game4", QF1, NEXT]);
    expect(catalog.matches[2].base).toBe(`store/matches/${QF1}/runs/20261030222139/`);
  });

  it("still lists the shipped matches without the store", async () => {
    const res = await matchesHandler(shipped)(get("api/matches"), {});
    expect(await res.json()).toEqual(shipped);
    class DownBucket extends MemoryBucket {
      async list(): Promise<never> {
        throw new Error("R2 down");
      }
    }
    const down = new DownBucket();
    expect(await (await matchesHandler(shipped)(get("api/matches"), { MATCHES: down })).json()).toEqual(shipped);
  });

  it("takes only sound entries: id, order and a folder of that match's own", () => {
    const key = `catalog/${QF1}.json`;
    expect(publishedMatch(entry(QF1, 1), key)?.id).toBe(QF1);
    expect(publishedMatch(entry(QF1, 1), "catalog/other.json")).toBeNull();
    expect(publishedMatch(entry(QF1, 1, { schema: "v0" }), key)).toBeNull();
    expect(publishedMatch(entry(QF1, 1.5), key)).toBeNull();
    expect(publishedMatch(entry(QF1, 1, { path: `matches/${NEXT}/runs/1/` }), key)).toBeNull();
    expect(publishedMatch(entry(QF1, 1, { path: `matches/${QF1}/runs/../../x/` }), key)).toBeNull();
    expect(publishedMatch(entry("Bad Id", 1), "catalog/Bad Id.json")).toBeNull();
  });

  it("never lets two matches share an order", () => {
    const merged = mergeCatalog(shipped, [
      { id: "a", title: "A", when: "", order: 7 },
      { id: "b", title: "B", when: "", order: 7 },
      { id: "c", title: "C", when: "", order: shipped.matches[0].order },
    ]);
    expect(merged.matches.map((m) => m.id)).toEqual(["game2", "game4", "a"]);
  });
});

describe("a published match's files", () => {
  const key = `matches/${QF1}/runs/20261030222139/replay/left.mp4`;
  const bucket = new MemoryBucket();
  bucket.put(key, CLIP);
  bucket.put(`matches/${QF1}/runs/20261030222139/match.json`, "{}");
  const serve = (headers: Record<string, string> = {}, path = key, method = "GET") =>
    storeHandler()(get(`store/${path}`, headers, method), { MATCHES: bucket }, path);

  it("serves the whole file, typed, privately cached", async () => {
    const res = await serve();
    expect(res.status).toBe(200);
    expect(res.headers.get("Content-Type")).toBe("video/mp4");
    expect(res.headers.get("Content-Length")).toBe("5000");
    expect(res.headers.get("Accept-Ranges")).toBe("bytes");
    expect(res.headers.get("Cache-Control")).toBe("private, no-cache");
    expect(new Uint8Array(await res.arrayBuffer())).toEqual(CLIP);
    // checked each time: unchanged is a 304 with no body
    const again = await serve({ "If-None-Match": res.headers.get("ETag") ?? "" });
    expect(again.status).toBe(304);
    expect(again.body).toBeNull();
    const json = await serve({}, `matches/${QF1}/runs/20261030222139/match.json`);
    expect(json.headers.get("Content-Type")).toBe("application/json");
  });

  it("serves byte ranges from the store itself (Safari needs them for the footage)", async () => {
    bucket.gets = [];
    const res = await serve({ Range: "bytes=1000-1999" });
    expect(res.status).toBe(206);
    expect(res.headers.get("Content-Range")).toBe("bytes 1000-1999/5000");
    expect(res.headers.get("Content-Length")).toBe("1000");
    expect(new Uint8Array(await res.arrayBuffer())).toEqual(CLIP.slice(1000, 2000));
    expect(bucket.gets).toEqual([{ key, range: { offset: 1000, length: 1000 } }]); // only those bytes are read
    const tail = await serve({ Range: "bytes=-100" });
    expect(tail.headers.get("Content-Range")).toBe("bytes 4900-4999/5000");
    expect((await serve({ Range: "bytes=9000-" })).status).toBe(416);
    expect((await serve({ Range: "bytes=0-10", "If-Range": '"stale"' })).status).toBe(200);
  });

  it("answers HEAD with the size and nothing else", async () => {
    const res = await serve({}, key, "HEAD");
    expect(res.status).toBe(200);
    expect(res.headers.get("Content-Length")).toBe("5000");
    expect(res.body).toBeNull();
  });

  it("serves only published matches' files, and nothing without the store", async () => {
    expect((await serve({}, "catalog/x.json")).status).toBe(404);
    expect((await serve({}, `matches/${QF1}/../../catalog/x.json`)).status).toBe(404);
    expect((await serve({}, `matches/${QF1}/runs//x`)).status).toBe(404);
    expect((await serve({}, `matches/${QF1}/runs/1/missing.json`)).status).toBe(404);
    expect((await storeHandler()(get(`store/${key}`), {}, key)).status).toBe(404);
    expect((await serve({}, key, "PUT")).status).toBe(405);
  });
});

// ---- the app's side (src/data/matches.ts) --------------------------------------------------------
describe("the app's match list", () => {
  afterEach(() => {
    setCatalog(shipped);
  });

  const published = (): Catalog => mergeCatalog(shipped, [publishedMatch(entry(QF1, 20250705165217), `catalog/${QF1}.json`)!]);

  it("reads the list once at start, and keeps the shipped one if it can't", async () => {
    const respond = (body: unknown, type = "application/json") =>
      (async () => new Response(JSON.stringify(body), { headers: { "Content-Type": type } })) as unknown as typeof fetch;
    await loadCatalog(respond(published()));
    expect(MATCHES.map((m) => m.id)).toEqual([QF1, "game2", "game4"]); // oldest first: QF-1 was in July 2025
    expect(MAIN_MATCH).toBe(QF1);
    expect(matchBase(QF1)).toBe(`/store/matches/${QF1}/runs/20261030222139/`);
    expect(matchBase("game4")).toBe("/data/game4/");

    setCatalog(shipped);
    await loadCatalog(respond("<!doctype html>", "text/html")); // the dev server's page, not the API
    await loadCatalog((async () => Promise.reject(new Error("offline"))) as unknown as typeof fetch);
    await loadCatalog(respond({ main: "nope", matches: [] }));
    expect(MATCHES.map((m) => m.id)).toEqual(["game2", "game4"]);
    expect(MAIN_MATCH).toBe("game4");
  });

  it("opens on the match you found yourself in, else the one your link named, else the newest", () => {
    setCatalog(published());
    expect(yourMatchId({ matchId: "game4" }, QF1)).toBe("game4");
    expect(yourMatchId(null, "game2")).toBe("game2");
    expect(yourMatchId(null, null)).toBe(QF1);
    // a link to a match that isn't in the list, or a claim on a match taken out of the app
    expect(yourMatchId(null, "gone")).toBe(QF1);
    expect(yourMatchId({ matchId: "gone" }, null)).toBe(QF1);
  });
});
