// The matches the cloud publishes by itself. Once a match's finish succeeds (and its ground has recorded
// consent), product_pipeline/app_publish.py writes the match's bundle to an R2 bucket that this Pages
// project binds as MATCHES:
//
//   matches/<match>/runs/<run>/...   a run's files: match.json, tracks.json, images, footage
//   catalog/<match>.json             the match's entry in the app's list, written once every file is there
//
// GET /api/matches is the app's list: the matches it ships with (src/data/matches.json, under data/)
// and the published ones, the newest of which is where a new player starts. GET /store/<key> serves a
// published file, in byte ranges for the footage. Both sit behind the Access check in
// functions/_middleware.ts, like everything else. A new match needs no deploy.

import { parseRange } from "./ranges";

export const CATALOG_ENTRY_SCHEMA = "skillytics_app_catalog_entry/1";
/** Where the app finds the store's files, relative to the app's root. */
export const STORE_ROUTE = "store/";
const MATCH_ID = /^[a-z0-9-]{1,64}$/;

export interface CatalogMatch {
  id: string;
  title: string;
  order: number;
  when: string;
  /** a published match's folder, relative to the app's root; shipped matches live under data/<id>/ */
  base?: string;
}

export interface Catalog {
  main: string;
  matches: CatalogMatch[];
}

/** The parts of an R2 object and bucket this uses. */
export interface StoreObject {
  size: number;
  httpEtag?: string;
  httpMetadata?: { contentType?: string };
}

export interface StoreObjectBody extends StoreObject {
  body: ReadableStream<Uint8Array>;
  text(): Promise<string>;
}

export interface MatchBucket {
  head(key: string): Promise<StoreObject | null>;
  get(key: string, options?: { range?: { offset: number; length: number } }): Promise<StoreObjectBody | null>;
  list(options: { prefix: string; cursor?: string }): Promise<{ objects: { key: string }[]; truncated: boolean; cursor?: string }>;
}

export interface StoreEnv {
  /** R2 bucket binding for the published matches */
  MATCHES?: MatchBucket;
}

/** A catalog entry as the app lists it, or null if it isn't a sound one. */
export function publishedMatch(entry: unknown, key: string): CatalogMatch | null {
  if (!entry || typeof entry !== "object") return null;
  const e = entry as Record<string, unknown>;
  const id = e.id;
  const path = e.path;
  if (e.schema !== CATALOG_ENTRY_SCHEMA || typeof id !== "string" || !MATCH_ID.test(id) || key !== `catalog/${id}.json`) return null;
  if (typeof e.title !== "string" || !e.title.trim() || typeof e.when !== "string") return null;
  if (typeof e.order !== "number" || !Number.isSafeInteger(e.order)) return null;
  if (typeof path !== "string" || !path.startsWith(`matches/${id}/runs/`) || !path.endsWith("/") || !safeKey(path.slice(0, -1))) return null;
  return { id, title: e.title, order: e.order, when: e.when, base: `${STORE_ROUTE}${path}` };
}

/** Every sound entry in the store's catalog. */
export async function publishedMatches(bucket: MatchBucket): Promise<CatalogMatch[]> {
  const keys: string[] = [];
  let cursor: string | undefined;
  do {
    const page = await bucket.list({ prefix: "catalog/", cursor });
    keys.push(...page.objects.map((o) => o.key).filter((k) => k.endsWith(".json")));
    cursor = page.truncated ? page.cursor : undefined;
  } while (cursor);
  const entries = await Promise.all(
    keys.map(async (key) => {
      try {
        const object = await bucket.get(key);
        return object ? publishedMatch(JSON.parse(await object.text()), key) : null;
      } catch {
        return null; // one bad entry never hides the others
      }
    }),
  );
  return entries.filter((m): m is CatalogMatch => m !== null);
}

/**
 * The app's list: the matches it ships with, then the published ones in the order they were played.
 * A published match can't take a shipped one's id or order (it is left out). A new player starts in
 * the newest published match (or the shipped main one while nothing is published).
 */
export function mergeCatalog(shipped: Catalog, published: CatalogMatch[]): Catalog {
  const ids = new Set(shipped.matches.map((m) => m.id));
  const orders = new Set(shipped.matches.map((m) => m.order));
  const added: CatalogMatch[] = [];
  for (const match of [...published].sort((a, b) => a.order - b.order)) {
    if (ids.has(match.id) || orders.has(match.order)) continue;
    ids.add(match.id);
    orders.add(match.order);
    added.push(match);
  }
  const newest = added.reduce<CatalogMatch | null>((best, m) => (!best || m.order > best.order ? m : best), null);
  return { main: newest?.id ?? shipped.main, matches: [...shipped.matches, ...added] };
}

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json", "Cache-Control": "no-store" } });

/** GET /api/matches. Without the store (not bound yet, or down), the shipped matches still show. */
export function matchesHandler(shipped: Catalog) {
  return async (request: Request, env: StoreEnv): Promise<Response> => {
    if (request.method !== "GET" && request.method !== "HEAD") return new Response(null, { status: 405, headers: { Allow: "GET, HEAD" } });
    let published: CatalogMatch[] = [];
    if (env.MATCHES) {
      try {
        published = await publishedMatches(env.MATCHES);
      } catch {
        // the store is unreachable: list what ships with the app
      }
    }
    return json(mergeCatalog(shipped, published));
  };
}

/** Only files of published matches, by plain keys: no empty, `.` or `..` parts. */
function safeKey(key: string): boolean {
  const parts = key.split("/");
  return parts[0] === "matches" && parts.length >= 2 && parts.every((p) => p !== "" && p !== "." && p !== ".." && !p.includes("\\"));
}

const TYPES: Record<string, string> = { json: "application/json", jpg: "image/jpeg", jpeg: "image/jpeg", png: "image/png", mp4: "video/mp4" };

/** GET or HEAD /store/<key>: a published file, the whole of it or one byte range (the footage). */
export function storeHandler() {
  return async (request: Request, env: StoreEnv, key: string): Promise<Response> => {
    if (request.method !== "GET" && request.method !== "HEAD") return new Response(null, { status: 405, headers: { Allow: "GET, HEAD" } });
    const notFound = () => new Response("Not found", { status: 404, headers: { "Cache-Control": "no-store" } });
    if (!env.MATCHES || !safeKey(key)) return notFound();
    const info = await env.MATCHES.head(key);
    if (!info) return notFound();

    const headers = new Headers({
      "Content-Type": info.httpMetadata?.contentType ?? TYPES[key.split(".").pop()?.toLowerCase() ?? ""] ?? "application/octet-stream",
      "Accept-Ranges": "bytes",
      // Kept on the device but checked each time (a 304 when unchanged): publishing a run again writes
      // its folder again. Private: only signed-in players get them.
      "Cache-Control": "private, no-cache",
    });
    if (info.httpEtag) headers.set("ETag", info.httpEtag);
    if (info.httpEtag && request.headers.get("If-None-Match") === info.httpEtag && !request.headers.get("Range")) {
      return new Response(null, { status: 304, headers });
    }
    if (request.method === "HEAD") {
      headers.set("Content-Length", String(info.size));
      return new Response(null, { status: 200, headers });
    }

    const range = request.headers.get("Range");
    const ifRange = request.headers.get("If-Range");
    const span = range && (ifRange === null || ifRange === info.httpEtag) ? parseRange(range, info.size) : null;
    if (span === "unsatisfiable") {
      headers.set("Content-Range", `bytes */${info.size}`);
      return new Response(null, { status: 416, headers });
    }
    const object = await env.MATCHES.get(key, span ? { range: { offset: span.start, length: span.end - span.start + 1 } } : undefined);
    if (!object) return notFound();
    if (!span) {
      headers.set("Content-Length", String(info.size));
      return new Response(object.body, { status: 200, headers });
    }
    headers.set("Content-Range", `bytes ${span.start}-${span.end}/${info.size}`);
    headers.set("Content-Length", String(span.end - span.start + 1));
    return new Response(object.body, { status: 206, headers });
  };
}
