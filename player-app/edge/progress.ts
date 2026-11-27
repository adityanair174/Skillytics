// A player's progress, kept with their sign-in so another phone picks up where they left off:
// who they are in their matches, their card's details and goal, the week and its sessions, the
// practice log, Read the game, the moments they kept, what they've watched. The app keeps it in
// the browser (src/data/*.ts) and sends it here (functions/api/progress.ts); this keeps one file
// per player, `progress/<player>.json` (schema skillytics_progress/1), in the same private R2
// bucket as the player tags. The player id is the tag store's salted hash of the sign-in email, so
// no email is stored; the file does hold what the player typed into the app (the name on their
// card, their practice notes). Players can delete it from You.
//
// Two devices can both change things between syncs, so every write here is merged with what's
// stored (mergeProgress), the same way the app merges on start: things that only grow (what you've
// watched, sessions done, days you read the game, your log) are combined; things you change (your
// card, the moments you kept, your plan) take the newer device's version.

import { remoteTeamKeys, verifyAccess, type AccessEnv, type TeamKeys, type Verdict } from "./access";
import { playerIdFor } from "./tags";

export const PROGRESS_SCHEMA = "skillytics_progress/1";

/** How each store merges: one side whole, the newer side per top-level entry, or a union of both. */
export type Strategy = "whole" | "entries" | "union";

/** The browser stores that travel with a player (device preferences like sound and zoom stay put). */
export const SYNCED_STORES: Record<string, Strategy> = {
  "skillytics.claim.v1": "whole",
  "skillytics.passport.v2": "entries",
  "skillytics.links.v1": "entries",
  "skillytics.plan.v1": "entries",
  "skillytics.saved.v1": "entries",
  "skillytics.lifecycle.v1": "union",
  "skillytics.block.v1": "union",
  "skillytics.log.v1": "union",
  "skillytics.read.v1": "union",
  "skillytics.story.v1": "union",
  "skillytics.reel.v1": "union",
  "skillytics.tags.v1": "union",
};

export interface ProgressDoc {
  schema: typeof PROGRESS_SCHEMA;
  /** each store's value, as the app keeps it; null for a store this player cleared (it stays cleared) */
  stores: Record<string, unknown>;
  /** when each store last changed on the device that changed it (ISO), to tell newer from older */
  stamps: Record<string, string>;
  updated_at_utc?: string;
}

export const emptyProgress = (): ProgressDoc => ({ schema: PROGRESS_SCHEMA, stores: {}, stamps: {} });

const isObject = (v: unknown): v is Record<string, unknown> => !!v && typeof v === "object" && !Array.isArray(v);
const isPrimitive = (v: unknown) => v === null || ["string", "number", "boolean"].includes(typeof v);
const hasId = (v: unknown): v is { id: unknown } => isObject(v) && "id" in v;

/** Both sides' entries; where both have a value, the newer side's wins, all the way down. */
function union(newer: unknown, older: unknown): unknown {
  if (Array.isArray(newer) && Array.isArray(older)) {
    if (newer.every(isPrimitive) && older.every(isPrimitive)) return [...newer, ...older.filter((x) => !newer.includes(x))];
    if (newer.every(hasId) && older.every(hasId)) {
      const ids = new Set(newer.map((x) => x.id));
      return [...newer, ...older.filter((x) => !ids.has(x.id))];
    }
    return newer;
  }
  if (isObject(newer) && isObject(older)) {
    const out: Record<string, unknown> = { ...older };
    for (const [k, v] of Object.entries(newer)) out[k] = k in older ? union(v, older[k]) : v;
    return out;
  }
  return newer === undefined ? older : newer;
}

function mergeStore(strategy: Strategy, newer: unknown, older: unknown): unknown {
  if (strategy === "whole") return newer;
  if (strategy === "entries") return isObject(newer) && isObject(older) ? { ...older, ...newer } : newer;
  return union(newer, older);
}

/** One player's progress from two places. `a` wins ties: the app passes its own copy first. */
export function mergeProgress(a: ProgressDoc, b: ProgressDoc): ProgressDoc {
  const out = emptyProgress();
  for (const [key, strategy] of Object.entries(SYNCED_STORES)) {
    const inA = key in a.stores;
    const inB = key in b.stores;
    if (!inA && !inB) continue;
    const sa = a.stamps[key] ?? "";
    const sb = b.stamps[key] ?? "";
    if (!inB) {
      out.stores[key] = a.stores[key];
      if (sa) out.stamps[key] = sa;
      continue;
    }
    if (!inA) {
      out.stores[key] = b.stores[key];
      if (sb) out.stamps[key] = sb;
      continue;
    }
    const aNewer = sa >= sb;
    out.stores[key] = aNewer ? mergeStore(strategy, a.stores[key], b.stores[key]) : mergeStore(strategy, b.stores[key], a.stores[key]);
    const stamp = aNewer ? sa : sb;
    if (stamp) out.stamps[key] = stamp;
  }
  return out;
}

const MAX_BODY_BYTES = 256 * 1024;
const STAMP = /^\d{4}-\d{2}-\d{2}T[\d:.]+Z$/;

/** A progress file as the app sends it: known stores only, each with a stamp that looks like one. */
export function checkProgress(body: unknown): { ok: true; doc: ProgressDoc } | { ok: false; reason: string } {
  if (!isObject(body)) return { ok: false, reason: "not a progress file" };
  if (body.schema !== PROGRESS_SCHEMA) return { ok: false, reason: `schema must be ${PROGRESS_SCHEMA}` };
  if (!isObject(body.stores) || !isObject(body.stamps)) return { ok: false, reason: "stores and stamps must be objects" };
  const doc = emptyProgress();
  for (const [key, value] of Object.entries(body.stores)) {
    if (!(key in SYNCED_STORES)) return { ok: false, reason: `unknown store ${key.slice(0, 40)}` };
    doc.stores[key] = value;
  }
  for (const [key, stamp] of Object.entries(body.stamps)) {
    if (!(key in SYNCED_STORES)) continue;
    if (typeof stamp !== "string" || !STAMP.test(stamp)) return { ok: false, reason: `a stamp for ${key} isn't a time` };
    doc.stamps[key] = stamp;
  }
  return { ok: true, doc };
}

/** The parts of an R2 bucket this uses. */
export interface ProgressBucket {
  get(key: string): Promise<{ text(): Promise<string> } | null>;
  put(key: string, value: string, options?: { httpMetadata?: { contentType?: string } }): Promise<unknown>;
  delete(key: string): Promise<unknown>;
}

export interface ProgressEnv extends AccessEnv {
  /** the player-tags bucket: progress files sit beside the tags, under progress/ */
  TAGS?: ProgressBucket;
  TAGS_SALT?: string;
}

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json", "Cache-Control": "no-store" } });

type Verify = (request: Request, env: ProgressEnv) => Promise<Verdict>;

/**
 * GET: your progress. PUT: merge yours into it, and get the merged copy back. DELETE: forget it.
 * Only for signed-in players, only their own file. `verify` is the sign-in check (swapped for a fixed
 * player in the local dev server and the tests).
 */
export function progressHandler(keys: TeamKeys = remoteTeamKeys(), now: () => Date = () => new Date(), verify?: Verify) {
  const check: Verify = verify ?? ((request, env) => verifyAccess(request, env, keys));
  return async (request: Request, env: ProgressEnv): Promise<Response> => {
    const verdict = await check(request, env);
    if (!verdict.ok) return json({ error: "sign in first" }, 403);
    if (!env.TAGS || !env.TAGS_SALT) return json({ error: "the progress store isn't set up yet" }, 503);
    const player = await playerIdFor(verdict.email, env.TAGS_SALT);
    const key = `progress/${player}.json`;
    const stored = async (): Promise<ProgressDoc | null> => {
      const file = await env.TAGS!.get(key);
      if (!file) return null;
      const checked = checkProgress(JSON.parse(await file.text()));
      return checked.ok ? checked.doc : null;
    };

    if (request.method === "GET") return json({ doc: await stored() });
    if (request.method === "DELETE") {
      await env.TAGS.delete(key);
      return json({ deleted: true });
    }
    if (request.method !== "PUT") return new Response(null, { status: 405, headers: { Allow: "GET, PUT, DELETE" } });

    if (Number(request.headers.get("Content-Length") ?? 0) > MAX_BODY_BYTES) return json({ error: "too big" }, 413);
    const text = await request.text();
    if (new TextEncoder().encode(text).length > MAX_BODY_BYTES) return json({ error: "too big" }, 413);
    let body: unknown;
    try {
      body = JSON.parse(text);
    } catch {
      return json({ error: "not JSON" }, 400);
    }
    const checked = checkProgress(body);
    if (!checked.ok) return json({ error: checked.reason }, 400);
    const existing = await stored();
    const merged = existing ? mergeProgress(checked.doc, existing) : checked.doc;
    merged.updated_at_utc = now().toISOString();
    await env.TAGS.put(key, JSON.stringify(merged), { httpMetadata: { contentType: "application/json" } });
    return json({ doc: merged });
  };
}
