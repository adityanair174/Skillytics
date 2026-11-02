// Where a player's tags go. After "Yes, that's me" the app shows a few moments of the match and the
// player taps themselves in each (src/data/tags.ts); a tap is the camera, the frame and the box they
// tapped, all of them the pipeline's own. The app sends them here (functions/api/tags/[match].ts) and
// this keeps one file per player per match in an R2 bucket, `tags/<match>/<player>.json` (schema
// player_tags/1). `python -m product_pipeline.player_tags seeds` turns a match's files into identity
// seeds. Nothing else is kept: the player id is a salted hash of the sign-in email, and no photo,
// name or email is stored. Set up in docs/launch/skillytics-pro.md ("Player tags").

import { remoteTeamKeys, verifyAccess, type AccessEnv, type TeamKeys } from "./access";

/** The parts of an R2 bucket this uses. */
export interface TagBucket {
  get(key: string): Promise<{ text(): Promise<string> } | null>;
  put(key: string, value: string, options?: { httpMetadata?: { contentType?: string } }): Promise<unknown>;
}

export interface TagsEnv extends AccessEnv {
  /** R2 bucket binding for the tag files */
  TAGS?: TagBucket;
  /** secret mixed into the player id, so the id can't be worked back to an email */
  TAGS_SALT?: string;
}

export const PLAYER_TAGS_SCHEMA = "player_tags/1";
const MATCH_ID = /^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/;
const MOMENT_ID = /^[A-Za-z0-9_-]{1,32}$/;
const MAX_TAGS = 40;
const MAX_BODY_BYTES = 32 * 1024;

export interface PlayerTag {
  camera: "left" | "right";
  frame_index: number;
  bbox_xyxy: [number, number, number, number];
  t?: number;
  moment?: string;
}

export interface PlayerTagsDoc {
  schema: typeof PLAYER_TAGS_SCHEMA;
  match_id: string;
  player: string;
  tags: PlayerTag[];
  not_here: string[];
  updated_at_utc: string;
}

/** The player's id in the tag store and the pipeline's seeds: the same for every match. */
export async function playerIdFor(email: string, salt: string): Promise<string> {
  const bytes = new TextEncoder().encode(`${salt}:${email.trim().toLowerCase()}`);
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  return Array.from(digest.slice(0, 12), (b) => b.toString(16).padStart(2, "0")).join("");
}

const isNumber = (value: unknown): value is number => typeof value === "number" && Number.isFinite(value);

/** A tag file as the app sends it: its tags and the moments the player wasn't in. */
export function checkTags(body: unknown, matchId: string): { ok: true; tags: PlayerTag[]; notHere: string[] } | { ok: false; reason: string } {
  if (!body || typeof body !== "object") return { ok: false, reason: "not a tag file" };
  const doc = body as Record<string, unknown>;
  if (doc.schema !== PLAYER_TAGS_SCHEMA) return { ok: false, reason: `schema must be ${PLAYER_TAGS_SCHEMA}` };
  if (doc.match_id !== matchId) return { ok: false, reason: "the file is for another match" };
  const rawTags = doc.tags ?? [];
  const rawNotHere = doc.not_here ?? [];
  if (!Array.isArray(rawTags) || rawTags.length > MAX_TAGS) return { ok: false, reason: `tags must be a list of at most ${MAX_TAGS}` };
  if (!Array.isArray(rawNotHere) || rawNotHere.length > MAX_TAGS || !rawNotHere.every((m) => typeof m === "string" && MOMENT_ID.test(m))) {
    return { ok: false, reason: "not_here must be a short list of moment ids" };
  }
  const tags: PlayerTag[] = [];
  for (const raw of rawTags) {
    const tag = raw as Record<string, unknown>;
    const box = tag?.bbox_xyxy;
    if (
      !tag ||
      (tag.camera !== "left" && tag.camera !== "right") ||
      !Number.isInteger(tag.frame_index) ||
      (tag.frame_index as number) < 0 ||
      !Array.isArray(box) ||
      box.length !== 4 ||
      !box.every(isNumber) ||
      box[2] <= box[0] ||
      box[3] <= box[1] ||
      (tag.t !== undefined && !isNumber(tag.t)) ||
      (tag.moment !== undefined && !(typeof tag.moment === "string" && MOMENT_ID.test(tag.moment)))
    ) {
      return { ok: false, reason: "a tag needs camera left|right, a frame index and a box" };
    }
    tags.push({
      camera: tag.camera,
      frame_index: tag.frame_index as number,
      bbox_xyxy: box as [number, number, number, number],
      ...(tag.t !== undefined ? { t: tag.t as number } : {}),
      ...(tag.moment !== undefined ? { moment: tag.moment as string } : {}),
    });
  }
  return { ok: true, tags, notHere: rawNotHere as string[] };
}

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json", "Cache-Control": "no-store" } });

/** GET: your own tags for a match. PUT: replace them. Only for signed-in players, only their own file. */
export function tagsHandler(keys: TeamKeys = remoteTeamKeys(), now: () => Date = () => new Date()) {
  return async (request: Request, env: TagsEnv, matchId: string): Promise<Response> => {
    const verdict = await verifyAccess(request, env, keys);
    if (!verdict.ok) return json({ error: "sign in first" }, 403);
    if (!env.TAGS || !env.TAGS_SALT) return json({ error: "the tag store isn't set up yet" }, 503);
    if (!MATCH_ID.test(matchId)) return json({ error: "unknown match" }, 404);
    const player = await playerIdFor(verdict.email, env.TAGS_SALT);
    const key = `tags/${matchId}/${player}.json`;

    if (request.method === "GET") {
      const stored = await env.TAGS.get(key);
      return json({ player, doc: stored ? (JSON.parse(await stored.text()) as PlayerTagsDoc) : null });
    }
    if (request.method !== "PUT") return new Response(null, { status: 405, headers: { Allow: "GET, PUT" } });

    if (Number(request.headers.get("Content-Length") ?? 0) > MAX_BODY_BYTES) return json({ error: "too big" }, 413);
    const text = await request.text();
    if (new TextEncoder().encode(text).length > MAX_BODY_BYTES) return json({ error: "too big" }, 413);
    let body: unknown;
    try {
      body = JSON.parse(text);
    } catch {
      return json({ error: "not JSON" }, 400);
    }
    const checked = checkTags(body, matchId);
    if (!checked.ok) return json({ error: checked.reason }, 400);
    const doc: PlayerTagsDoc = {
      schema: PLAYER_TAGS_SCHEMA,
      match_id: matchId,
      player,
      tags: checked.tags,
      not_here: checked.notHere,
      updated_at_utc: now().toISOString(),
    };
    await env.TAGS.put(key, JSON.stringify(doc), { httpMetadata: { contentType: "application/json" } });
    return json({ player, tags: doc.tags.length, updated_at_utc: doc.updated_at_utc });
  };
}
