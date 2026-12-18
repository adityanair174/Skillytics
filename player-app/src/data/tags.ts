import { apiFetch } from "./session";
import { noteWrite } from "./sync";
import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from "react";
import { type Claim, useIdentity } from "./identity";
import type { MatchData, MatchIdentity } from "./types";

// Tags: after "Yes, that's me" you tap yourself in a few moments of the match, one per stretch
// of it (components/TagMoments.tsx). Each tap is the camera, the frame and the box you tapped,
// all of them the pipeline's own, so the next run of this match can follow you all match: the
// pipeline names an identity after the boxes you tapped (identity seeds). The moments come with
// the match (tag_moments.json, from player_tags.select_tag_moments); your answers stay on this
// device and go to the app's tag store (edge/tags.ts), never a photo, a name or an email.

export type Box = [number, number, number, number];

export interface TagMoment {
  id: string;
  slot: number;
  camera: "left" | "right";
  frame_index: number;
  /** seconds into the match */
  t: number;
  /** the part of the camera frame the image shows, in the camera's pixels */
  crop_xyxy: Box;
  /** everyone in the image, in the camera's pixels */
  people: Box[];
  /** which of them we think is you */
  guess: number;
  image: string;
}

export interface TagSlot {
  slot: number;
  start_s: number;
  end_s: number;
  /** the clearest moment first, then back-ups for when you're not the one we guessed */
  moments: TagMoment[];
}

export interface TagMomentsDoc {
  schema: string;
  match_id: string;
  run: string;
  duration_s: number;
  frame: [number, number];
  players: Record<string, TagSlot[]>;
}

/** Your answer at a moment: the person you tapped, or that you weren't there. */
export type Answer = number | "not_here";

export interface MatchTags {
  matchId: string;
  /** who you said you were, and in which run of the match */
  playerKey: string;
  run: string | null;
  answers: Record<string, Answer>;
  updatedAt: string;
  /** when the tag store last took these answers; null until it has */
  sentAt: string | null;
  /** your id in the tag store, from its answer */
  player: string | null;
}

export async function loadTagMoments(base: string, file: string | null | undefined): Promise<TagMomentsDoc | null> {
  if (!file) return null;
  try {
    const res = await fetch(`${base}${file}`);
    return res.ok ? ((await res.json()) as TagMomentsDoc) : null;
  } catch {
    return null;
  }
}

export interface Progress {
  /** the moment to answer next; null when every stretch is answered */
  current: TagMoment | null;
  /** stretches with a tap, and how many stretches there are */
  tagged: number;
  answered: number;
  total: number;
}

/**
 * Where you are in the moments: each stretch is done once you've tapped yourself in one of its
 * moments, or said you weren't in any of them. The next moment is the first one of the first
 * stretch not done that you haven't answered.
 */
export function tagProgress(slots: TagSlot[], answers: Record<string, Answer>): Progress {
  let current: TagMoment | null = null;
  let tagged = 0;
  let answered = 0;
  for (const slot of slots) {
    if (slot.moments.some((m) => typeof answers[m.id] === "number")) {
      tagged += 1;
      answered += 1;
      continue;
    }
    const next = slot.moments.find((m) => answers[m.id] === undefined);
    if (!next) {
      answered += 1;
      continue;
    }
    current ??= next;
  }
  return { current, tagged, answered, total: slots.length };
}

/** The tag file the app sends (schema player_tags/1); the tag store adds who you are. */
export function tagDocument(entry: MatchTags, slots: TagSlot[]) {
  const moments = new Map(slots.flatMap((s) => s.moments).map((m) => [m.id, m]));
  const tags = [];
  const notHere = [];
  for (const [id, answer] of Object.entries(entry.answers)) {
    const moment = moments.get(id);
    if (!moment) continue;
    if (answer === "not_here") notHere.push(id);
    else if (moment.people[answer]) {
      tags.push({ camera: moment.camera, frame_index: moment.frame_index, bbox_xyxy: moment.people[answer], t: moment.t, moment: id });
    }
  }
  return { schema: "player_tags/1", match_id: entry.matchId, tags, not_here: notHere };
}

/** Sends your answers to the tag store; resolves to the entry as it now stands. Fails quietly. */
export async function sendTags(entry: MatchTags, slots: TagSlot[], fetcher: typeof fetch = apiFetch): Promise<MatchTags> {
  try {
    const res = await fetcher(`/api/tags/${encodeURIComponent(entry.matchId)}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(tagDocument(entry, slots)),
    });
    if (!res.ok) return entry;
    const body = (await res.json()) as { player?: string };
    return { ...entry, sentAt: new Date().toISOString(), player: body.player ?? entry.player };
  } catch {
    return entry; // offline, or the tag store isn't set up yet: they stay here and go next time
  }
}

/**
 * Your claim against this version of the match. A run with tags renumbers everyone, so a key
 * only means you within the run you claimed it in: if the run named you after your own tags,
 * you follow that name; a claim from another run, untagged, has to be made again (null). A
 * claim older than runs adopts this one.
 */
export function resolveClaim(claim: Claim, identity: MatchIdentity | undefined): Claim | null {
  if (!identity) return claim;
  const named = claim.player ? identity.tagged[claim.player] : undefined;
  if (named) return named === claim.playerKey && claim.run === identity.run ? claim : { ...claim, playerKey: named, run: identity.run };
  if (claim.run === undefined) return { ...claim, run: identity.run };
  return claim.run === identity.run ? claim : null;
}

// ---- the store on this device --------------------------------------------------------------------
const KEY = "skillytics.tags.v1";
const listeners = new Set<() => void>();
let cache: Record<string, MatchTags> | null = null;

function read(): Record<string, MatchTags> {
  if (cache) return cache;
  try {
    cache = JSON.parse(window.localStorage.getItem(KEY) ?? "{}") as Record<string, MatchTags>;
  } catch {
    cache = {};
  }
  return cache;
}

export function writeTags(entry: MatchTags): void {
  cache = { ...read(), [entry.matchId]: entry };
  try {
    window.localStorage.setItem(KEY, JSON.stringify(cache));
    noteWrite(KEY);
  } catch {
    // storage unavailable: kept for this visit
  }
  listeners.forEach((listener) => listener());
}

export function readTags(matchId: string): MatchTags | null {
  return read()[matchId] ?? null;
}

function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

/** Your answers in one match, and a setter that keeps them on this device. */
export function useTags(matchId: string): [MatchTags | null, (entry: MatchTags) => void] {
  const entry = useSyncExternalStore(subscribe, () => read()[matchId] ?? null, () => null);
  return [entry, useCallback((next: MatchTags) => writeTags(next), [])];
}

/**
 * Where you are in tapping yourself in this match (tagProgress): null while the moments load, and
 * when the match has none for you (then there is nothing to offer).
 */
export function useTapProgress(data: MatchData, playerKey: string): Progress | null {
  const file = data.bundle.identity?.tag_moments;
  const run = data.bundle.identity?.run ?? null;
  const [doc, setDoc] = useState<TagMomentsDoc | null>(null);
  const [stored] = useTags(data.bundle.match.id);
  useEffect(() => {
    let alive = true;
    if (file) loadTagMoments(data.base, file).then((d) => alive && setDoc(d));
    return () => {
      alive = false;
    };
  }, [data.base, file]);
  const slots = doc?.players[playerKey] ?? [];
  if (!slots.length) return null;
  const answers = stored && stored.playerKey === playerKey && stored.run === run ? stored.answers : {};
  return tagProgress(slots, answers);
}

/**
 * Keeps your claim and your tags in step with the match on this device: a new run of the match
 * names you after your tags or asks you to find yourself again (resolveClaim), your tag store id
 * joins your claim once the store has answered, and answers the store hasn't taken yet are sent
 * again (once per visit).
 */
export function useTagSync(data: MatchData | null): void {
  const { claim, setClaim, clearClaim } = useIdentity();
  const matchId = data?.bundle.match.id ?? "";
  const [entry, store] = useTags(matchId);
  const retried = useRef(false);

  useEffect(() => {
    if (!data || !claim || claim.matchId !== matchId) return;
    const next = resolveClaim(claim, data.bundle.identity);
    if (next === null) clearClaim();
    else if (next !== claim) setClaim(next);
    else if (entry?.player && !claim.player && entry.playerKey === claim.playerKey) setClaim({ ...claim, player: entry.player });
  }, [data, claim, entry, matchId, setClaim, clearClaim]);

  // Only answers an earlier visit left unsent: while you're tapping, TagMoments sends them itself.
  useEffect(() => {
    if (!data || retried.current) return;
    retried.current = true;
    const left = readTags(data.bundle.match.id);
    if (!left || !Object.keys(left.answers).length || (left.sentAt && left.sentAt >= left.updatedAt)) return;
    loadTagMoments(data.base, data.bundle.identity?.tag_moments).then((doc) => {
      const slots = doc?.players[left.playerKey];
      if (slots) sendTags(left, slots).then((after) => after.sentAt && store(after));
    });
  }, [data, store]);
}
