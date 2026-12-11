import catalog from "./matches.json";
import { apiFetch } from "./session";

// The matches this app can show, in the order they were played. Two kinds:
// - shipped with the app: one data file (matches.json) plus each match's exported bundle under
//   public/data/<id>/, deployed with the app;
// - published by the cloud: once a match's finish succeeds, its bundle goes to the app's store and
//   its entry into the list /api/matches serves (edge/store.ts), with no deploy.
// The list is read once at start (loadCatalog); without /api/matches (`npm run dev` with no local
// store, say) the shipped matches are the list. Nothing else hard-codes a match or a count.

export interface MatchMeta {
  id: string;
  title: string;
  /** the order they were played. The filenames' clock is wrong about the hour, but its order holds. */
  order: number;
  /** how it relates to the match you first found yourself in, in words; never a time of day */
  when: string;
  /** where a published match's files are, relative to the app's root (store/matches/<id>/runs/<run>/) */
  base?: string;
}

export interface Catalog {
  /** the match a new player first finds themselves in */
  main: string;
  matches: MatchMeta[];
}

/** Problems with a catalog, in words; empty when it's sound. */
export function catalogProblems(c: Catalog): string[] {
  const problems: string[] = [];
  if (!c || !Array.isArray(c.matches)) return ["not a list of matches"];
  const ids = c.matches.map((m) => m.id);
  const orders = c.matches.map((m) => m.order);
  if (new Set(ids).size !== ids.length) problems.push("two matches share an id");
  if (new Set(orders).size !== orders.length) problems.push("two matches share an order");
  if (!ids.includes(c.main)) problems.push(`the main match "${c.main}" isn't in the list`);
  for (const m of c.matches) {
    if (!/^[a-z0-9-]+$/.test(m.id)) problems.push(`"${m.id}" isn't a usable id (lowercase letters, digits, dashes)`);
    if (typeof m.title !== "string" || !m.title.trim()) problems.push(`"${m.id}" has no title`);
    if (typeof m.order !== "number" || !Number.isSafeInteger(m.order)) problems.push(`"${m.id}" has no order`);
    if (m.base !== undefined && !(typeof m.base === "string" && m.base.startsWith(`store/matches/${m.id}/`) && m.base.endsWith("/"))) {
      problems.push(`"${m.id}" has an odd folder`);
    }
  }
  return problems;
}

const SHIPPED = catalog as Catalog;
const shippedProblems = catalogProblems(SHIPPED);
if (shippedProblems.length) throw new Error(`src/data/matches.json: ${shippedProblems.join("; ")}`);

const oldestFirst = (c: Catalog) => [...c.matches].sort((a, b) => a.order - b.order);

/** Every match the app can show, oldest first. */
export let MATCHES: MatchMeta[] = oldestFirst(SHIPPED);

/** The match a new player finds themselves in: the newest published one, else the shipped main one. */
export let MAIN_MATCH = SHIPPED.main;

export const matchMeta = (id: string): MatchMeta | undefined => MATCHES.find((m) => m.id === id);

/** Use this list from now on; a list with problems is refused (the current one stays) and they're returned. */
export function setCatalog(next: Catalog): string[] {
  const problems = catalogProblems(next);
  if (problems.length) return problems;
  MATCHES = oldestFirst(next);
  MAIN_MATCH = next.main;
  return [];
}

/** Reads the app's list from /api/matches, once, before the app first draws. */
export async function loadCatalog(fetcher: typeof fetch = apiFetch): Promise<void> {
  try {
    const res = await fetcher(`${import.meta.env.BASE_URL}api/matches`, { headers: { Accept: "application/json" } });
    if (!res.ok || !(res.headers.get("Content-Type") ?? "").includes("application/json")) return;
    const problems = setCatalog((await res.json()) as Catalog);
    if (problems.length) console.warn(`/api/matches: ${problems.join("; ")}; showing the shipped matches`);
  } catch {
    // offline or no API: the shipped matches
  }
}

/** Where a match's files are: a published match's folder in the store, else data/<id>/. */
export const matchBase = (id: string): string => `${import.meta.env.BASE_URL}${matchMeta(id)?.base ?? `data/${id}/`}`;

const ENTRY_KEY = "skillytics.entry.v1";

/** A link to the app can name a match (`?match=<id>`): kept on this device until you've found yourself. */
export function rememberEntry(search: string): void {
  const id = new URLSearchParams(search).get("match");
  if (!id || !/^[a-z0-9-]{1,64}$/.test(id)) return;
  try {
    window.localStorage.setItem(ENTRY_KEY, id);
  } catch {
    // blocked storage: the link only counts for this page load
  }
}

function entryMatch(): string | null {
  try {
    return window.localStorage.getItem(ENTRY_KEY);
  } catch {
    return null;
  }
}

/**
 * The match the app opens on: the one you found yourself in. Until then, the one your link named,
 * else the newest. A claim whose match has left the list (taken out of the app) counts as no claim.
 */
export function yourMatchId(claim: { matchId: string } | null, entry: string | null = entryMatch()): string {
  if (claim && matchMeta(claim.matchId)) return claim.matchId;
  if (entry && matchMeta(entry)) return entry;
  return MAIN_MATCH;
}
