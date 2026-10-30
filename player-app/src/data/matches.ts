import catalog from "./matches.json";

// The matches this app can show, in the order they were played: one data file
// (matches.json), so adding a match is an entry there plus its exported bundle, never a code
// change, and nothing else hard-codes a match or a count. Each match's data lives in
// public/data/<id>/.

export interface MatchMeta {
  id: string;
  title: string;
  /** the order they were played. The filenames' clock is wrong about the hour, but its order holds. */
  order: number;
  /** how it relates to the match you first found yourself in, in words; never a time of day */
  when: string;
}

export interface Catalog {
  /** the match a new player first finds themselves in */
  main: string;
  matches: MatchMeta[];
}

/** Problems with a catalog, in words; empty when it's sound. */
export function catalogProblems(c: Catalog): string[] {
  const problems: string[] = [];
  const ids = c.matches.map((m) => m.id);
  const orders = c.matches.map((m) => m.order);
  if (new Set(ids).size !== ids.length) problems.push("two matches share an id");
  if (new Set(orders).size !== orders.length) problems.push("two matches share an order");
  if (!ids.includes(c.main)) problems.push(`the main match "${c.main}" isn't in the list`);
  for (const m of c.matches) {
    if (!/^[a-z0-9-]+$/.test(m.id)) problems.push(`"${m.id}" isn't a usable id (lowercase letters, digits, dashes)`);
    if (!m.title.trim()) problems.push(`"${m.id}" has no title`);
  }
  return problems;
}

const CATALOG = catalog as Catalog;
const problems = catalogProblems(CATALOG);
if (problems.length) throw new Error(`src/data/matches.json: ${problems.join("; ")}`);

/** Every match the app can show, oldest first. */
export const MATCHES: MatchMeta[] = [...CATALOG.matches].sort((a, b) => a.order - b.order);

/** The match you first find yourself in. */
export const MAIN_MATCH = CATALOG.main;

export const matchMeta = (id: string): MatchMeta | undefined => MATCHES.find((m) => m.id === id);
