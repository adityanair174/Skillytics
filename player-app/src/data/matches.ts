// The matches this app can show, in the order they were played. One list, so nothing else
// hard-codes a match or a count.

export interface MatchMeta {
  id: string;
  title: string;
  /** the order they were played. The filenames' clock is wrong about the hour, but its order holds. */
  order: number;
  /** how it relates to the match you first found yourself in, in words; never a time of day */
  when: string;
}

/** Every match the app can show. */
export const MATCHES: MatchMeta[] = [
  { id: "game2", title: "Game 2", order: 2, when: "Earlier the same day" },
  { id: "game4", title: "Game 4", order: 4, when: "Your first match here" },
];

/** The match you first find yourself in. */
export const MAIN_MATCH = "game4";

export const matchMeta = (id: string): MatchMeta | undefined => MATCHES.find((m) => m.id === id);
