// The card's levels, the same four as on skillytics.pro, earned only by real matches on
// camera. The colours are the website card's, so a player who joined because of that card
// finds it here.

export interface Tier {
  id: "beginner" | "amateur" | "rising" | "advanced";
  label: string;
  /** the first match count of this level */
  from: number;
  /** said when there is no signature line to show */
  title: string;
}

export const TIERS: Tier[] = [
  { id: "beginner", label: "Beginner", from: 1, title: "Still finding out." },
  { id: "amateur", label: "Amateur", from: 10, title: "A pattern is taking shape." },
  { id: "rising", label: "Rising", from: 50, title: "Your game has an identity." },
  { id: "advanced", label: "Advanced", from: 100, title: "A record built over time." },
];

/** Which level a player is at after `matches` matches on camera (at least Beginner). */
export function tierIndex(matches: number): number {
  let index = 0;
  TIERS.forEach((tier, i) => {
    if (matches >= tier.from) index = i;
  });
  return index;
}

/** The small line under the title: where you are, and when the next level comes. */
export function tierLine(matches: number): string {
  const count = Math.max(1, Math.floor(matches));
  const next = TIERS[tierIndex(count) + 1];
  const done = count === 1 ? "One match in." : `${count} matches in.`;
  if (count === 1) return `${done} Your card starts here.`;
  return next ? `${done} ${next.label} at ${next.from}.` : `${done} Still becoming.`;
}

/** How many of the model's plates are up: one per level and a little more within it, so
 *  every match adds something, from one plate at a first match to all seven at 100. */
export function platesFor(matches: number, plates = 7): number {
  const count = Math.max(1, matches);
  const index = tierIndex(count);
  const tier = TIERS[index];
  const next = TIERS[index + 1];
  const within = next ? Math.min(1, (count - tier.from) / (next.from - tier.from)) : 1;
  const start = [1, 3, 5, plates][index];
  const end = [2.6, 4.6, 6.6, plates][index];
  return Math.min(plates, start + (end - start) * within);
}

export interface TierColours {
  a: string;
  b: string;
  accent: string;
  glow: string;
  frame: [string, string, string];
}

export const TIER_COLOURS: Record<Tier["id"], TierColours> = {
  beginner: { a: "#303537", b: "#0d1011", accent: "#c9d0d1", glow: "#aab4b6", frame: ["#d4d9da", "#596063", "#222628"] },
  amateur: { a: "#38522d", b: "#101b0d", accent: "#b6dc72", glow: "#9ac361", frame: ["#cbe98b", "#728d45", "#293a20"] },
  rising: { a: "#174a56", b: "#07171c", accent: "#86e9f3", glow: "#4cb7c6", frame: ["#b3f5fb", "#4cb7c6", "#315075"] },
  advanced: { a: "#544719", b: "#171204", accent: "#f5d976", glow: "#e4bd49", frame: ["#fff4b3", "#e4bd49", "#79611e"] },
};
