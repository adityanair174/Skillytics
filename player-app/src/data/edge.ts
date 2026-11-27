// From one finding to one week of work: Next Edge -> Development Block -> Match Mission
// -> what Proof of Transfer will look for. (Vision doc §5, §8, §10, §11.)
// Drills are short, solo and football-specific. They are not medical or fitness advice.

import { type PlayerAnalysis, bandSpan } from "./analysis";
import type { BallPattern, Side } from "./game";
import type { Evidence, Finding, Overlay } from "./insights";
import type { Field } from "./types";
import { type Light, roundTo, timesWord } from "./trust";

export type EdgeId =
  | "show-for-ball"
  | "hold-the-outlet"
  | "through-middle"
  | "wide-angle"
  | "other-end"
  | "busy-fifteen"
  /** whole matches: you started quicker than you finished */
  | "finish-strong"
  /** we couldn't follow you well enough to read your game: tap yourself in */
  | "help-cameras"
  /** you play in goal: nothing here reads a keeper's game yet */
  | "keeper"
  | "baseline";

/** What a drill looks like, for the animated demo (src/components/DrillDemo.tsx). */
export type Demo =
  | { kind: "wall-pass"; to: "side" | "inside" | "wide" | "stay"; every?: 1 | 3 }
  | { kind: "shoulder-check" }
  | { kind: "scan" }
  | { kind: "diagonal"; to: "side" | "inside"; dribble?: boolean; long?: boolean }
  | { kind: "react-side" }
  | { kind: "rehearse" }
  | { kind: "burst"; variant: "dribble" | "double" | "clap" }
  | { kind: "mastery" }
  | { kind: "half-turn"; drive?: boolean }
  | { kind: "chase" }
  | { kind: "shuttle" };

export interface Drill {
  name: string;
  minutes: number;
  how: string;
  why: string;
  /** what to bring, at a glance */
  needs: string[];
  demo: Demo;
}

export interface Session {
  id: string;
  when: string;
  title: string;
  drills: Drill[];
}

export interface ProofSpec {
  label: string;
  /** Rounded, directional baseline from this match, or null when there is nothing to compare yet. */
  baseline: string | null;
  look: string;
  /** the next-match target in a word or two, for the glance ("once", "more") */
  next: string;
}

export interface NextEdge {
  id: EdgeId;
  title: string;
  /** the edge as a headline: plain lead, then the lit half */
  headline: [string, string];
  /** five words or fewer, for tiles and rows */
  short: string;
  /** the edge as a two-beat line for the story: lead, then the lit half */
  story: [string, string];
  /** touchline the edge points at, when it is about the ball's side */
  side?: Side;
  why: string;
  /** why, in one short line */
  whyShort: string;
  light: Light;
  evidence: Evidence[];
  observation: Finding | null;
  mission: string;
  /** the mission as a two-beat cue for cards: the trigger, then the action */
  cue: [string, string];
  missionNote: string;
  proof: ProofSpec;
  sessions: Session[];
}

export const sessionMinutes = (s: Session) => s.drills.reduce((sum, d) => sum + d.minutes, 0);

const NEEDS_ORDER = ["Ball", "Wall", "2 markers", "3 markers", "Timer", "Timer or a friend", "Space to run", "Your phone"];

/** Everything a session needs, once each: the kit list for the bag. */
export function sessionNeeds(s: Session): string[] {
  const all = new Set(s.drills.flatMap((d) => d.needs));
  if (all.has("3 markers")) all.delete("2 markers");
  if (all.has("Timer or a friend")) all.delete("Timer");
  return [...all].sort((a, b) => NEEDS_ORDER.indexOf(a) - NEEDS_ORDER.indexOf(b));
}

const SHOULDER_CHECK: Drill = {
  name: "Shoulder check",
  needs: ["Ball", "2 markers"],
  demo: { kind: "shoulder-check" },
  minutes: 3,
  how: "Put two markers behind you. Before every touch, glance back and say which one is closer.",
  why: "You can't move into space you haven't seen.",
};

const REHEARSE: Drill = {
  name: "Rehearse your moments",
  needs: ["Your phone"],
  demo: { kind: "rehearse" },
  minutes: 4,
  how: "Watch your two moments from this game again. Picture the pass, then walk through the run you'd make.",
  why: "Seeing it first makes it easier to do it for real.",
};

function primer(how: string, needs: string[], demo: Demo): Session {
  return { id: "primer", when: "Match day", title: "Primer", drills: [{ name: "Wake the pattern up", minutes: 5, how, why: "Arrive with the movement already in your legs.", needs, demo }] };
}

const BLOCKS: Record<EdgeId, Session[]> = {
  "show-for-ball": [
    {
      id: "s1",
      when: "Session 1",
      title: "Show for the ball",
      drills: [
        { name: "Pass and show", minutes: 4, needs: ["Ball", "Wall"], demo: { kind: "wall-pass", to: "side" }, how: "Pass against a wall, then take three quick steps to a new angle and call for it before it comes back.", why: "Showing is a run, not a wait." },
        SHOULDER_CHECK,
        { name: "Angle runs", minutes: 5, needs: ["3 markers", "Timer"], demo: { kind: "diagonal", to: "side" }, how: "Stand on a central marker. On a timer beep, sprint five metres diagonally to a side marker, open your body, and jog back. Ten each side.", why: "The exact step towards a ball on your side." },
      ],
    },
    {
      id: "s2",
      when: "Session 2",
      title: "Show at game speed",
      drills: [
        { name: "Two-touch and show", minutes: 6, needs: ["Ball", "Wall"], demo: { kind: "wall-pass", to: "side", every: 3 }, how: "Two-touch passing against a wall. Every third pass, break three steps to the side and receive on the half-turn.", why: "Adds the movement without losing the ball." },
        { name: "Which side?", minutes: 6, needs: ["Ball", "Timer or a friend"], demo: { kind: "react-side" }, how: "Use a random timer or a friend calling left or right. Move towards that side, show, and receive an imaginary pass facing forward.", why: "Reacting to where the ball is, not where you are." },
        REHEARSE,
      ],
    },
    primer("Three easy angle runs each side, then ten wall passes with a step to the side after each.", ["Ball", "Wall", "3 markers"], { kind: "diagonal", to: "side" }),
  ],
  "hold-the-outlet": [
    {
      id: "s1",
      when: "Session 1",
      title: "Be the pass back",
      drills: [
        { name: "Hold and receive", minutes: 4, needs: ["Ball", "Wall"], demo: { kind: "wall-pass", to: "stay" }, how: "Stand still in a central spot. Pass against a wall at an angle and receive the return without moving more than one step.", why: "Being in the right place can beat getting there first." },
        SHOULDER_CHECK,
        { name: "Scan while still", minutes: 5, needs: ["Ball", "Wall"], demo: { kind: "scan" }, how: "Between passes, turn your head left and right before every touch. Count the scans out loud.", why: "Staying still only works if you see everything." },
      ],
    },
    {
      id: "s2",
      when: "Session 2",
      title: "Patience at game speed",
      drills: [
        { name: "Wait, then go", minutes: 6, needs: ["Ball", "2 markers"], demo: { kind: "diagonal", to: "inside", dribble: true }, how: "Dribble out wide, stop, and pass back to a central marker. Jog back to the centre and receive there.", why: "The outlet is a choice you make on purpose." },
        { name: "Two-touch switch", minutes: 6, needs: ["Ball", "Wall"], demo: { kind: "half-turn" }, how: "Receive on one side of your body, release to the other. Ten each way, then repeat faster.", why: "When the ball comes back to you, it should leave quickly." },
        REHEARSE,
      ],
    },
    primer("Two minutes of ball mastery, then ten wall passes receiving in the same spot each time.", ["Ball", "Wall"], { kind: "wall-pass", to: "stay" }),
  ],
  "through-middle": [
    {
      id: "s1",
      when: "Session 1",
      title: "Move after you pass",
      drills: [
        { name: "Wall pass and go", minutes: 4, needs: ["Ball", "Wall"], demo: { kind: "wall-pass", to: "inside" }, how: "Pass firmly against a wall, then take two quick steps inside before the ball comes back. Receive it on the move.", why: "Makes the second movement automatic." },
        SHOULDER_CHECK,
        { name: "Side-to-middle diagonals", minutes: 5, needs: ["Ball", "3 markers"], demo: { kind: "diagonal", to: "inside", dribble: true }, how: "Dribble ten metres along a line, then cut inside on a diagonal for five. Six each side, walk back between.", why: "Rehearses the exact run from the side into the middle." },
      ],
    },
    {
      id: "s2",
      when: "Session 2",
      title: "Make it game speed",
      drills: [
        { name: "Two-touch and go", minutes: 6, needs: ["Ball", "Wall"], demo: { kind: "wall-pass", to: "inside", every: 3 }, how: "Two-touch passing against a wall. Every third pass, burst five metres inside and come back.", why: "Adds the run without losing the ball." },
        { name: "Wide-to-inside sprints", minutes: 6, needs: ["2 markers", "Space to run"], demo: { kind: "diagonal", to: "inside", long: true }, how: "Six fifteen-metre diagonals from a wide marker to a central gate. Walk back slowly each time.", why: "The run you'll make on Saturday, at the speed you'll make it." },
        REHEARSE,
      ],
    },
    primer("Three easy diagonal runs, then ten wall passes with a move inside after each.", ["Ball", "Wall", "2 markers"], { kind: "wall-pass", to: "inside" }),
  ],
  "wide-angle": [
    {
      id: "s1",
      when: "Session 1",
      title: "Find the wide angle",
      drills: [
        { name: "Pass and drift", minutes: 4, needs: ["Ball", "Wall"], demo: { kind: "wall-pass", to: "wide" }, how: "Wall pass, then take three steps wide before the ball returns. Receive it facing forward.", why: "Gives your teammate a new line to find you." },
        SHOULDER_CHECK,
        { name: "Half-turn receive", minutes: 5, needs: ["Ball", "Wall"], demo: { kind: "half-turn" }, how: "Receive side-on with your back foot open to the wing. Ten each side.", why: "Lets you see the whole pitch the moment the ball arrives." },
      ],
    },
    {
      id: "s2",
      when: "Session 2",
      title: "Show wide at game speed",
      drills: [
        { name: "Check in, show wide", minutes: 6, needs: ["Ball", "Wall"], demo: { kind: "wall-pass", to: "wide", every: 3 }, how: "Take two steps toward the middle, then spin out wide and call for it. Repeat with a wall pass.", why: "Creates the space before you need it." },
        { name: "Wide receive and go", minutes: 6, needs: ["Ball", "Wall"], demo: { kind: "half-turn", drive: true }, how: "Receive on the half-turn and drive forward for five metres. Eight each side.", why: "A wide angle only matters if you can use it." },
        REHEARSE,
      ],
    },
    primer("Three easy runs toward the wing, then ten half-turn receives off a wall.", ["Ball", "Wall"], { kind: "half-turn" }),
  ],
  "other-end": [
    {
      id: "s1",
      when: "Session 1",
      title: "Join the move",
      drills: [
        { name: "Transition starts", minutes: 4, needs: ["Timer or a friend", "Space to run"], demo: { kind: "burst", variant: "clap" }, how: "Walk, and on a clap (or a timer beep) burst ten metres. Eight reps, walk back.", why: "Trains the first step when your team wins the ball." },
        SHOULDER_CHECK,
        { name: "Follow the ball", minutes: 5, needs: ["Ball", "Space to run"], demo: { kind: "chase" }, how: "Kick the ball ahead into space, chase it and control it in one touch. Ten reps.", why: "Gets you arriving where the play is going." },
      ],
    },
    {
      id: "s2",
      when: "Session 2",
      title: "End to end",
      drills: [
        { name: "Recover and join", minutes: 6, needs: ["Space to run"], demo: { kind: "shuttle" }, how: "Jog back ten metres, then sprint forward fifteen. Six reps with a full walk between.", why: "The shape of a move that starts behind you." },
        { name: "Box-to-box shuttles", minutes: 6, needs: ["Space to run"], demo: { kind: "shuttle" }, how: "Easy twenty-metre jog, sharp ten-metre burst at the end. Eight reps.", why: "Lets you reach the other end with something left." },
        REHEARSE,
      ],
    },
    primer("Three short bursts from a walk, then ten touches chasing your own pass.", ["Ball", "Space to run"], { kind: "chase" }),
  ],
  "busy-fifteen": [
    {
      id: "s1",
      when: "Session 1",
      title: "Repeat your busy spell",
      drills: [
        { name: "Fifteen-second efforts", minutes: 6, needs: ["Ball", "Timer"], demo: { kind: "burst", variant: "dribble" }, how: "Dribble with sharp turns for fifteen seconds at match pace, then walk for forty-five. Six rounds.", why: "Teaches you to find that pace on purpose." },
        SHOULDER_CHECK,
        { name: "Two in a row", minutes: 3, needs: ["Space to run"], demo: { kind: "burst", variant: "double" }, how: "Two five-metre bursts back to back, then a slow walk. Five sets.", why: "Busy spells are rarely one action." },
      ],
    },
    {
      id: "s2",
      when: "Session 2",
      title: "Busy, twice",
      drills: [
        { name: "Fifteen-second efforts", minutes: 8, needs: ["Ball", "Timer"], demo: { kind: "burst", variant: "dribble" }, how: "Same as Session 1, eight rounds. Keep the touches tidy.", why: "More rounds, same quality." },
        { name: "Turn and go", minutes: 4, needs: ["Ball", "Wall"], demo: { kind: "half-turn", drive: true }, how: "Receive off a wall, turn, and drive five metres. Ten reps.", why: "Busy spells start with a good first touch." },
        REHEARSE,
      ],
    },
    primer("Two fifteen-second efforts with long walks between, then ten easy wall passes.", ["Ball", "Wall"], { kind: "burst", variant: "dribble" }),
  ],
  "finish-strong": [
    {
      id: "s1",
      when: "Session 1",
      title: "Recover between efforts",
      drills: [
        { name: "Shuttle repeats", minutes: 6, needs: ["Space to run"], demo: { kind: "shuttle" }, how: "Easy twenty-metre jog, sharp ten-metre burst at the end, walk back. Eight reps.", why: "Recovering between efforts is the skill that lasts a match." },
        { name: "Two in a row", minutes: 3, needs: ["Space to run"], demo: { kind: "burst", variant: "double" }, how: "Two five-metre bursts back to back, then a slow walk. Five sets.", why: "Late in a game, the second effort is the one that counts." },
        { name: "Ball mastery, breathing hard", minutes: 3, needs: ["Ball"], demo: { kind: "mastery" }, how: "Straight after the bursts: toe taps and sole rolls for thirty seconds, both feet.", why: "Tidy feet when you're tired is what the last ten minutes need." },
      ],
    },
    {
      id: "s2",
      when: "Session 2",
      title: "Strong at the end",
      drills: [
        { name: "Fifteen-second efforts, best last", minutes: 8, needs: ["Ball", "Timer"], demo: { kind: "burst", variant: "dribble" }, how: "Six fifteen-second dribbles at match pace with forty-five seconds' walk between. Make the last two your sharpest.", why: "Practises finding pace when you're already tired." },
        { name: "Chase your own pass", minutes: 4, needs: ["Ball", "Space to run"], demo: { kind: "chase" }, how: "Kick the ball ahead into space, chase it and control it in one touch. Ten reps, straight after the efforts.", why: "Arriving first when the game is tired is a habit." },
        REHEARSE,
      ],
    },
    primer("Three short bursts with long walks between, then ten easy wall passes.", ["Ball", "Wall", "Space to run"], { kind: "burst", variant: "double" }),
  ],
  "help-cameras": [
    {
      id: "s1",
      when: "Session 1",
      title: "Get game-ready",
      drills: [
        { name: "Ball mastery", minutes: 5, needs: ["Ball"], demo: { kind: "mastery" }, how: "Toe taps, sole rolls and inside-outside touches. Thirty seconds each, both feet.", why: "Sharp feet make everything else easier." },
        { name: "Wall passing, both feet", minutes: 4, needs: ["Ball", "Wall"], demo: { kind: "wall-pass", to: "stay" }, how: "One-touch against a wall, switching feet every ten passes.", why: "Your weaker foot is where the next level hides." },
        SHOULDER_CHECK,
      ],
    },
    primer("Two minutes of ball mastery, then ten wall passes with each foot.", ["Ball", "Wall"], { kind: "mastery" }),
  ],
  keeper: [
    {
      id: "s1",
      when: "Session 1",
      title: "Hands and feet",
      drills: [
        { name: "Ball mastery", minutes: 5, needs: ["Ball"], demo: { kind: "mastery" }, how: "Toe taps, sole rolls and inside-outside touches. Thirty seconds each, both feet.", why: "Keepers play with their feet more than ever." },
        { name: "Wall passing, both feet", minutes: 4, needs: ["Ball", "Wall"], demo: { kind: "wall-pass", to: "stay" }, how: "One-touch against a wall, switching feet every ten passes.", why: "A keeper who passes well starts every move." },
        SHOULDER_CHECK,
      ],
    },
    primer("Two minutes of ball mastery, then ten wall passes with each foot.", ["Ball", "Wall"], { kind: "mastery" }),
  ],
  baseline: [
    {
      id: "s1",
      when: "Session 1",
      title: "Get game-ready",
      drills: [
        { name: "Ball mastery", minutes: 5, needs: ["Ball"], demo: { kind: "mastery" }, how: "Toe taps, sole rolls and inside-outside touches. Thirty seconds each, both feet.", why: "Sharp feet make everything else easier." },
        { name: "Wall passing, both feet", minutes: 4, needs: ["Ball", "Wall"], demo: { kind: "wall-pass", to: "stay" }, how: "One-touch against a wall, switching feet every ten passes.", why: "Your weaker foot is where the next level hides." },
        SHOULDER_CHECK,
      ],
    },
    primer("Two minutes of ball mastery, then ten wall passes with each foot.", ["Ball", "Wall"], { kind: "mastery" }),
  ],
};

/** Every drill in every block, for the dev drill gallery. */
export function allDrills(): { block: EdgeId; session: string; drill: Drill }[] {
  return (Object.entries(BLOCKS) as [EdgeId, Session[]][]).flatMap(([block, sessions]) =>
    sessions.flatMap((session) => session.drills.map((drill) => ({ block, session: session.title, drill }))),
  );
}

function pctText(share: number): string {
  return `about ${roundTo(share * 100, 5)}%`;
}

export interface EdgeInput {
  findings: Finding[];
  analysis: PlayerAnalysis;
  pattern: BallPattern | null;
  /** first vs last part of a whole match, when it differs enough (insights.tempoFinding) */
  tempo?: Finding | null;
  /** share of the match the cameras saw you, 0-100 */
  seenPct?: number | null;
}

/** The order a focus is picked in when nothing else decides: what the ball shows, then where you played, then your pace. */
export const DEFAULT_ORDER: EdgeId[] = ["show-for-ball", "hold-the-outlet", "through-middle", "wide-angle", "other-end", "busy-fifteen"];

/** One focus by name, from what this match shows; null when the match doesn't show it. */
export function edgeFor(id: EdgeId, input: EdgeInput): NextEdge | null {
  const { findings, analysis, pattern } = input;
  const ball = findings.find((f) => f.family === "ball");
  const space = findings.find((f) => f.family === "space");
  const intensity = findings.find((f) => f.family === "intensity");

  switch (id) {
    case "show-for-ball": {
      if (!(ball && pattern && pattern.kind !== "followed-both")) return null;
      const side = pattern.side;
      const count = pattern.spells.length;
      return {
        id: "show-for-ball",
        title: `Show for the ball on the ${side} side.`,
        headline: ["Show for the ball", `on the ${side} side.`],
        short: `Show on the ${side} side`,
        story: [`When the ball comes to the ${side} touchline,`, "go and show for it. Once."],
        side,
        why: `${timesWord(count).replace(/^./, (c) => c.toUpperCase())} the ball went to the ${side} touchline and you stayed in the middle. One run towards it gives the player on the ball another option.`,
        whyShort: "One run towards it gives the passer another option.",
        light: ball.light,
        evidence: ball.evidence,
        observation: ball,
        mission: `When the ball goes to the ${side} touchline, move towards it once and show for a pass.`,
        cue: [`Ball on the ${side} side?`, "Go and show for it. Once."],
        missionNote: "Just once a half. We'll look for it in your next game.",
        proof: { label: `Runs towards the ball on the ${side} side`, baseline: `0 of ${count}`, look: "At least one run towards it next match.", next: "once" },
        sessions: BLOCKS["show-for-ball"],
      };
    }
    case "hold-the-outlet": {
      if (!(ball && pattern && pattern.kind === "followed-both")) return null;
      return {
        id: "hold-the-outlet",
        title: "Once a half, hold the middle.",
        headline: ["Once a half,", "hold the middle."],
        short: "Hold the middle once",
        story: ["Wherever the ball went, you chased it.", "Once a half, stay and be the pass back."],
        why: "You went with the ball every time it went wide. Sometimes the best option for your team is the player who stays.",
        whyShort: "Sometimes the best option is the player who stays.",
        light: ball.light,
        evidence: ball.evidence,
        observation: ball,
        mission: "When the ball goes wide, stay central once and be the pass back.",
        cue: ["Ball gone wide?", "Stay central once. Be the pass back."],
        missionNote: "Once in each half. We'll look for it in your next game.",
        proof: { label: "Times you held the middle while the ball was wide", baseline: `0 of ${pattern.spells.length}`, look: "At least one held position next match.", next: "once" },
        sessions: BLOCKS["hold-the-outlet"],
      };
    }
    case "through-middle": {
      if (!(space && (space.id === "space-far" || space.id === "space-near"))) return null;
      const side = space.id === "space-far" ? "far" : "near";
      return {
        id: "through-middle",
        title: "Make one run through the middle.",
        headline: ["Make one run", "through the middle."],
        short: "One run through the middle",
        story: [`From the ${side} side,`, "make one run through the middle."],
        why: `Most of your game stayed on the ${side} side. One run inside gives your team a different way to find you.`,
        whyShort: "One run inside gives your team a new way to find you.",
        light: space.light,
        evidence: space.evidence,
        observation: space,
        mission: `After you pass from the ${side} side, make one run into the middle.`,
        cue: [`Passed from the ${side} side?`, "Make one run inside."],
        missionNote: "Just one is enough. We'll look for it in your next game.",
        proof: { label: "Time in the middle of the pitch", baseline: pctText(analysis.bands.centre), look: "More of your game in the middle than this match.", next: "more" },
        sessions: BLOCKS["through-middle"],
      };
    }
    case "wide-angle": {
      if (!(space && space.id === "space-centre")) return null;
      return {
        id: "wide-angle",
        title: "Offer one wide angle.",
        headline: ["Offer one", "wide angle."],
        short: "Offer one wide angle",
        story: ["After you pass in the middle,", "drift wide once."],
        why: "Most of your game stayed through the middle. One drift wide gives your team a new line to find you.",
        whyShort: "One drift wide gives your team a new line to find you.",
        light: space.light,
        evidence: space.evidence,
        observation: space,
        mission: "After you pass in the middle, drift wide once to give a new angle.",
        cue: ["Passed in the middle?", "Drift wide once."],
        missionNote: "Just once a half. We'll look for it in your next game.",
        proof: { label: "Time on the wings", baseline: pctText(analysis.bands.far + analysis.bands.near), look: "More of your game out wide than this match.", next: "more" },
        sessions: BLOCKS["wide-angle"],
      };
    }
    case "other-end": {
      if (!(space && !["space-far", "space-near", "space-centre"].includes(space.id))) return null;
      return {
        id: "other-end",
        title: "Join one move at the other end.",
        headline: ["Join one move", "at the other end."],
        short: "Join one move further",
        story: ["When your team wins the ball,", "follow one move further."],
        why: "Your game stayed mostly at one end. Following one move further gives your team an extra option.",
        whyShort: "Following one move further gives your team an extra option.",
        light: space.light,
        evidence: space.evidence,
        observation: space,
        mission: "When your team wins the ball, follow one move into a third you don't usually reach.",
        cue: ["Your team won the ball?", "Follow one move further."],
        missionNote: "One move is enough. We'll look for it in your next game.",
        proof: { label: "How much of the pitch you reached", baseline: pctText(analysis.reach), look: "A bigger share of the pitch than this match.", next: "more" },
        sessions: BLOCKS["other-end"],
      };
    }
    case "busy-fifteen": {
      if (!intensity) return null;
      return {
        id: "busy-fifteen",
        title: "Find your busy fifteen again.",
        headline: ["Find your busy fifteen", "again."],
        short: "Find your busy fifteen",
        story: ["You found one busy spell.", "Find it again, on purpose."],
        why: "You had one clear burst of work in this game. The next step is finding it on purpose.",
        whyShort: "You found one burst. Next, find it on purpose.",
        light: intensity.light,
        evidence: intensity.evidence,
        observation: intensity,
        mission: "Pick one moment in each half to play at your busiest pace.",
        cue: ["Once each half,", "play at your busiest pace."],
        missionNote: "Two moments in total. We'll look for them in your next game.",
        proof: { label: "Clear busy spells", baseline: "1", look: "More than one busy spell next time.", next: "twice" },
        sessions: BLOCKS["busy-fifteen"],
      };
    }
    case "finish-strong": {
      const tempo = input.tempo;
      const halves = analysis.halves;
      if (!tempo || tempo.id !== "tempo-earlier" || !halves || !(halves.firstRate > 0)) return null;
      const kept = roundTo((100 * halves.secondRate) / halves.firstRate, 5);
      return {
        id: "finish-strong",
        title: "Finish as strong as you start.",
        headline: ["Finish as strong", "as you start."],
        short: "Finish strong",
        story: ["You started quicker than you finished.", "Keep one burst for the last ten minutes."],
        why: `Late in the match you appear to have covered about ${kept}% of the ground a minute you covered early on. Plenty of games turn late.`,
        whyShort: "Plenty of games turn late.",
        light: tempo.light,
        evidence: tempo.evidence,
        observation: tempo,
        mission: "In the last ten minutes, try one sprint you'd usually let go.",
        cue: ["Last ten minutes?", "One more sprint than feels easy."],
        missionNote: "Just one. We'll look at the end of your next match.",
        proof: { label: "Your pace late in the match, against early on", baseline: `${kept}%`, look: "Your late pace closer to your early pace.", next: "closer" },
        sessions: BLOCKS["finish-strong"],
      };
    }
    case "help-cameras": {
      const seen = input.seenPct;
      return {
        id: "help-cameras",
        title: "Help the cameras find you.",
        headline: ["Help the cameras", "find you."],
        short: "Help the cameras find you",
        story: ["We only saw you for part of this match.", "Tap yourself in a few moments."],
        why: "We saw you for only part of this match, so your numbers are held back. A few taps tell us which player is you, and the next version of this match follows you.",
        whyShort: "A few taps, and the next version of this match follows you.",
        light: "soft",
        evidence: [],
        observation: null,
        mission: "Tap yourself in a few moments of this match.",
        cue: ["Before your next match,", "tap yourself in a few moments."],
        missionNote: "It takes a minute. Your numbers come back when the match is read again.",
        proof: { label: "How much of the match we saw you", baseline: seen != null ? `about ${roundTo(seen, 5)}%` : null, look: "More of the match with you in it.", next: "more of you" },
        sessions: BLOCKS["help-cameras"],
      };
    }
    case "keeper":
      return {
        id: "keeper",
        title: "Keepers get their own focus soon.",
        headline: ["Keepers get", "their own focus soon."],
        short: "Keeper focus soon",
        story: ["You played in goal.", "Keepers get their own focus soon."],
        why: "What we read so far (where outfield players run, and the ball around them) doesn't fit a keeper's game. Your story and highlights still work.",
        whyShort: "Your story and highlights still work.",
        light: "soft",
        evidence: [],
        observation: null,
        mission: "Play your game.",
        cue: ["In goal again?", "Play your game."],
        missionNote: "We'll tell you when keepers get their own focus.",
        proof: { label: "Your matches in goal", baseline: null, look: "Another match, so there's more to read.", next: "another match" },
        sessions: BLOCKS.keeper,
      };
    case "baseline":
      return {
        id: "baseline",
        title: "Play your next game with the cameras on.",
        headline: ["Play your next game", "with the cameras on."],
        short: "Play with the cameras on",
        story: ["This match is your starting point.", "Play your next one with the cameras on."],
        why: "We didn't see enough of you yet to pick something to change. This match is your starting point.",
        whyShort: "One more match and we can pick something to change.",
        light: "soft",
        evidence: [],
        observation: null,
        mission: "Play as you normally would.",
        cue: ["Play as you normally would.", "This match is your starting point."],
        missionNote: "After three matches we can start comparing you with yourself.",
        proof: { label: "Your baseline", baseline: null, look: "A second match, so there's something to compare.", next: "a second match" },
        sessions: BLOCKS.baseline,
      };
  }
}

/** The focus when nothing personal decides: the first one this match shows, in DEFAULT_ORDER. */
export function buildEdge(findings: Finding[], analysis: PlayerAnalysis, pattern: BallPattern | null = null): NextEdge {
  const input = { findings, analysis, pattern };
  for (const id of DEFAULT_ORDER) {
    const edge = edgeFor(id, input);
    if (edge) return edge;
  }
  return edgeFor("baseline", input)!;
}

/** The part of the pitch the edge asks the player to reach: the diagram becomes the work. */
export function edgeTarget(edge: NextEdge, field: Field): Overlay {
  if (edge.id === "show-for-ball" && edge.side) {
    const [from, to] = bandSpan(edge.side, field);
    return { kind: "band", axis: "y", from, to };
  }
  if (edge.id === "through-middle" || edge.id === "hold-the-outlet") {
    const [from, to] = bandSpan("centre", field);
    return { kind: "band", axis: "y", from, to };
  }
  if (edge.id === "wide-angle") {
    return { kind: "bands", axis: "y", ranges: [bandSpan("far", field), bandSpan("near", field)] };
  }
  return { kind: "none" };
}
