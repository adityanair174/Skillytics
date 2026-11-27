// A match story cut like a film, not paged like a slideshow.
//
// The story is scenes, and a scene is beats. A tap reveals the next beat, and the scene's
// picture builds on what is already there (the light comes up, then the players, then you).
// Moving to the next scene runs that scene's named transition: a camera move through one
// pitch-at-night world, never a card swap. A tap during a transition hurries it instead of
// queueing another, and earlier beats catch up quickly when someone taps ahead.
//
// Pure and mutable on purpose: the story screen steps it once per animation frame.

export type TransitionName = "daybreak" | "portal-in" | "wash" | "rise" | "line" | "slam" | "flaps" | "portal-out" | "cut";

/** How long each transition runs forwards, in seconds. Backwards runs at 55%. */
export const TRANSITION_S: Record<TransitionName, number> = {
  daybreak: 1.6,
  "portal-in": 1.1,
  wash: 1.2,
  rise: 1.0,
  line: 1.0,
  slam: 0.7,
  flaps: 0.9,
  "portal-out": 1.4,
  cut: 0.35,
};

export interface BeatTiming {
  /** seconds the beat takes to build */
  dur: number;
  /** seconds it rests once built, before the story moves on by itself */
  hold: number;
}

export interface SceneTiming {
  /** the transition that brings this scene in */
  enter: TransitionName;
  beats: BeatTiming[];
}

export interface Transition {
  from: number;
  to: number;
  name: TransitionName;
  /** seconds run so far (scaled by speed) */
  t: number;
  dur: number;
  speed: number;
  reverse: boolean;
  /** the scene index switches to `to` halfway through */
  switched: boolean;
}

export interface Engine {
  scene: number;
  beat: number;
  /** each beat of the current scene, 0..1, linear in time; consumers ease it */
  p: number[];
  /** seconds the current beat has rested, fully built */
  dwell: number;
  trans: Transition | null;
  /** seconds since the current scene came in */
  sceneT: number;
}

/** earlier beats catch up this much faster when someone taps ahead */
const CATCH_UP = 3;
/** later beats unbuild this much faster when someone goes back */
const REWIND = 2.4;
/** a tap during a transition runs it this much faster */
const HURRY = 3.5;
/** reduced motion: everything builds at once */
const INSTANT = 1e6;

const lastBeat = (scenes: SceneTiming[], scene: number) => scenes[scene].beats.length - 1;

function settle(e: Engine, scenes: SceneTiming[], scene: number, beat: number): void {
  e.scene = scene;
  e.beat = Math.max(0, Math.min(lastBeat(scenes, scene), beat));
  e.p = scenes[scene].beats.map((_, i) => (i < e.beat ? 1 : 0));
  e.dwell = 0;
  e.sceneT = 0;
}

export function createEngine(scenes: SceneTiming[], scene = 0, beat = 0): Engine {
  if (!scenes.length) throw new Error("a story needs at least one scene");
  const e: Engine = { scene: 0, beat: 0, p: [], dwell: 0, trans: null, sceneT: 0 };
  settle(e, scenes, Math.max(0, Math.min(scenes.length - 1, scene)), beat);
  return e;
}

/** The last beat of the last scene, fully settled: the story waits here for the player. */
export function atEnd(e: Engine, scenes: SceneTiming[]): boolean {
  return !e.trans && e.scene === scenes.length - 1 && e.beat === lastBeat(scenes, e.scene);
}

function startTransition(e: Engine, scenes: SceneTiming[], to: number, reverse: boolean): void {
  // Going back replays the current scene's own entrance in reverse, like rewinding the cut.
  const name = reverse ? scenes[e.scene].enter : scenes[to].enter;
  e.trans = { from: e.scene, to, name, t: 0, dur: TRANSITION_S[name] * (reverse ? 0.55 : 1), speed: 1, reverse, switched: false };
  e.dwell = 0;
}

export function advance(e: Engine, scenes: SceneTiming[]): Engine {
  if (e.trans) {
    e.trans.speed = HURRY;
    return e;
  }
  if (e.beat < lastBeat(scenes, e.scene)) {
    e.beat += 1;
    e.dwell = 0;
  } else if (e.scene < scenes.length - 1) {
    startTransition(e, scenes, e.scene + 1, false);
  }
  return e;
}

export function back(e: Engine, scenes: SceneTiming[]): Engine {
  if (e.trans) {
    e.trans.speed = HURRY;
    return e;
  }
  if (e.beat > 0) {
    e.beat -= 1;
    e.dwell = 0;
  } else if (e.scene > 0) {
    startTransition(e, scenes, e.scene - 1, true);
  }
  return e;
}

/** Straight to a scene, no transition (deep links, "watch again"). */
export function jump(e: Engine, scenes: SceneTiming[], scene: number, beat = 0): Engine {
  e.trans = null;
  settle(e, scenes, Math.max(0, Math.min(scenes.length - 1, scene)), beat);
  return e;
}

/** 0..1 through the running transition, or null. */
export function transitionProgress(e: Engine): number | null {
  return e.trans ? Math.min(1, e.trans.t / Math.max(1e-4, e.trans.dur)) : null;
}

export function stepEngine(e: Engine, scenes: SceneTiming[], dt: number, opts: { auto: boolean; instant?: boolean } = { auto: true }): Engine {
  const k = opts.instant ? INSTANT : 1;
  const tr = e.trans;
  if (tr) {
    tr.t += dt * tr.speed * k;
    if (!tr.switched && tr.t >= tr.dur / 2) {
      tr.switched = true;
      const beat = tr.reverse ? lastBeat(scenes, tr.to) : 0;
      settle(e, scenes, tr.to, beat);
      // Back into a scene: it arrives already built, the way it was left.
      if (tr.reverse) e.p = e.p.map(() => 1);
    }
    if (tr.t >= tr.dur) e.trans = null;
  }

  const beats = scenes[e.scene].beats;
  for (let i = 0; i < beats.length; i++) {
    const rate = (dt / Math.max(1e-4, beats[i].dur)) * k;
    if (i <= e.beat) e.p[i] = Math.min(1, e.p[i] + rate * (i < e.beat ? CATCH_UP : 1));
    else e.p[i] = Math.max(0, e.p[i] - rate * REWIND);
  }
  e.sceneT += dt;

  // While the incoming scene is still behind the cut, nothing moves on by itself.
  if (e.trans && !e.trans.switched) return e;
  if (e.p[e.beat] >= 1) {
    e.dwell += dt;
    if (opts.auto && !e.trans && !atEnd(e, scenes) && e.dwell >= beats[e.beat].hold) advance(e, scenes);
  }
  return e;
}
