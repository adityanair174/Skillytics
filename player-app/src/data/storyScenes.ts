// The match story, staged: the frames buildStory writes (data/story.ts), cut into scenes and
// beats on one pitch-at-night stage (components/story/StoryStage.tsx).
//
// The story is told the way a good talk is: a plain slate first, then the floodlights; one
// idea per beat; a number grows on the same picture instead of a new card; each scene comes
// in through its own camera move; it ends where the next match begins. Nothing here invents
// a fact: every line comes from a frame that already passed its gates, and a scene without
// evidence is left out, never padded.

import type { Span } from "./analysis";
import type { PlayerView } from "./match";
import { type Frame, LONG_MATCH_S } from "./story";
import { lengthsPhrase } from "./game";
import { formatClock, formatDistance, formatSpeed, formatZones, possessionLine } from "./trust";
import type { MatchData, TeamId } from "./types";
import type { SceneTiming, TransitionName } from "../lib/storyEngine";

export type SceneId = "open" | "game" | "where" | "rhythm" | "moment" | "ball" | "edge" | "week" | "next";

/** The counter in the corner: like a page number, except it tells the story. */
export type Hud =
  | { kind: "text"; text: string }
  /** the match clock of the replay on the stage */
  | { kind: "clock" }
  /** your ground covered, up to where your line has been drawn */
  | { kind: "metres" }
  /** your team's share of the contested pitch at the replay's moment */
  | { kind: "share" }
  /** pitch lengths laid down so far, while they pile up */
  | { kind: "lengths" };

export interface Replay {
  from: number;
  to: number;
  /** "beat": from -> to across the beat; "loop": real time (x speed), round and round */
  mode: "beat" | "loop";
  speed?: number;
}

/** What the stage shows during a beat. It glides from one cue to the next. */
export interface StageCue {
  /** floodlights, 0..1 */
  light: number;
  /** the pitch markings, 0..1 */
  lines: number;
  /** everyone else, 0..1 */
  crowd: number;
  /** you, 0..1 */
  you: number;
  /** the match time the stage plays through; null holds where it was */
  replay: Replay | null;
  /** your line across the pitch: none, drawn across the beat, or whole */
  trail: "none" | "grow" | "full";
  trailSpan: [number, number];
  /** each team's colour over the ground it held, 0..1 */
  territory: number;
  /** where you played, rising off the pitch, 0..1 */
  heat: number;
  /** the ball: none, its recent path in the replay, or one spell's whole path */
  ball: "none" | "replay" | "spell";
  /** the next edge's part of the pitch, 0..1 */
  target: number;
  /** 1 is the whole pitch; above 1 the camera closes in on you */
  zoom: number;
  /** pitch lengths laid end to end (0 = off) */
  lengths: number;
  /** 0..1: the pitch pulls back into a dot on your line of matches */
  season: number;
}

export interface Flaps {
  label: string;
  value: string;
  tone: "yours" | "theirs" | "even";
}

export interface StoryBeat {
  dur: number;
  hold: number;
  /** small mono line, the camera's voice */
  kicker?: string;
  /** the serif line, and its lit second half */
  lead?: string;
  lit?: string;
  sub?: string;
  /** start this scene's words afresh instead of adding a line */
  fresh?: boolean;
  /** one number, counted up across the beat ("slam" lands it with a jolt) */
  big?: { value: number; unit: string; qualifier?: string; decimals?: number; slam?: boolean };
  flaps?: Flaps;
  zones?: { zone: string; share: number }[];
  cta?: "show-me" | "edge" | "train" | "mission" | "end";
  hud: Hud;
  cue: StageCue;
}

export interface StoryScene extends SceneTiming {
  id: SceneId;
  /** which of buildStory's frames this scene tells (deep links use it) */
  frame: number;
  label: string;
  beats: StoryBeat[];
}

const CUE: StageCue = {
  light: 1,
  lines: 1,
  crowd: 0,
  you: 1,
  replay: null,
  trail: "none",
  trailSpan: [0, 0],
  territory: 0,
  heat: 0,
  ball: "none",
  target: 0,
  zoom: 1,
  lengths: 0,
  season: 0,
};

const cue = (over: Partial<StageCue>): StageCue => ({ ...CUE, ...over });
const pad2 = (n: number) => String(n).padStart(2, "0");
const cap = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);

export interface SceneOptions {
  /** this match's number among the player's matches, 1-based */
  matchNo: number;
}

export function buildScenes(data: MatchData, view: PlayerView, frames: Frame[], opts: SceneOptions): StoryScene[] {
  const match = data.bundle.match;
  const dur = match.duration_s;
  const field = match.field;
  const m = view.report.metrics;
  const team: TeamId = view.report.team;
  const scenes: StoryScene[] = [];
  const at = (kind: Frame["kind"]) => frames.findIndex((f) => f.kind === kind);
  const scene = (id: SceneId, frame: number, enter: TransitionName, beats: StoryBeat[]) => {
    if (beats.length) scenes.push({ id, frame, label: frames[frame]?.label ?? "", enter, beats });
  };

  // 01 · The slate, then the floodlights, then you.
  const open = at("open");
  if (open >= 0) {
    const f = frames[open];
    const slate = [match.title, match.venue, formatClock(dur)].filter(Boolean).join("  ·  ").toUpperCase();
    scene("open", open, "daybreak", [
      { dur: 0.9, hold: 1.5, kicker: slate, hud: { kind: "text", text: "0:00" }, cue: cue({ light: 0, lines: 0, you: 0 }) },
      {
        dur: dur >= LONG_MATCH_S ? 6 : 4.5,
        hold: 0.5,
        fresh: true,
        lead: f.lead,
        hud: { kind: "clock" },
        cue: cue({ crowd: 1, you: 0.4, replay: { from: 0, to: dur, mode: "beat" } }),
      },
      {
        dur: 2.4,
        hold: 2.6,
        fresh: true,
        lead: "We found you.",
        lit: f.lit,
        hud: { kind: "text", text: f.short.replace(/^Seen for /, "").toUpperCase() },
        cue: cue({ crowd: 0.14, trail: "grow", trailSpan: [0, dur], zoom: 1.16 }),
      },
    ]);
  }

  // 02 · The game around you: each team's colour over the ground it held, then the turn.
  const game = at("game");
  if (game >= 0) {
    const f = frames[game];
    const turn = view.context.arc.turn;
    const split = turn !== null && turn > 5 && turn < dur - 5 ? turn : dur / 2;
    const play = cue({ territory: 1, crowd: 0.6, you: 0.9 });
    scene("game", game, "wash", [
      { dur: 4, hold: 0.6, lead: f.lead, hud: { kind: "share" }, cue: { ...play, replay: { from: 0, to: split, mode: "beat" } } },
      { dur: 4, hold: 2.2, lit: f.lit, sub: f.sub, hud: { kind: "share" }, cue: { ...play, replay: { from: split, to: dur, mode: "beat" } } },
    ]);
  }

  // 03 · Where you were: your game rising off the pitch.
  const where = at("where");
  if (where >= 0) {
    const f = frames[where];
    const top = Math.max(...Object.values(view.analysis.bands));
    const pct = `${Math.round((top * 100) / 5) * 5}%`;
    const still = cue({ heat: 1, crowd: 0, you: 0, light: 0.8 });
    scene("where", where, "rise", [
      { dur: 2.2, hold: 0.6, lead: f.lead, hud: { kind: "text", text: pct }, cue: still },
      { dur: 1.6, hold: 2.4, lit: f.lit, sub: f.sub, hud: { kind: "text", text: pct }, cue: still },
    ]);
  }

  // 04 · Your moment: one number slammed down, then the moment itself.
  const moment = at("moment");
  if (moment >= 0) {
    const f = frames[moment];
    const span: Span = f.clips[0] ?? { start: 0, end: Math.min(dur, 10) };
    const speed = formatSpeed(m.sustained_top_speed);
    const kmh = speed ? Number(speed.kmh.replace(/[^\d.]/g, "")) : NaN;
    const busiest = view.analysis.busiest;
    const big: StoryBeat["big"] =
      f.variant === "busiest" && busiest && busiest.typical > 0
        ? { value: Math.round((busiest.rate / busiest.typical) * 10) / 10, unit: "× your usual pace", decimals: 1, slam: true }
        : Number.isFinite(kmh)
          ? { value: kmh, unit: "km/h", qualifier: speed?.qualifier || undefined, slam: true }
          : undefined;
    const play = cue({ replay: { from: span.start, to: span.end, mode: "loop", speed: f.clipSpeed }, crowd: 0.45, zoom: 1.45 });
    scene("moment", moment, "slam", [
      { dur: 1.2, hold: 2.4, kicker: f.lead.replace(/,$/, "").toUpperCase(), big, lit: f.lit, hud: { kind: "text", text: formatClock(span.start) }, cue: play },
      { dur: 1.4, hold: 3, sub: f.sub, cta: "show-me", hud: { kind: "text", text: formatClock(span.start) }, cue: { ...play, zoom: 1.2 } },
    ]);
  }

  // 05 · Your rhythm: the line you drew while the metres climb, then what that distance means.
  const rhythm = at("rhythm");
  if (rhythm >= 0) {
    const f = frames[rhythm];
    const distance = formatDistance(m.distance);
    const metres = typeof m.distance.value === "number" ? m.distance.value : null;
    const zones = formatZones(m.speed_zones);
    const beats: StoryBeat[] = [];
    if (distance && metres !== null) {
      const shown = distance.unit === "km" ? Math.round(Number(distance.value) * 1000) : Number(distance.value);
      beats.push({
        dur: 4.2,
        hold: 0.8,
        kicker: "GROUND COVERED",
        big: { value: shown, unit: "m", qualifier: distance.qualifier || undefined },
        // the clock runs along your line while the big number climbs; they never disagree
        hud: { kind: "clock" },
        cue: cue({ trail: "grow", trailSpan: [0, dur] }),
      });
      const lengths = Math.round(metres / field.length_m);
      if (lengths >= 2) {
        beats.push({
          dur: lengths > 12 ? 3 : 2.2,
          hold: 1.8,
          fresh: true,
          lead: `${cap(lengthsPhrase(metres, field))}.`,
          hud: { kind: "lengths" },
          cue: cue({ trail: "full", trailSpan: [0, dur], you: 0.5, lengths }),
        });
      }
    }
    beats.push({
      dur: 2.2,
      hold: 2.4,
      fresh: true,
      lead: f.lead,
      lit: f.lit,
      zones: zones ? zones.shares.map((s) => ({ zone: s.zone, share: s.share })) : undefined,
      hud: distance ? { kind: "metres" } : { kind: "text", text: "PACE" },
      cue: cue({ trail: "full", trailSpan: [0, dur] }),
    });
    scene("rhythm", rhythm, "line", beats);
  }

  // 06 · The ball: who had more of it on the board, then where it went and where you went.
  const ballBeats: StoryBeat[] = [];
  const call = possessionLine(data.bundle, team);
  const possession = data.bundle.possession;
  if (call && possession?.call) {
    const other: TeamId = team === "team_a" ? "team_b" : "team_a";
    const value = possession.call === "even" ? "EVEN" : data.bundle.teams[possession.call].name.toUpperCase();
    ballBeats.push({
      dur: 1.6,
      hold: 2.6,
      flaps: { label: "MORE OF THE BALL", value, tone: possession.call === "even" ? "even" : possession.call === team ? "yours" : "theirs" },
      lead: call.title,
      sub: possession.call === other || possession.call === team ? "From the touches we saw. Who had more, never by how much." : "From the touches we saw.",
      hud: { kind: "text", text: "BALL" },
      cue: cue({ ball: "replay", replay: { from: 0, to: dur, mode: "beat" }, crowd: 0.25, you: 0.6, light: 0.85 }),
    });
  }
  const pattern = at("pattern");
  if (pattern >= 0) {
    const f = frames[pattern];
    const spells = f.clips.slice(0, 3);
    spells.forEach((spell, k) => {
      const last = k === spells.length - 1;
      ballBeats.push({
        dur: Math.max(1.6, Math.min(3.2, (spell.end - spell.start) / Math.max(1, f.clipSpeed))),
        hold: last ? 2.6 : 0.5,
        fresh: k === 0,
        lead: k === 0 ? f.lead : undefined,
        lit: last ? f.lit : undefined,
        sub: last ? f.sub : undefined,
        cta: last ? "show-me" : undefined,
        hud: { kind: "text", text: `${k + 1} / ${spells.length}` },
        cue: cue({ ball: "spell", replay: { from: spell.start, to: spell.end, mode: "beat" }, trail: "grow", trailSpan: [spell.start, spell.end], crowd: 0.25, zoom: 1.08 }),
      });
    });
  }
  if (ballBeats.length) scene("ball", pattern >= 0 ? pattern : Math.max(0, at("edge") - 1), call ? "flaps" : "line", ballBeats);

  // 07 · Your next edge: the part of the pitch it's about, drawn in.
  const edge = at("edge");
  if (edge >= 0) {
    const f = frames[edge];
    const aim = cue({ target: 1, heat: 0.3, you: 0 });
    scene("edge", edge, "line", [
      { dur: 1.8, hold: 0.8, kicker: f.lightLabel.toUpperCase(), lead: f.lead, hud: { kind: "text", text: "NEXT" }, cue: aim },
      { dur: 1.6, hold: 3.2, lit: f.lit, sub: f.sub, cta: view.edge.evidence.length ? "edge" : undefined, hud: { kind: "text", text: "NEXT" }, cue: aim },
    ]);
  }

  // 08 · Your week.
  const week = at("week");
  if (week >= 0) {
    const f = frames[week];
    scene("week", week, "rise", [
      { dur: 1.6, hold: 3.4, kicker: f.lightLabel.toUpperCase(), lead: f.lead, lit: f.lit, sub: f.sub, cta: "train", hud: { kind: "text", text: f.short.toUpperCase() }, cue: cue({ light: 0.45, you: 0, heat: 0.12, target: 0.55 }) },
    ]);
  }

  // 09 · You are here, and the next match: the slate comes back, empty.
  const promise = at("promise");
  const end = at("end");
  const next: StoryBeat[] = [];
  const here = cue({ season: 1, trail: "full", trailSpan: [0, dur] });
  const now = `MATCH ${pad2(opts.matchNo)}`;
  const then = `MATCH ${pad2(opts.matchNo + 1)}`;
  next.push({ dur: 1.8, hold: 1.6, kicker: now, lead: "You are here.", hud: { kind: "text", text: now }, cue: here });
  if (promise >= 0) {
    const f = frames[promise];
    next.push({
      dur: 1.8,
      hold: 3.2,
      fresh: true,
      kicker: [then, match.venue, "–:––"].filter(Boolean).join("  ·  ").toUpperCase(),
      lead: f.lead,
      lit: f.lit,
      sub: f.sub,
      cta: "mission",
      hud: { kind: "text", text: then },
      cue: here,
    });
  }
  if (end >= 0) {
    const f = frames[end];
    next.push({ dur: 1.4, hold: Number.POSITIVE_INFINITY, fresh: true, lead: f.lead, lit: f.lit, cta: "end", hud: { kind: "text", text: then }, cue: here });
  }
  scene("next", promise >= 0 ? promise : Math.max(0, end), "portal-out", next);

  return scenes;
}

/** The scene telling a deep-linked frame (`?frame=4`), or else the nearest one before it. */
export function sceneForFrame(scenes: StoryScene[], frame: number): number {
  const exact = scenes.findIndex((s) => s.frame === frame);
  if (exact >= 0) return exact;
  let best = 0;
  scenes.forEach((s, i) => {
    if (s.frame <= frame && s.frame >= scenes[best].frame) best = i;
  });
  return best;
}

/** Every line on screen at a beat: the scene's beats so far, from its last fresh start. */
export function linesAt(scene: StoryScene, beat: number): { beat: number; part: "kicker" | "lead" | "lit" | "sub"; text: string }[] {
  let from = 0;
  for (let i = 0; i <= beat; i++) if (scene.beats[i].fresh) from = i;
  const out: { beat: number; part: "kicker" | "lead" | "lit" | "sub"; text: string }[] = [];
  for (let i = from; i <= beat; i++) {
    const b = scene.beats[i];
    // a later beat's kicker replaces the earlier one; the serif lines accumulate
    if (b.kicker) {
      const k = out.findIndex((l) => l.part === "kicker");
      if (k >= 0) out.splice(k, 1);
      out.unshift({ beat: i, part: "kicker", text: b.kicker });
    }
    if (b.lead) out.push({ beat: i, part: "lead", text: b.lead });
    if (b.lit) out.push({ beat: i, part: "lit", text: b.lit });
    if (b.sub) {
      const k = out.findIndex((l) => l.part === "sub");
      if (k >= 0) out.splice(k, 1);
      out.push({ beat: i, part: "sub", text: b.sub });
    }
  }
  return out;
}
