import type { Demo } from "../data/edge";

// Drill demos as a few keyframes each: where the player, the ball and the player's eyes
// are over one loop. A 320 x 180 training ground, wall at the top (or left), cones as
// markers. Small enough to read in a glance, honest enough to copy.

export type Pt = [number, number];

export interface Key {
  t: number;
  p: Pt;
}

export interface AngleKey {
  t: number;
  /** degrees in screen space: 0 right, 90 down, -90 up */
  a: number;
}

export interface Flash {
  t0: number;
  t1: number;
  at: Pt;
  text: string;
}

export interface Arrow {
  t0: number;
  t1: number;
  from: Pt;
  to: Pt;
}

export interface Scene {
  /** seconds per loop */
  dur: number;
  wall?: "top" | "left";
  markers: Pt[];
  player: Key[] | null;
  ball: Key[] | null;
  facing: AngleKey[] | null;
  flashes: Flash[];
  arrows: Arrow[];
  lit: { t0: number; t1: number; marker: number }[];
  special?: "rehearse" | "mastery";
  /** a still that explains the drill on its own, for reduced motion */
  still: number;
}

export const W = 320;
export const H = 180;

const ease = (u: number) => u * u * (3 - 2 * u);

export function at(keys: Key[], t: number): Pt {
  if (t <= keys[0].t) return keys[0].p;
  for (let i = 1; i < keys.length; i++) {
    const b = keys[i];
    if (t <= b.t) {
      const a = keys[i - 1];
      const u = ease((t - a.t) / Math.max(1e-6, b.t - a.t));
      return [a.p[0] + (b.p[0] - a.p[0]) * u, a.p[1] + (b.p[1] - a.p[1]) * u];
    }
  }
  return keys[keys.length - 1].p;
}

export function angleAt(keys: AngleKey[], t: number): number {
  if (t <= keys[0].t) return keys[0].a;
  for (let i = 1; i < keys.length; i++) {
    const b = keys[i];
    if (t <= b.t) {
      const a = keys[i - 1];
      const u = ease((t - a.t) / Math.max(1e-6, b.t - a.t));
      const delta = ((((b.a - a.a) % 360) + 540) % 360) - 180;
      return a.a + delta * u;
    }
  }
  return keys[keys.length - 1].a;
}

/** 0..1 visibility for a window, with a short fade at each end. */
export function windowAlpha(t: number, t0: number, t1: number, fade = 0.03): number {
  if (t0 <= 0 && t1 >= 1) return 1;
  if (t < t0 || t > t1) return 0;
  return Math.min(1, (t - t0) / fade, (t1 - t) / fade);
}

/** The distinct points a track passes through, for the faint guide path. */
export function waypoints(keys: Key[]): Pt[] {
  const out: Pt[] = [];
  for (const k of keys) {
    const last = out[out.length - 1];
    if (!last || Math.hypot(last[0] - k.p[0], last[1] - k.p[1]) > 2) out.push(k.p);
  }
  return out;
}

const k = (t: number, p: Pt): Key => ({ t, p });
const off = (p: Pt, dx: number, dy: number): Pt => [p[0] + dx, p[1] + dy];
const base = (dur: number): Omit<Scene, "player" | "ball" | "facing"> => ({ dur, markers: [], flashes: [], arrows: [], lit: [], still: 0.5 });

function wallPass(to: "side" | "inside" | "wide" | "stay", every: 1 | 3): Scene {
  const P: Pt = [160, 128];
  const T: Pt = to === "side" ? [230, 110] : to === "inside" ? [100, 102] : to === "wide" ? [238, 140] : P;
  const front = (p: Pt) => off(p, 0, -15);
  const wall: Pt = to === "stay" ? [122, 20] : [160, 20];
  const cue = to === "stay" ? "Stay" : "Show!";
  const cueAt = off(T, to === "inside" ? -6 : 6, -36);
  if (every === 1) {
    return {
      ...base(3.4),
      wall: "top",
      player: [k(0, P), k(0.3, P), k(0.52, T), k(0.74, T), k(0.97, P), k(1, P)],
      ball: [k(0, front(P)), k(0.2, wall), k(0.3, wall), k(0.56, front(T)), k(0.74, front(T)), k(0.97, front(P)), k(1, front(P))],
      facing: null,
      flashes: [{ t0: 0.3, t1: 0.58, at: cueAt, text: cue }],
      still: 0.6,
    };
  }
  return {
    ...base(5.4),
    wall: "top",
    player: [k(0, P), k(0.5, P), k(0.66, T), k(0.82, T), k(0.97, P), k(1, P)],
    ball: [
      k(0, front(P)),
      k(0.09, wall),
      k(0.17, front(P)),
      k(0.24, front(P)),
      k(0.33, wall),
      k(0.41, front(P)),
      k(0.46, front(P)),
      k(0.55, wall),
      k(0.6, wall),
      k(0.72, front(T)),
      k(0.82, front(T)),
      k(0.97, front(P)),
      k(1, front(P)),
    ],
    facing: null,
    flashes: [
      { t0: 0.0, t1: 0.17, at: off(P, 34, -32), text: "1" },
      { t0: 0.24, t1: 0.41, at: off(P, 34, -32), text: "2" },
      { t0: 0.48, t1: 0.74, at: cueAt, text: `3 · ${cue}` },
    ],
    still: 0.7,
  };
}

function shoulderCheck(): Scene {
  const P: Pt = [160, 96];
  const front = off(P, 0, -14);
  const wall: Pt = [160, 20];
  return {
    ...base(3.8),
    wall: "top",
    markers: [
      [108, 160],
      [214, 162],
    ],
    player: [k(0, P), k(1, P)],
    ball: [k(0, front), k(0.36, front), k(0.44, wall), k(0.52, front), k(0.82, front), k(0.9, wall), k(0.98, front), k(1, front)],
    facing: [
      { t: 0, a: -90 },
      { t: 0.1, a: -90 },
      { t: 0.17, a: 128 },
      { t: 0.28, a: 128 },
      { t: 0.35, a: -90 },
      { t: 0.56, a: -90 },
      { t: 0.63, a: 56 },
      { t: 0.74, a: 56 },
      { t: 0.81, a: -90 },
      { t: 1, a: -90 },
    ],
    flashes: [
      { t0: 0.16, t1: 0.3, at: [72, 120], text: "Glance back" },
      { t0: 0.62, t1: 0.76, at: [250, 124], text: "Glance back" },
    ],
    lit: [
      { t0: 0.17, t1: 0.32, marker: 0 },
      { t0: 0.63, t1: 0.78, marker: 1 },
    ],
    still: 0.22,
  };
}

function scan(): Scene {
  const P: Pt = [160, 112];
  const front = off(P, 0, -14);
  return {
    ...base(3.8),
    wall: "top",
    player: [k(0, P), k(1, P)],
    ball: [k(0, front), k(0.5, front), k(0.6, [160, 20]), k(0.72, front), k(1, front)],
    facing: [
      { t: 0, a: -90 },
      { t: 0.08, a: -90 },
      { t: 0.16, a: -155 },
      { t: 0.26, a: -155 },
      { t: 0.32, a: -25 },
      { t: 0.42, a: -25 },
      { t: 0.48, a: -90 },
      { t: 1, a: -90 },
    ],
    flashes: [
      { t0: 0.14, t1: 0.27, at: [96, 120], text: "1" },
      { t0: 0.3, t1: 0.43, at: [224, 120], text: "2" },
    ],
    still: 0.2,
  };
}

function diagonal(to: "side" | "inside", dribble: boolean, long: boolean): Scene {
  if (dribble) {
    const A: Pt = [54, 146];
    const B: Pt = [150, 146];
    const C: Pt = [240, 70];
    const lead = (p: Pt) => off(p, 9, -5);
    return {
      ...base(4.2),
      markers: [A, B, C].map((p) => off(p, 0, 16)),
      player: [k(0, A), k(0.32, B), k(0.55, C), k(0.62, C), k(0.98, A), k(1, A)],
      ball: [k(0, lead(A)), k(0.32, lead(B)), k(0.55, lead(C)), k(0.62, lead(C)), k(0.98, lead(A)), k(1, lead(A))],
      facing: null,
      flashes: [
        { t0: 0.02, t1: 0.3, at: [102, 112], text: "Along the line" },
        { t0: 0.32, t1: 0.56, at: [214, 116], text: "Cut inside" },
      ],
      still: 0.45,
    };
  }
  const S: Pt = long ? [46, 150] : to === "side" ? [104, 72] : [70, 150];
  const E: Pt = long ? [276, 56] : to === "side" ? [216, 150] : [214, 64];
  const run = (Math.atan2(E[1] - S[1], E[0] - S[0]) * 180) / Math.PI;
  const back = run + 180;
  return {
    ...base(long ? 4.4 : 3.8),
    markers: [off(S, 0, 16), off(E, 0, 16)],
    player: [k(0, S), k(0.08, S), k(long ? 0.4 : 0.34, E), k(0.48, E), k(0.96, S), k(1, S)],
    ball: null,
    facing: [
      { t: 0, a: run },
      { t: 0.34, a: run },
      { t: 0.4, a: -125 },
      { t: 0.48, a: -125 },
      { t: 0.52, a: back },
      { t: 0.94, a: back },
      { t: 1, a: run },
    ],
    flashes: [
      { t0: 0, t1: 0.12, at: off(S, 0, -30), text: "Go!" },
      { t0: 0.36, t1: 0.5, at: off(E, -6, -34), text: long ? "Sprint done" : "Open up" },
      { t0: 0.54, t1: 0.92, at: [160, 26], text: long ? "Walk back slowly" : "Jog back" },
    ],
    still: 0.42,
  };
}

function reactSide(): Scene {
  const C: Pt = [160, 112];
  const L: Pt = [84, 112];
  const R: Pt = [236, 112];
  return {
    ...base(4.6),
    markers: [off(L, 0, 20), off(R, 0, 20)],
    player: [k(0, C), k(0.1, C), k(0.24, L), k(0.36, L), k(0.48, C), k(0.6, C), k(0.74, R), k(0.86, R), k(0.98, C), k(1, C)],
    ball: null,
    facing: [
      { t: 0, a: -90 },
      { t: 1, a: -90 },
    ],
    flashes: [
      { t0: 0.02, t1: 0.22, at: [84, 56], text: "Left!" },
      { t0: 0.52, t1: 0.72, at: [236, 56], text: "Right!" },
    ],
    arrows: [
      { t0: 0.24, t1: 0.38, from: [84, 20], to: [84, 92] },
      { t0: 0.74, t1: 0.88, from: [236, 20], to: [236, 92] },
    ],
    still: 0.3,
  };
}

function burst(variant: "dribble" | "double" | "clap"): Scene {
  if (variant === "dribble") {
    const Z: Pt[] = [
      [46, 128],
      [86, 84],
      [126, 128],
      [166, 84],
      [206, 128],
      [246, 86],
    ];
    const player = [...Z.map((p, i) => k(i * 0.07, p)), k(0.42, [246, 146]), k(0.96, [46, 146]), k(1, Z[0])];
    return {
      ...base(5.2),
      player,
      ball: player.map((key) => k(key.t, off(key.p, 8, -6))),
      markers: [],
      facing: null,
      flashes: [
        { t0: 0, t1: 0.36, at: [96, 34], text: "15 s at match pace" },
        { t0: 0.42, t1: 0.95, at: [168, 34], text: "45 s walk" },
      ],
      still: 0.2,
    };
  }
  if (variant === "double") {
    const pts: Pt[] = [
      [52, 104],
      [136, 104],
      [220, 104],
    ];
    return {
      ...base(4.6),
      markers: pts.map((p) => off(p, 0, 22)),
      player: [k(0, pts[0]), k(0.12, pts[1]), k(0.18, pts[1]), k(0.3, pts[2]), k(0.36, pts[2]), k(0.96, pts[0]), k(1, pts[0])],
      ball: null,
      facing: null,
      flashes: [
        { t0: 0, t1: 0.14, at: [94, 62], text: "Burst" },
        { t0: 0.18, t1: 0.32, at: [178, 62], text: "Burst again" },
        { t0: 0.4, t1: 0.92, at: [136, 62], text: "Slow walk" },
      ],
      still: 0.25,
    };
  }
  return {
    ...base(4.8),
    markers: [
      [44, 128],
      [262, 128],
    ],
    player: [k(0, [44, 108]), k(0.36, [108, 108]), k(0.4, [108, 108]), k(0.56, [262, 108]), k(0.62, [262, 108]), k(1, [44, 108])],
    ball: null,
    facing: null,
    flashes: [
      { t0: 0.02, t1: 0.34, at: [76, 62], text: "Walk" },
      { t0: 0.34, t1: 0.48, at: [108, 62], text: "Clap!" },
      { t0: 0.42, t1: 0.58, at: [200, 62], text: "Burst" },
    ],
    still: 0.5,
  };
}

function halfTurn(drive: boolean): Scene {
  const P: Pt = [112, 96];
  const toWall: Pt = [24, 96];
  const left: Pt = [98, 98];
  const right: Pt = [126, 98];
  if (drive) {
    const E: Pt = [240, 96];
    return {
      ...base(4.4),
      wall: "left",
      player: [k(0, P), k(0.36, P), k(0.62, E), k(0.68, E), k(0.97, P), k(1, P)],
      ball: [k(0, left), k(0.12, toWall), k(0.18, toWall), k(0.32, right), k(0.36, right), k(0.62, off(E, 14, 2)), k(0.68, off(E, 14, 2)), k(0.97, left), k(1, left)],
      facing: [
        { t: 0, a: 180 },
        { t: 0.22, a: 180 },
        { t: 0.32, a: -40 },
        { t: 0.38, a: 0 },
        { t: 0.66, a: 0 },
        { t: 0.72, a: 180 },
        { t: 1, a: 180 },
      ],
      markers: [],
      flashes: [
        { t0: 0.26, t1: 0.4, at: [112, 56], text: "Open up" },
        { t0: 0.42, t1: 0.62, at: [190, 56], text: "Drive" },
      ],
      still: 0.5,
    };
  }
  return {
    ...base(4),
    wall: "left",
    player: [k(0, P), k(1, P)],
    ball: [k(0, left), k(0.12, toWall), k(0.18, toWall), k(0.32, left), k(0.4, right), k(0.52, toWall), k(0.58, toWall), k(0.72, left), k(1, left)],
    facing: [
      { t: 0, a: 180 },
      { t: 0.24, a: 180 },
      { t: 0.34, a: -40 },
      { t: 0.44, a: 0 },
      { t: 0.5, a: 180 },
      { t: 1, a: 180 },
    ],
    markers: [],
    flashes: [{ t0: 0.3, t1: 0.46, at: [112, 56], text: "Receive, release" }],
    still: 0.4,
  };
}

function chase(): Scene {
  const P: Pt = [56, 112];
  return {
    ...base(4.4),
    markers: [],
    player: [k(0, P), k(0.08, P), k(0.4, [218, 112]), k(0.46, [222, 112]), k(0.97, P), k(1, P)],
    ball: [k(0, off(P, 12, 0)), k(0.06, off(P, 12, 0)), k(0.3, [228, 112]), k(0.46, [234, 112]), k(0.97, off(P, 12, 0)), k(1, off(P, 12, 0))],
    facing: null,
    flashes: [
      { t0: 0.1, t1: 0.4, at: [140, 66], text: "Chase it" },
      { t0: 0.4, t1: 0.52, at: [228, 66], text: "One touch" },
    ],
    still: 0.3,
  };
}

function shuttle(): Scene {
  return {
    ...base(4.6),
    markers: [
      [110, 128],
      [200, 128],
      [262, 128],
    ],
    player: [k(0, [200, 108]), k(0.34, [110, 108]), k(0.4, [110, 108]), k(0.58, [262, 108]), k(0.64, [262, 108]), k(1, [200, 108])],
    ball: null,
    facing: null,
    flashes: [
      { t0: 0, t1: 0.34, at: [154, 60], text: "Jog back" },
      { t0: 0.4, t1: 0.58, at: [190, 60], text: "Sprint" },
      { t0: 0.64, t1: 0.98, at: [230, 60], text: "Walk" },
    ],
    still: 0.5,
  };
}

function mastery(): Scene {
  const ball: Key[] = [];
  for (let i = 0; i <= 16; i++) ball.push(k(i / 16, i % 2 === 0 ? [146, 96] : [174, 96]));
  return {
    ...base(2.4),
    markers: [],
    player: null,
    ball,
    facing: null,
    flashes: [{ t0: 0, t1: 1, at: [160, 34], text: "30 s each · both feet" }],
    special: "mastery",
    still: 0.5,
  };
}

function rehearse(): Scene {
  return { ...base(3.6), player: null, ball: null, facing: null, special: "rehearse", still: 0.7 };
}

export function buildScene(demo: Demo): Scene {
  switch (demo.kind) {
    case "wall-pass":
      return wallPass(demo.to, demo.every ?? 1);
    case "shoulder-check":
      return shoulderCheck();
    case "scan":
      return scan();
    case "diagonal":
      return diagonal(demo.to, !!demo.dribble, !!demo.long);
    case "react-side":
      return reactSide();
    case "burst":
      return burst(demo.variant);
    case "half-turn":
      return halfTurn(!!demo.drive);
    case "chase":
      return chase();
    case "shuttle":
      return shuttle();
    case "mastery":
      return mastery();
    case "rehearse":
      return rehearse();
  }
}
