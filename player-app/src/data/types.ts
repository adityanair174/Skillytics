// Shapes of the bundle written by scripts/export_match_bundle.py.
// Statuses are the pipeline's own (post_game_report 0.4.0); the app never upgrades them.

export type Status = "available" | "directional" | "withheld";
export type TeamId = "team_a" | "team_b";
export type Role = "player" | "player_review" | "player_unreported" | "keeper" | "official" | "unknown";

export interface MetricPayload {
  status: Status;
  value?: number | null;
  unit?: string;
  user_message?: string | null;
  reason_codes?: string[];
}

export interface SpeedZones extends MetricPayload {
  walk_m: number | null;
  jog_m: number | null;
  run_m: number | null;
  sprint_m: number | null;
}

export interface EffortPayload extends MetricPayload {
  observed_time_s?: number | null;
}

export interface PlayerMetrics {
  movement_heatmap: MetricPayload;
  distance: MetricPayload;
  work_rate: MetricPayload;
  sustained_top_speed: MetricPayload;
  speed_zones: SpeedZones;
  accel_efforts: EffortPayload;
  decel_efforts: EffortPayload;
  touches: MetricPayload;
  possession_time: MetricPayload;
  passing: PassingPayload;
  /** From post_game_report 0.8.0: the other team taking the ball off you where it barely moved, and you off them. */
  tackles?: TacklesPayload;
}

export interface PassingPayload extends MetricPayload {
  attempts?: number | null;
  completed?: number | null;
  accuracy_pct?: number | null;
}

export interface TacklesPayload extends MetricPayload {
  won?: number | null;
  lost?: number | null;
}

export type MetricKey = keyof PlayerMetrics;

export interface Moment {
  src: string;
  t: number;
}

export interface PlayerReport {
  key: string;
  team: TeamId;
  coverage: { observed_s: number | null; pct: number | null; camera_support: string | null };
  metrics: PlayerMetrics;
  moments: Moment[];
}

export interface ClaimPerson {
  key: string;
  role: Role;
  team: TeamId | null;
  box: [number, number, number, number];
}

export interface Field {
  length_m: number;
  width_m: number;
  halfway_x_m: number;
  goal_width_m: number;
  goal_centre_y_m: number;
}

export interface TeamInfo {
  name: string;
  kit: "red" | "blue" | null;
  kit_confidence: number | null;
}

/** Which identities a bundle's keys are (export_match_bundle.identity_of). */
export interface MatchIdentity {
  /** changes with every run of the match: a key claimed in another run means someone else now */
  run: string;
  /** players the run named after their own tags (tag store id -> key) */
  tagged: Record<string, string>;
  /** the moments players tag themselves in, when the bundle has them */
  tag_moments: string | null;
}

export type PossessionCall = TeamId | "even";

export interface TeamPossession {
  status: Status;
  call: PossessionCall | null;
  share: Record<TeamId, number> | null;
  /** The same call 5 minutes at a time; null where the ball was barely held (a break). */
  segments?: { start_s: number; end_s: number; call: PossessionCall | null }[];
}

/** One team ball stat as the report shows it: exact counts, for the app to round and word by its status. */
export interface TeamBallStat {
  status: Status;
  reason_codes: string[];
  teams: Record<TeamId, number>;
}

export interface MatchBundle {
  schema: string;
  generated_at_utc: string;
  source: {
    run: string;
    metrics: string;
    report_schema: string;
    gate_policy: string;
    preview_assumptions: { code: string; text: string }[];
  };
  match: {
    id: string;
    title: string;
    venue: string;
    occasion: string;
    month: string;
    format: string;
    duration_s: number;
    is_partial: boolean;
    sample_hz: number;
    field: Field;
    orientation: string;
  };
  trust: {
    overall: Status;
    eligibility: Record<string, { status: Status; explanation: string }>;
    ball_coverage_pct: number;
    visibility: string;
    coverage_gates_pct: Record<string, number>;
    players_held_for_review: number;
  };
  teams: Record<TeamId, TeamInfo>;
  /** Team possession as the report shows it: who had more of the ball, and the shares only when they passed their
   * own check. Absent in bundles from before post_game_report 0.6.0, null when withheld. */
  possession?: TeamPossession | null;
  /** Each team's touches (passes and tackles later) where the report shows them (post_game_report 0.9.0). Absent in
   * older bundles; null, or without a stat, when the report withholds it. */
  team_ball?: { touches?: TeamBallStat; passing?: TeamBallStat; tackles?: TeamBallStat } | null;
  players: PlayerReport[];
  /** absent in bundles exported before tags */
  identity?: MatchIdentity;
  claim: {
    image: string;
    camera: string;
    t: number;
    width: number;
    height: number;
    people: ClaimPerson[];
  };
}

export interface TracksDoc {
  sample_hz: number;
  unit: "dm";
  entities: { key: string; role: Role; team: TeamId | null; track: ([number, number] | null)[] }[];
  ball: ([number, number, number] | null)[];
}

/** Decoded track: metres, NaN where the cameras did not see the player. */
export interface Track {
  key: string;
  role: Role;
  team: TeamId | null;
  x: Float32Array;
  y: Float32Array;
}

export interface Ball {
  x: Float32Array;
  y: Float32Array;
  measured: Uint8Array;
}

export interface MatchData {
  bundle: MatchBundle;
  tracks: Track[];
  byKey: Map<string, Track>;
  ball: Ball;
  hz: number;
  n: number;
  base: string;
}
