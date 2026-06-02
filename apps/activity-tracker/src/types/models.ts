export type Position = 'Forward' | 'Midfielder' | 'Defender' | 'Goalkeeper';
export type DominantFoot = 'Right' | 'Left' | 'Both';
export type TrainingGoal = 'Finishing' | 'Ball Control' | 'Fitness' | 'Defending';
export type SkillLevel = 'Beginner' | 'Intermediate' | 'Competitive';

export type AttributeKey =
  | 'pace'
  | 'stamina'
  | 'agility'
  | 'strength'
  | 'ballControl'
  | 'weakFoot'
  | 'reaction';

export type AttributeMap = Record<AttributeKey, number>;
export type AttributeDelta = Partial<Record<AttributeKey, number>>;

export interface PlayerProfile {
  id: string;
  name: string;
  position: Position;
  dominantFoot: DominantFoot;
  trainingGoal: TrainingGoal;
  skillLevel: SkillLevel;
  createdAt: string;
}

export interface DrillDefinition {
  id: string;
  name: string;
  trainingGoal: TrainingGoal;
  durationSeconds: number;
  instructions: string[];
  xpReward: number;
  attributeGains: AttributeDelta;
  equipmentNeeded?: string[];
  rewardLabel: string;
}

export interface MissionDefinition {
  id: string;
  trainingGoal: TrainingGoal;
  title: string;
  headline: string;
  drillIds: [string, string, string];
}

export interface SessionRecord {
  id: string;
  missionId: string;
  dateLocal: string;
  completedDrillIds: string[];
  earnedXp: number;
  earnedRewards: string[];
  attributeDelta: AttributeDelta;
  startedAt: string;
  completedAt: string;
}

export interface ProgressState {
  totalXp: number;
  level: number;
  currentStreak: number;
  lastCompletedSessionDate: string | null;
  sessionsCompletedCount: number;
}

export interface RewardRecord {
  id: string;
  drillId: string;
  sessionId: string;
  label: string;
  awardedAt: string;
}

export interface CvDrillPersonalBest {
  drillId: string;
  reps: number;
  score: number;
  bestCombo: number;
  updatedAt: string;
}

export interface PersistedAppState {
  profile: PlayerProfile | null;
  attributes: AttributeMap | null;
  progress: ProgressState;
  sessions: SessionRecord[];
  rewards: RewardRecord[];
}

export interface ActiveMissionState {
  id: string;
  missionId: string;
  startedAt: string;
  dateLocal: string;
  currentDrillIndex: number;
  completedDrillIds: string[];
  earnedXp: number;
  earnedRewards: string[];
  attributeDelta: AttributeDelta;
  timerStatus: 'idle' | 'running' | 'paused';
  remainingSeconds: number;
}

export interface SessionCommitPayload {
  missionId: string;
  startedAt: string;
  completedAt: string;
  completedDrillIds: string[];
  earnedXp: number;
  earnedRewards: string[];
  attributeDelta: AttributeDelta;
  dateLocal: string;
}

export interface SessionCommitResult {
  session: SessionRecord;
  progress: ProgressState;
  attributes: AttributeMap;
  rewards: RewardRecord[];
  streakIncremented: boolean;
  streakReset: boolean;
}
