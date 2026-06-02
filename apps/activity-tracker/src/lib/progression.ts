import { BASE_LEVEL_THRESHOLDS, LEVEL_STEP_AFTER_SIX } from '../constants/options';
import { DRILLS_BY_ID } from '../data/drills';
import type {
  AttributeDelta,
  AttributeKey,
  AttributeMap,
  DrillDefinition,
  ProgressState,
  RewardRecord,
  SessionRecord,
  SkillLevel,
} from '../types/models';

const ATTRIBUTE_KEYS: AttributeKey[] = ['pace', 'stamina', 'agility', 'strength', 'ballControl', 'weakFoot', 'reaction'];

const SKILL_BASELINES: Record<SkillLevel, number> = {
  Beginner: 45,
  Intermediate: 60,
  Competitive: 70,
};

export function getTodayLocalKey(date = new Date()): string {
  const year = date.getFullYear();
  const month = `${date.getMonth() + 1}`.padStart(2, '0');
  const day = `${date.getDate()}`.padStart(2, '0');
  return `${year}-${month}-${day}`;
}

export function createInitialAttributes(skillLevel: SkillLevel): AttributeMap {
  const baseline = SKILL_BASELINES[skillLevel];
  return ATTRIBUTE_KEYS.reduce((acc, key) => {
    acc[key] = baseline;
    return acc;
  }, {} as AttributeMap);
}

export function clampAttributeValue(value: number): number {
  return Math.max(0, Math.min(99, value));
}

export function applyAttributeGains(attributes: AttributeMap, gains: AttributeDelta): AttributeMap {
  return ATTRIBUTE_KEYS.reduce((acc, key) => {
    acc[key] = clampAttributeValue(attributes[key] + (gains[key] ?? 0));
    return acc;
  }, {} as AttributeMap);
}

export function mergeAttributeDeltas(...deltas: AttributeDelta[]): AttributeDelta {
  return deltas.reduce<AttributeDelta>((acc, delta) => {
    ATTRIBUTE_KEYS.forEach((key) => {
      const nextValue = (acc[key] ?? 0) + (delta[key] ?? 0);
      if (nextValue > 0) {
        acc[key] = nextValue;
      }
    });
    return acc;
  }, {});
}

export function getLevelFromXp(totalXp: number): number {
  if (totalXp < BASE_LEVEL_THRESHOLDS[BASE_LEVEL_THRESHOLDS.length - 1]) {
    for (let index = BASE_LEVEL_THRESHOLDS.length - 1; index >= 0; index -= 1) {
      if (totalXp >= BASE_LEVEL_THRESHOLDS[index]) {
        return index + 1;
      }
    }
  }

  const overflowXp = totalXp - BASE_LEVEL_THRESHOLDS[BASE_LEVEL_THRESHOLDS.length - 1];
  return 6 + Math.floor(overflowXp / LEVEL_STEP_AFTER_SIX);
}

export function getNextLevelXp(totalXp: number): number {
  const level = getLevelFromXp(totalXp);
  if (level < BASE_LEVEL_THRESHOLDS.length) {
    return BASE_LEVEL_THRESHOLDS[level];
  }
  return 1000 + (level - 5) * LEVEL_STEP_AFTER_SIX;
}

function parseLocalDateKey(dateKey: string): number {
  const [year, month, day] = dateKey.split('-').map(Number);
  return Date.UTC(year, month - 1, day);
}

export function calculateUpdatedStreak(lastCompletedSessionDate: string | null, completionDate: string, currentStreak: number) {
  if (!lastCompletedSessionDate) {
    return {
      currentStreak: 1,
      lastCompletedSessionDate: completionDate,
      incremented: true,
      reset: false,
    };
  }

  const diffDays = Math.round((parseLocalDateKey(completionDate) - parseLocalDateKey(lastCompletedSessionDate)) / 86400000);

  if (diffDays <= 0) {
    return {
      currentStreak,
      lastCompletedSessionDate,
      incremented: false,
      reset: false,
    };
  }

  if (diffDays === 1) {
    return {
      currentStreak: currentStreak + 1,
      lastCompletedSessionDate: completionDate,
      incremented: true,
      reset: false,
    };
  }

  return {
    currentStreak: 1,
    lastCompletedSessionDate: completionDate,
    incremented: true,
    reset: true,
  };
}

export function createInitialProgress(): ProgressState {
  return {
    totalXp: 0,
    level: 1,
    currentStreak: 0,
    lastCompletedSessionDate: null,
    sessionsCompletedCount: 0,
  };
}

export function buildRewards(drillIds: string[], sessionId: string, awardedAt: string): RewardRecord[] {
  return drillIds.map((drillId, index) => ({
    id: `${sessionId}-${index + 1}`,
    drillId,
    sessionId,
    label: DRILLS_BY_ID[drillId].rewardLabel,
    awardedAt,
  }));
}

export function getMissionDrills(drillIds: string[]): DrillDefinition[] {
  return drillIds.map((drillId) => DRILLS_BY_ID[drillId]);
}

export function createSessionRecord(params: {
  sessionId: string;
  missionId: string;
  dateLocal: string;
  completedDrillIds: string[];
  earnedXp: number;
  earnedRewards: string[];
  attributeDelta: AttributeDelta;
  startedAt: string;
  completedAt: string;
}): SessionRecord {
  return {
    id: params.sessionId,
    missionId: params.missionId,
    dateLocal: params.dateLocal,
    completedDrillIds: params.completedDrillIds,
    earnedXp: params.earnedXp,
    earnedRewards: params.earnedRewards,
    attributeDelta: params.attributeDelta,
    startedAt: params.startedAt,
    completedAt: params.completedAt,
  };
}
