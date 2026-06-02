import type { AttributeKey, DominantFoot, Position, SkillLevel, TrainingGoal } from '../types/models';

export const POSITIONS: Position[] = ['Forward', 'Midfielder', 'Defender', 'Goalkeeper'];
export const DOMINANT_FEET: DominantFoot[] = ['Right', 'Left', 'Both'];
export const TRAINING_GOALS: TrainingGoal[] = ['Finishing', 'Ball Control', 'Fitness', 'Defending'];
export const SKILL_LEVELS: SkillLevel[] = ['Beginner', 'Intermediate', 'Competitive'];

export const ATTRIBUTE_LABELS: Record<AttributeKey, string> = {
  pace: 'Pace',
  stamina: 'Stamina',
  agility: 'Agility',
  strength: 'Strength',
  ballControl: 'Ball Control',
  weakFoot: 'Weak Foot',
  reaction: 'Reaction',
};

export const BASE_LEVEL_THRESHOLDS = [0, 100, 250, 450, 700, 1000] as const;
export const LEVEL_STEP_AFTER_SIX = 350;
