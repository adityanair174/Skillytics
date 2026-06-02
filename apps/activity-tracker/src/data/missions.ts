import type { MissionDefinition, TrainingGoal } from '../types/models';

export const MISSIONS: Record<TrainingGoal, MissionDefinition> = {
  Finishing: {
    id: 'mission-finishing',
    trainingGoal: 'Finishing',
    title: 'Today\'s Finishing Mission',
    headline: 'Sharpen your finishing under pressure with fast reps and weak-foot work.',
    drillIds: ['finish-first-touch', 'finish-one-v-one', 'finish-weak-foot'],
  },
  'Ball Control': {
    id: 'mission-ball-control',
    trainingGoal: 'Ball Control',
    title: 'Today\'s Ball Control Mission',
    headline: 'Own every first touch and stay clean in tight spaces.',
    drillIds: ['control-tight-box', 'control-gates', 'control-wall-scan'],
  },
  Fitness: {
    id: 'mission-fitness',
    trainingGoal: 'Fitness',
    title: 'Today\'s Fitness Mission',
    headline: 'Build football conditioning with repeatable high-intensity work.',
    drillIds: ['fitness-shuttle', 'fitness-ladder', 'fitness-press'],
  },
  Defending: {
    id: 'mission-defending',
    trainingGoal: 'Defending',
    title: 'Today\'s Defending Mission',
    headline: 'Stay compact, win duels, and react first in defensive actions.',
    drillIds: ['defend-jockey', 'defend-intercept', 'defend-duel'],
  },
};
