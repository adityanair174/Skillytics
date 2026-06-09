export interface PosePoint {
  x: number;
  y: number;
  visibility?: number;
}

export interface PoseSnapshot {
  leftShoulder?: PosePoint;
  rightShoulder?: PosePoint;
  leftHip?: PosePoint;
  rightHip?: PosePoint;
  leftKnee?: PosePoint;
  rightKnee?: PosePoint;
  leftAnkle?: PosePoint;
  rightAnkle?: PosePoint;
}

export type PoseQualityState = 'good' | 'fair' | 'low' | 'missing';
export type ShuffleZone = 'left' | 'right' | 'center' | 'transition' | 'unknown';
export type ShuffleDirection = 'left-to-right' | 'right-to-left' | null;
export type ComboFeedback = 'Clean' | 'Sharp' | 'Strong run';
export type ShuffleTrackerMode = 'seeking-target' | 'waiting-center' | 'cooldown';
export type ShuffleBlockedReason =
  | 'not-in-target'
  | 'reset-needed'
  | 'cooldown'
  | 'tracking-lost'
  | 'lower-body-missing';

export interface ShuffleScoreDecision {
  blockedReason: ShuffleBlockedReason | null;
  canTrack: boolean;
  canScore: boolean;
}

export interface PoseAssessment {
  confidence: number;
  bodyCenterX: number | null;
  stanceWidth: number;
  quality: PoseQualityState;
  poseDetected: boolean;
  hipsVisible: boolean;
  kneesVisible: boolean;
  anklesVisible: boolean;
  lowerBodyVisible: boolean;
}

export interface DrillReadyState {
  inFrame: boolean;
  inStartZone: boolean;
  stanceReady: boolean;
  poseReady: boolean;
  ready: boolean;
}

export interface SetupChecklistState {
  cameraReady: boolean;
  fullLowerBodyVisible: boolean;
  playerCentered: boolean;
  stanceWideEnough: boolean;
  orientationReady: boolean;
  ready: boolean;
  progressCount: number;
  totalCount: number;
  primaryInstruction: string;
  instructionHint: string;
}

export interface ZoneThresholds {
  leftMax: number;
  centerMin: number;
  centerMax: number;
  rightMin: number;
}

export interface ShuffleTrackerState {
  candidateZone: ShuffleZone;
  candidateSinceMs: number;
  lockedZone: ShuffleZone;
  targetZone: 'left' | 'right';
  trackerState: ShuffleTrackerMode;
  lastSideZone: 'left' | 'right' | null;
  repCount: number;
  lastRepAtMs: number;
  lastCenterResetAtMs: number;
  lastDirection: ShuffleDirection;
  repArmed: boolean;
  comboStreak: number;
  bestCombo: number;
  score: number;
  lastFeedback: ComboFeedback | null;
}

export const DEFAULT_ZONE_THRESHOLDS: ZoneThresholds = {
  leftMax: 0.3,
  centerMin: 0.46,
  centerMax: 0.54,
  rightMin: 0.7,
};

export const ZONE_DWELL_MS = 120;
export const REP_COOLDOWN_MS = 800;
export const LOWER_BODY_VISIBILITY_THRESHOLD = 0.65;
export const READY_STANCE_WIDTH_MIN = 0.14;
export const READY_CONFIDENCE_MIN = 0.58;
export const COMBO_WINDOW_MS = 2600;

function clamp01(value: number) {
  return Math.max(0, Math.min(1, value));
}

function average(values: number[]) {
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

function getVisibilityScore(point?: PosePoint) {
  return typeof point?.visibility === 'number' ? clamp01(point.visibility) : 0;
}

function arePointsConfident(points: Array<PosePoint | undefined>, minimumVisibility = LOWER_BODY_VISIBILITY_THRESHOLD) {
  return points.length > 0 && points.every((point) => getVisibilityScore(point) >= minimumVisibility);
}

export function createInitialShuffleTracker(): ShuffleTrackerState {
  return {
    candidateZone: 'unknown',
    candidateSinceMs: 0,
    lockedZone: 'unknown',
    targetZone: 'right',
    trackerState: 'seeking-target',
    lastSideZone: null,
    repCount: 0,
    lastRepAtMs: 0,
    lastCenterResetAtMs: 0,
    lastDirection: null,
    repArmed: false,
    comboStreak: 0,
    bestCombo: 0,
    score: 0,
    lastFeedback: null,
  };
}

export function primeShuffleTrackerForRun(nowMs: number): ShuffleTrackerState {
  return {
    ...createInitialShuffleTracker(),
    candidateZone: 'center',
    candidateSinceMs: nowMs,
    lockedZone: 'center',
    lastCenterResetAtMs: nowMs,
    repArmed: true,
  };
}

function getOppositeTarget(targetZone: 'left' | 'right'): 'left' | 'right' {
  return targetZone === 'left' ? 'right' : 'left';
}

export function assessPose(snapshot: PoseSnapshot): PoseAssessment {
  const hipPoints = [snapshot.leftHip, snapshot.rightHip];
  const kneePoints = [snapshot.leftKnee, snapshot.rightKnee];
  const anklePoints = [snapshot.leftAnkle, snapshot.rightAnkle];
  const confidencePoints = [
    snapshot.leftHip,
    snapshot.rightHip,
    snapshot.leftKnee,
    snapshot.rightKnee,
    snapshot.leftAnkle,
    snapshot.rightAnkle,
  ].filter(Boolean) as PosePoint[];

  const hipsVisible = hipPoints.every(Boolean) && arePointsConfident(hipPoints);
  const kneesVisible = kneePoints.every(Boolean) && arePointsConfident(kneePoints);
  const anklesVisible = anklePoints.every(Boolean) && arePointsConfident(anklePoints);
  const lowerBodyVisible = hipsVisible && kneesVisible && anklesVisible;

  if (!lowerBodyVisible || confidencePoints.length < 4) {
    return {
      confidence: 0,
      bodyCenterX: null,
      stanceWidth: 0,
      quality: 'missing',
      poseDetected: false,
      hipsVisible,
      kneesVisible,
      anklesVisible,
      lowerBodyVisible,
    };
  }

  const confidentHipPoints = hipPoints as PosePoint[];
  const confidentAnklePoints = anklePoints as PosePoint[];
  const hipCenterX = average([confidentHipPoints[0]!.x, confidentHipPoints[1]!.x]);
  const ankleCenterX = average([confidentAnklePoints[0]!.x, confidentAnklePoints[1]!.x]);
  const bodyCenterX = clamp01((hipCenterX * 0.75) + (ankleCenterX * 0.25));
  const stanceWidth = Math.abs(confidentAnklePoints[0].x - confidentAnklePoints[1].x);
  const confidence = average(confidencePoints.map((point) => getVisibilityScore(point)));

  let quality: PoseQualityState = 'low';
  if (confidence >= 0.72 && stanceWidth >= 0.04) {
    quality = 'good';
  } else if (confidence >= 0.5) {
    quality = 'fair';
  }

  return {
    confidence,
    bodyCenterX,
    stanceWidth,
    quality,
    poseDetected: true,
    hipsVisible,
    kneesVisible,
    anklesVisible,
    lowerBodyVisible,
  };
}

export function getShuffleZone(
  bodyCenterX: number | null,
  thresholds: ZoneThresholds = DEFAULT_ZONE_THRESHOLDS,
): ShuffleZone {
  if (bodyCenterX === null || Number.isNaN(bodyCenterX)) {
    return 'unknown';
  }
  if (bodyCenterX <= thresholds.leftMax) {
    return 'left';
  }
  if (bodyCenterX >= thresholds.rightMin) {
    return 'right';
  }
  if (bodyCenterX >= thresholds.centerMin && bodyCenterX <= thresholds.centerMax) {
    return 'center';
  }
  return 'transition';
}

export function mapNormalizedXForMirror(value: number | null, mirrorEnabled: boolean): number | null {
  if (value === null || Number.isNaN(value)) {
    return null;
  }

  return mirrorEnabled ? clamp01(1 - value) : clamp01(value);
}

export function assessDrillReadyState(assessment: PoseAssessment, zone: ShuffleZone): DrillReadyState {
  const inFrame = assessment.poseDetected && assessment.lowerBodyVisible;
  const inStartZone = zone === 'center';
  const stanceReady = assessment.stanceWidth >= READY_STANCE_WIDTH_MIN;
  const poseReady = assessment.lowerBodyVisible && assessment.confidence >= READY_CONFIDENCE_MIN && assessment.quality !== 'low';

  return {
    inFrame,
    inStartZone,
    stanceReady,
    poseReady,
    ready: inFrame && inStartZone && stanceReady && poseReady,
  };
}

export function getComboFeedback(comboStreak: number): ComboFeedback {
  if (comboStreak >= 4) {
    return 'Strong run';
  }
  if (comboStreak >= 2) {
    return 'Sharp';
  }
  return 'Clean';
}

export function getSetupChecklistState(params: {
  cameraReady: boolean;
  isLandscapeViewport: boolean;
  readyState: DrillReadyState;
}): SetupChecklistState {
  const { cameraReady, isLandscapeViewport, readyState } = params;
  const fullLowerBodyVisible = readyState.inFrame && readyState.poseReady;
  const playerCentered = readyState.inStartZone;
  const stanceWideEnough = readyState.stanceReady;
  const orientationReady = isLandscapeViewport;
  const progressCount = [cameraReady, fullLowerBodyVisible, playerCentered, stanceWideEnough, orientationReady].filter(Boolean).length;
  const totalCount = 5;
  const ready = progressCount === totalCount;

  if (!orientationReady) {
    return {
      cameraReady,
      fullLowerBodyVisible,
      playerCentered,
      stanceWideEnough,
      orientationReady,
      ready,
      progressCount,
      totalCount,
      primaryInstruction: 'Rotate phone / turn off orientation lock',
      instructionHint: 'Turn your phone sideways before the countdown so the lane and your movement both fit cleanly.',
    };
  }

  if (!fullLowerBodyVisible) {
    return {
      cameraReady,
      fullLowerBodyVisible,
      playerCentered,
      stanceWideEnough,
      orientationReady,
      ready,
      progressCount,
      totalCount,
      primaryInstruction: 'Step back',
      instructionHint: 'Keep your full lower body visible with space to move left and right.',
    };
  }

  if (!playerCentered) {
    return {
      cameraReady,
      fullLowerBodyVisible,
      playerCentered,
      stanceWideEnough,
      orientationReady,
      ready,
      progressCount,
      totalCount,
      primaryInstruction: 'Move to center',
      instructionHint: 'Start from the center reset zone so the first rep is believable.',
    };
  }

  if (!stanceWideEnough) {
    return {
      cameraReady,
      fullLowerBodyVisible,
      playerCentered,
      stanceWideEnough,
      orientationReady,
      ready,
      progressCount,
      totalCount,
      primaryInstruction: 'Widen stance',
      instructionHint: 'Open your base before you start so the app can trust your setup.',
    };
  }

  return {
    cameraReady,
    fullLowerBodyVisible,
    playerCentered,
    stanceWideEnough,
    orientationReady,
    ready,
    progressCount,
    totalCount,
    primaryInstruction: 'Ready to start',
    instructionHint: 'Camera, framing, stance, and orientation are locked in.',
  };
}

function getRepScore(comboStreak: number) {
  return 100 + (Math.max(1, comboStreak) - 1) * 25;
}

export function getShuffleScoreDecision(params: {
  tracker: ShuffleTrackerState;
  assessment: PoseAssessment;
  observedZone: ShuffleZone;
  nowMs: number;
}): ShuffleScoreDecision {
  const { tracker, assessment, observedZone, nowMs } = params;

  if (!assessment.lowerBodyVisible) {
    return {
      blockedReason: 'lower-body-missing',
      canTrack: false,
      canScore: false,
    };
  }

  if (!assessment.poseDetected || assessment.bodyCenterX === null || observedZone === 'unknown') {
    return {
      blockedReason: 'tracking-lost',
      canTrack: false,
      canScore: false,
    };
  }

  if (assessment.quality === 'low' || assessment.confidence < READY_CONFIDENCE_MIN) {
    return {
      blockedReason: 'tracking-lost',
      canTrack: false,
      canScore: false,
    };
  }

  if (tracker.trackerState === 'waiting-center') {
    return {
      blockedReason: observedZone === 'center' ? null : 'reset-needed',
      canTrack: true,
      canScore: false,
    };
  }

  if (tracker.trackerState === 'cooldown') {
    return {
      blockedReason: nowMs - tracker.lastRepAtMs >= REP_COOLDOWN_MS && observedZone === 'center' ? null : 'cooldown',
      canTrack: true,
      canScore: false,
    };
  }

  if (tracker.targetZone !== observedZone) {
    return {
      blockedReason: 'not-in-target',
      canTrack: true,
      canScore: false,
    };
  }

  return {
    blockedReason: null,
    canTrack: true,
    canScore: true,
  };
}

export function updateShuffleTracker(
  current: ShuffleTrackerState,
  observedZone: ShuffleZone,
  nowMs: number,
): ShuffleTrackerState {
  const nextCandidateZone = observedZone;
  const nextCandidateSince = observedZone === current.candidateZone ? current.candidateSinceMs : nowMs;

  if (observedZone === 'unknown') {
    return {
      ...current,
      candidateZone: nextCandidateZone,
      candidateSinceMs: nextCandidateSince,
    };
  }

  if (observedZone === current.lockedZone) {
    if (observedZone === 'center' && current.trackerState === 'cooldown') {
      const cooldownElapsed = nowMs - current.lastRepAtMs >= REP_COOLDOWN_MS;
      if (cooldownElapsed) {
        return {
          ...current,
          candidateZone: nextCandidateZone,
          candidateSinceMs: nextCandidateSince,
          trackerState: 'seeking-target',
          repArmed: true,
        };
      }
    }

    return {
      ...current,
      candidateZone: nextCandidateZone,
      candidateSinceMs: nextCandidateSince,
    };
  }

  if (nowMs - nextCandidateSince < ZONE_DWELL_MS) {
    return {
      ...current,
      candidateZone: nextCandidateZone,
      candidateSinceMs: nextCandidateSince,
    };
  }

  const lockedZone = observedZone;

  if (lockedZone === 'center') {
    if (current.trackerState === 'waiting-center') {
      return {
        ...current,
        candidateZone: nextCandidateZone,
        candidateSinceMs: nextCandidateSince,
        lockedZone,
        targetZone: getOppositeTarget(current.targetZone),
        trackerState: 'cooldown',
        lastCenterResetAtMs: nowMs,
        repArmed: false,
      };
    }

    if (current.trackerState === 'cooldown') {
      const cooldownElapsed = nowMs - current.lastRepAtMs >= REP_COOLDOWN_MS;
      return {
        ...current,
        candidateZone: nextCandidateZone,
        candidateSinceMs: nextCandidateSince,
        lockedZone,
        trackerState: cooldownElapsed ? 'seeking-target' : 'cooldown',
        repArmed: cooldownElapsed,
      };
    }

    return {
      ...current,
      candidateZone: nextCandidateZone,
      candidateSinceMs: nextCandidateSince,
      lockedZone,
      repArmed: true,
    };
  }

  if (lockedZone !== 'left' && lockedZone !== 'right') {
    return {
      ...current,
      candidateZone: nextCandidateZone,
      candidateSinceMs: nextCandidateSince,
      lockedZone,
    };
  }

  if (current.trackerState === 'cooldown') {
    return {
      ...current,
      candidateZone: nextCandidateZone,
      candidateSinceMs: nextCandidateSince,
      lockedZone,
      lastSideZone: lockedZone,
    };
  }

  if (current.trackerState === 'seeking-target' && lockedZone === current.targetZone && current.repArmed) {
    const nextComboStreak = current.lastRepAtMs > 0 && nowMs - current.lastRepAtMs <= COMBO_WINDOW_MS
      ? current.comboStreak + 1
      : 1;
    const lastDirection: ShuffleDirection = lockedZone === 'right' ? 'left-to-right' : 'right-to-left';

    return {
      ...current,
      candidateZone: nextCandidateZone,
      candidateSinceMs: nextCandidateSince,
      lockedZone,
      lastSideZone: lockedZone,
      repCount: current.repCount + 1,
      lastRepAtMs: nowMs,
      lastDirection,
      repArmed: false,
      trackerState: 'waiting-center',
      comboStreak: nextComboStreak,
      bestCombo: Math.max(current.bestCombo, nextComboStreak),
      score: current.score + getRepScore(nextComboStreak),
      lastFeedback: getComboFeedback(nextComboStreak),
    };
  }

  return {
    ...current,
    candidateZone: nextCandidateZone,
    candidateSinceMs: nextCandidateSince,
    lockedZone,
    lastSideZone: lockedZone,
  };
}

export function getQualityLabel(quality: PoseQualityState) {
  switch (quality) {
    case 'good':
      return 'Locked in';
    case 'fair':
      return 'Usable';
    case 'low':
      return 'Low confidence';
    case 'missing':
    default:
      return 'Find your frame';
  }
}

export function getGuidanceText(quality: PoseQualityState, zone: ShuffleZone, readyState?: DrillReadyState) {
  if (readyState && !readyState.inFrame) {
    return 'Step back — show hips, knees and ankles.';
  }
  if (readyState && !readyState.inStartZone) {
    return 'Move into the center start zone.';
  }
  if (readyState && !readyState.stanceReady) {
    return 'Set a wider stance before you go.';
  }
  if (readyState && !readyState.poseReady) {
    return 'Hold still for a clean ready lock.';
  }
  if (quality === 'missing') {
    return 'Step back — show hips, knees and ankles.';
  }
  if (quality === 'low') {
    return 'Improve lighting and keep your hips, knees, and ankles clearly in frame.';
  }
  if (zone === 'left') {
    return 'Drive across to the right cone.';
  }
  if (zone === 'right') {
    return 'Drive across to the left cone.';
  }
  if (zone === 'center') {
    return 'Stay light and be ready to break either way.';
  }
  return 'Return to center and stay sharp.';
}

export function getDrillSummaryLine(reps: number, bestCombo: number, isNewPersonalBest: boolean) {
  if (isNewPersonalBest) {
    return 'New mark set. Sharp feet and stronger engine work.';
  }
  if (bestCombo >= 4) {
    return 'Sharp feet. Strong engine work.';
  }
  if (reps >= 6) {
    return 'You stayed active across the lane.';
  }
  return 'Clean movement under fatigue.';
}
