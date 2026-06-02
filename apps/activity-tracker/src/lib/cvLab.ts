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
  lastSideZone: 'left' | 'right' | null;
  repCount: number;
  lastRepAtMs: number;
  lastDirection: ShuffleDirection;
}

export const DEFAULT_ZONE_THRESHOLDS: ZoneThresholds = {
  leftMax: 0.36,
  centerMin: 0.46,
  centerMax: 0.54,
  rightMin: 0.64,
};

export const ZONE_DWELL_MS = 120;
export const REP_COOLDOWN_MS = 450;
export const LOWER_BODY_VISIBILITY_THRESHOLD = 0.65;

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
    lastSideZone: null,
    repCount: 0,
    lastRepAtMs: 0,
    lastDirection: null,
  };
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

  if (lockedZone !== 'left' && lockedZone !== 'right') {
    return {
      ...current,
      candidateZone: nextCandidateZone,
      candidateSinceMs: nextCandidateSince,
      lockedZone,
    };
  }

  const changedSides = current.lastSideZone !== null && current.lastSideZone !== lockedZone;
  const cooldownElapsed = nowMs - current.lastRepAtMs >= REP_COOLDOWN_MS;

  if (changedSides && cooldownElapsed) {
    return {
      candidateZone: nextCandidateZone,
      candidateSinceMs: nextCandidateSince,
      lockedZone,
      lastSideZone: lockedZone,
      repCount: current.repCount + 1,
      lastRepAtMs: nowMs,
      lastDirection: current.lastSideZone === 'left' ? 'left-to-right' : 'right-to-left',
    };
  }

  return {
    candidateZone: nextCandidateZone,
    candidateSinceMs: nextCandidateSince,
    lockedZone,
    lastSideZone: lockedZone,
    repCount: current.repCount,
    lastRepAtMs: current.lastRepAtMs,
    lastDirection: current.lastDirection,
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

export function getGuidanceText(quality: PoseQualityState, zone: ShuffleZone) {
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
    return 'Shuffle back to the left cone.';
  }
  if (zone === 'center') {
    return 'Explode toward either cone to start a rep.';
  }
  return 'Stay low and keep moving sideways.';
}
