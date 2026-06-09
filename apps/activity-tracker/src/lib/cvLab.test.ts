import { describe, expect, it } from 'vitest';
import {
  assessDrillReadyState,
  assessPose,
  createInitialShuffleTracker,
  getComboFeedback,
  getDrillSummaryLine,
  getGuidanceText,
  getSetupChecklistState,
  getShuffleScoreDecision,
  getShuffleZone,
  mapNormalizedXForMirror,
  primeShuffleTrackerForRun,
  type ShuffleTrackerState,
  updateShuffleTracker,
} from './cvLab';

function dwell(tracker: ShuffleTrackerState, zone: 'left' | 'right' | 'center', startAtMs: number) {
  let next = updateShuffleTracker(tracker, zone, startAtMs);
  next = updateShuffleTracker(next, zone, startAtMs + 160);
  return next;
}

describe('assessPose', () => {
  it('returns a usable body center and good quality for visible landmarks', () => {
    const assessment = assessPose({
      leftHip: { x: 0.44, y: 0.5, visibility: 0.92 },
      rightHip: { x: 0.56, y: 0.5, visibility: 0.9 },
      leftKnee: { x: 0.43, y: 0.7, visibility: 0.89 },
      rightKnee: { x: 0.57, y: 0.7, visibility: 0.87 },
      leftAnkle: { x: 0.4, y: 0.9, visibility: 0.85 },
      rightAnkle: { x: 0.6, y: 0.9, visibility: 0.84 },
    });

    expect(assessment.quality).toBe('good');
    expect(assessment.poseDetected).toBe(true);
    expect(assessment.lowerBodyVisible).toBe(true);
    expect(assessment.bodyCenterX).toBeCloseTo(0.5, 2);
    expect(assessment.stanceWidth).toBeCloseTo(0.2, 2);
  });

  it('returns missing quality when required lower-body landmarks are absent', () => {
    const assessment = assessPose({
      leftHip: { x: 0.44, y: 0.5, visibility: 0.92 },
      rightHip: { x: 0.56, y: 0.5, visibility: 0.9 },
      leftKnee: { x: 0.43, y: 0.7, visibility: 0.8 },
      rightKnee: { x: 0.57, y: 0.7, visibility: 0.82 },
    });

    expect(assessment.quality).toBe('missing');
    expect(assessment.anklesVisible).toBe(false);
    expect(assessment.bodyCenterX).toBeNull();
  });

  it('keeps lower body missing when lower landmarks are present but not confident', () => {
    const assessment = assessPose({
      leftHip: { x: 0.44, y: 0.5, visibility: 0.91 },
      rightHip: { x: 0.56, y: 0.5, visibility: 0.9 },
      leftKnee: { x: 0.43, y: 0.7, visibility: 0.86 },
      rightKnee: { x: 0.57, y: 0.7, visibility: 0.82 },
      leftAnkle: { x: 0.4, y: 0.9, visibility: 0.84 },
      rightAnkle: { x: 0.6, y: 0.9, visibility: 0.41 },
    });

    expect(assessment.quality).toBe('missing');
    expect(assessment.poseDetected).toBe(false);
    expect(assessment.anklesVisible).toBe(false);
    expect(assessment.lowerBodyVisible).toBe(false);
  });
});

describe('getGuidanceText', () => {
  it('uses the explicit step-back readiness cue when lower body is missing', () => {
    expect(getGuidanceText('missing', 'unknown')).toBe('Step back — show hips, knees and ankles.');
  });
});

describe('getShuffleZone', () => {
  it('maps normalized body centers into left, center, transition, and right zones', () => {
    expect(getShuffleZone(0.2)).toBe('left');
    expect(getShuffleZone(0.5)).toBe('center');
    expect(getShuffleZone(0.59)).toBe('transition');
    expect(getShuffleZone(0.78)).toBe('right');
  });

  it('maps mirrored front-camera coordinates into screen-left and screen-right zones', () => {
    expect(mapNormalizedXForMirror(0.2, false)).toBeCloseTo(0.2, 5);
    expect(mapNormalizedXForMirror(0.2, true)).toBeCloseTo(0.8, 5);
    expect(mapNormalizedXForMirror(0.8, true)).toBeCloseTo(0.2, 5);
    expect(getShuffleZone(mapNormalizedXForMirror(0.2, true))).toBe('right');
    expect(getShuffleZone(mapNormalizedXForMirror(0.8, true))).toBe('left');
  });

  it('matches mirrored zone checks to raw landmark coordinates from the front camera', () => {
    expect(getShuffleZone(mapNormalizedXForMirror(0.75, true))).toBe('left');
    expect(getShuffleZone(mapNormalizedXForMirror(0.25, true))).toBe('right');
  });
});

describe('assessDrillReadyState', () => {
  it('requires frame, center zone, stance, and pose confidence before ready', () => {
    const assessment = assessPose({
      leftHip: { x: 0.44, y: 0.5, visibility: 0.92 },
      rightHip: { x: 0.56, y: 0.5, visibility: 0.9 },
      leftKnee: { x: 0.43, y: 0.7, visibility: 0.89 },
      rightKnee: { x: 0.57, y: 0.7, visibility: 0.87 },
      leftAnkle: { x: 0.42, y: 0.9, visibility: 0.85 },
      rightAnkle: { x: 0.58, y: 0.9, visibility: 0.84 },
    });

    expect(assessDrillReadyState(assessment, 'center')).toMatchObject({
      inFrame: true,
      inStartZone: true,
      stanceReady: true,
      poseReady: true,
      ready: true,
    });

    expect(assessDrillReadyState(assessment, 'left').ready).toBe(false);
  });
});

describe('getSetupChecklistState', () => {
  it('prioritizes rotating the phone before other setup fixes', () => {
    const setup = getSetupChecklistState({
      cameraReady: true,
      isLandscapeViewport: false,
      readyState: {
        inFrame: true,
        inStartZone: true,
        stanceReady: true,
        poseReady: true,
        ready: true,
      },
    });

    expect(setup.orientationReady).toBe(false);
    expect(setup.primaryInstruction).toBe('Rotate phone / turn off orientation lock');
    expect(setup.progressCount).toBe(4);
    expect(setup.ready).toBe(false);
  });

  it('walks the player through setup until the drill is ready to start', () => {
    expect(getSetupChecklistState({
      cameraReady: true,
      isLandscapeViewport: true,
      readyState: {
        inFrame: false,
        inStartZone: false,
        stanceReady: false,
        poseReady: false,
        ready: false,
      },
    }).primaryInstruction).toBe('Step back');

    expect(getSetupChecklistState({
      cameraReady: true,
      isLandscapeViewport: true,
      readyState: {
        inFrame: true,
        inStartZone: false,
        stanceReady: true,
        poseReady: true,
        ready: false,
      },
    }).primaryInstruction).toBe('Move to center');

    expect(getSetupChecklistState({
      cameraReady: true,
      isLandscapeViewport: true,
      readyState: {
        inFrame: true,
        inStartZone: true,
        stanceReady: false,
        poseReady: true,
        ready: false,
      },
    }).primaryInstruction).toBe('Widen stance');

    const ready = getSetupChecklistState({
      cameraReady: true,
      isLandscapeViewport: true,
      readyState: {
        inFrame: true,
        inStartZone: true,
        stanceReady: true,
        poseReady: true,
        ready: true,
      },
    });

    expect(ready.primaryInstruction).toBe('Ready to start');
    expect(ready.progressCount).toBe(5);
    expect(ready.ready).toBe(true);
  });
});

describe('updateShuffleTracker', () => {
  it('increments once when the body center reaches the active right target with confidence', () => {
    let tracker = primeShuffleTrackerForRun(0);

    expect(tracker.targetZone).toBe('right');
    expect(tracker.trackerState).toBe('seeking-target');

    tracker = dwell(tracker, 'right', 700);

    expect(tracker.repCount).toBe(1);
    expect(tracker.lastDirection).toBe('left-to-right');
    expect(tracker.comboStreak).toBe(1);
    expect(tracker.score).toBe(100);
    expect(tracker.lastFeedback).toBe('Clean');
    expect(tracker.trackerState).toBe('waiting-center');
  });

  it('does not double count while the body center stays in the same active target zone', () => {
    let tracker = primeShuffleTrackerForRun(0);

    tracker = dwell(tracker, 'right', 700);
    expect(tracker.repCount).toBe(1);

    tracker = dwell(tracker, 'right', 1200);

    expect(tracker.repCount).toBe(1);
    expect(tracker.trackerState).toBe('waiting-center');
  });

  it('requires a center reset before the next target can score', () => {
    let tracker = primeShuffleTrackerForRun(0);

    tracker = dwell(tracker, 'right', 700);
    expect(tracker.repCount).toBe(1);
    expect(tracker.trackerState).toBe('waiting-center');

    tracker = dwell(tracker, 'left', 1800);
    expect(tracker.repCount).toBe(1);
    expect(tracker.targetZone).toBe('right');
    expect(tracker.trackerState).toBe('waiting-center');

    tracker = dwell(tracker, 'center', 2400);
    expect(tracker.trackerState).toBe('cooldown');
    expect(tracker.targetZone).toBe('left');

    tracker = updateShuffleTracker(tracker, 'center', 3260);
    expect(tracker.trackerState).toBe('seeking-target');

    tracker = dwell(tracker, 'left', 3400);

    expect(tracker.repCount).toBe(2);
    expect(tracker.lastDirection).toBe('right-to-left');
    expect(tracker.targetZone).toBe('left');
    expect(tracker.trackerState).toBe('waiting-center');
  });

  it('mirrors raw front-camera coordinates into the same screen-side target zones the player sees', () => {
    let tracker = primeShuffleTrackerForRun(0);

    tracker = dwell(tracker, getShuffleZone(mapNormalizedXForMirror(0.2, true)) as 'left' | 'right' | 'center', 700);
    expect(tracker.repCount).toBe(1);
    expect(tracker.targetZone).toBe('right');

    tracker = dwell(tracker, 'center', 2400);
    tracker = updateShuffleTracker(tracker, 'center', 3260);

    tracker = dwell(tracker, getShuffleZone(mapNormalizedXForMirror(0.8, true)) as 'left' | 'right' | 'center', 3400);
    expect(tracker.repCount).toBe(2);
    expect(tracker.lastDirection).toBe('right-to-left');
  });

  it('does not count a rep when the next target arrives inside the 800ms cooldown', () => {
    let tracker = createInitialShuffleTracker();
    tracker = { ...primeShuffleTrackerForRun(0) };

    tracker = dwell(tracker, 'right', 700);
    expect(tracker.repCount).toBe(1);

    tracker = dwell(tracker, 'center', 900);
    expect(tracker.trackerState).toBe('cooldown');

    tracker = dwell(tracker, 'left', 1400);

    expect(tracker.repCount).toBe(1);
    expect(tracker.trackerState).toBe('cooldown');
  });

  it('allows the next rep once the 800ms cooldown has elapsed', () => {
    let tracker = primeShuffleTrackerForRun(0);

    tracker = dwell(tracker, 'right', 900);
    expect(tracker.repCount).toBe(1);

    tracker = dwell(tracker, 'center', 1200);
    tracker = updateShuffleTracker(tracker, 'center', 1860);
    tracker = dwell(tracker, 'left', 2020);

    expect(tracker.repCount).toBe(2);
    expect(tracker.bestCombo).toBe(2);
    expect(tracker.comboStreak).toBe(2);
    expect(tracker.score).toBe(225);
    expect(tracker.lastFeedback).toBe('Sharp');
  });
});

describe('getShuffleScoreDecision', () => {
  it('blocks scoring until the body center reaches the active target zone', () => {
    const tracker = primeShuffleTrackerForRun(0);
    const assessment = assessPose({
      leftHip: { x: 0.44, y: 0.5, visibility: 0.92 },
      rightHip: { x: 0.56, y: 0.5, visibility: 0.9 },
      leftKnee: { x: 0.43, y: 0.7, visibility: 0.89 },
      rightKnee: { x: 0.57, y: 0.7, visibility: 0.87 },
      leftAnkle: { x: 0.4, y: 0.9, visibility: 0.85 },
      rightAnkle: { x: 0.6, y: 0.9, visibility: 0.84 },
    });

    expect(getShuffleScoreDecision({
      tracker,
      assessment,
      observedZone: 'center',
      nowMs: 500,
    })).toMatchObject({
      blockedReason: 'not-in-target',
      canScore: false,
    });

    expect(getShuffleScoreDecision({
      tracker,
      assessment,
      observedZone: 'right',
      nowMs: 700,
    })).toMatchObject({
      blockedReason: null,
      canScore: true,
    });
  });

  it('requires a center reset before the next target can score again', () => {
    let tracker = primeShuffleTrackerForRun(0);
    tracker = dwell(tracker, 'right', 700);

    const assessment = assessPose({
      leftHip: { x: 0.44, y: 0.5, visibility: 0.92 },
      rightHip: { x: 0.56, y: 0.5, visibility: 0.9 },
      leftKnee: { x: 0.43, y: 0.7, visibility: 0.89 },
      rightKnee: { x: 0.57, y: 0.7, visibility: 0.87 },
      leftAnkle: { x: 0.4, y: 0.9, visibility: 0.85 },
      rightAnkle: { x: 0.6, y: 0.9, visibility: 0.84 },
    });

    expect(getShuffleScoreDecision({
      tracker,
      assessment,
      observedZone: 'left',
      nowMs: 1200,
    })).toMatchObject({
      blockedReason: 'reset-needed',
      canTrack: true,
      canScore: false,
    });
  });

  it('blocks scoring while confidence is lost even if the center reaches the active target zone', () => {
    const tracker = primeShuffleTrackerForRun(0);

    expect(getShuffleScoreDecision({
      tracker,
      assessment: {
        confidence: 0.42,
        bodyCenterX: 0.78,
        stanceWidth: 0.18,
        quality: 'low',
        poseDetected: true,
        hipsVisible: true,
        kneesVisible: true,
        anklesVisible: true,
        lowerBodyVisible: true,
      },
      observedZone: 'right',
      nowMs: 700,
    })).toMatchObject({
      blockedReason: 'tracking-lost',
      canTrack: false,
      canScore: false,
    });
  });
});

describe('feedback helpers', () => {
  it('maps combo streaks into readable feedback labels', () => {
    expect(getComboFeedback(1)).toBe('Clean');
    expect(getComboFeedback(2)).toBe('Sharp');
    expect(getComboFeedback(4)).toBe('Strong run');
  });

  it('builds stronger summary lines for PBs and big combos', () => {
    expect(getDrillSummaryLine(5, 2, true)).toContain('New mark set');
    expect(getDrillSummaryLine(7, 4, false)).toBe('Sharp feet. Strong engine work.');
  });
});
