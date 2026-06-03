import { describe, expect, it } from 'vitest';
import {
  assessDrillReadyState,
  assessPose,
  createInitialShuffleTracker,
  getComboFeedback,
  getDrillSummaryLine,
  getGuidanceText,
  getSetupChecklistState,
  getShuffleZone,
  mapNormalizedXForMirror,
  primeShuffleTrackerForRun,
  updateShuffleTracker,
} from './cvLab';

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
    expect(getShuffleZone(0.25)).toBe('left');
    expect(getShuffleZone(0.5)).toBe('center');
    expect(getShuffleZone(0.59)).toBe('transition');
    expect(getShuffleZone(0.78)).toBe('right');
  });

  it('maps mirrored front-camera coordinates into screen-left and screen-right zones', () => {
    expect(mapNormalizedXForMirror(0.2, false)).toBeCloseTo(0.2, 5);
    expect(mapNormalizedXForMirror(0.2, true)).toBeCloseTo(0.8, 5);
    expect(getShuffleZone(mapNormalizedXForMirror(0.2, true))).toBe('right');
    expect(getShuffleZone(mapNormalizedXForMirror(0.8, true))).toBe('left');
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
  it('counts a rep only after a center-armed left-to-right shuffle', () => {
    let tracker = primeShuffleTrackerForRun(0);

    tracker = updateShuffleTracker(tracker, 'left', 0);
    tracker = updateShuffleTracker(tracker, 'left', 160);
    expect(tracker.repCount).toBe(0);
    expect(tracker.lastSideZone).toBe('left');

    tracker = updateShuffleTracker(tracker, 'right', 700);
    tracker = updateShuffleTracker(tracker, 'right', 860);

    expect(tracker.repCount).toBe(1);
    expect(tracker.lastDirection).toBe('left-to-right');
    expect(tracker.comboStreak).toBe(1);
    expect(tracker.score).toBe(100);
    expect(tracker.lastFeedback).toBe('Clean');
    expect(tracker.repArmed).toBe(false);
  });

  it('requires a return to center before counting the next rep', () => {
    let tracker = primeShuffleTrackerForRun(0);

    tracker = updateShuffleTracker(tracker, 'left', 0);
    tracker = updateShuffleTracker(tracker, 'left', 160);
    tracker = updateShuffleTracker(tracker, 'right', 700);
    tracker = updateShuffleTracker(tracker, 'right', 860);
    expect(tracker.repCount).toBe(1);

    tracker = updateShuffleTracker(tracker, 'left', 1800);
    tracker = updateShuffleTracker(tracker, 'left', 1960);
    expect(tracker.repCount).toBe(1);

    tracker = updateShuffleTracker(tracker, 'center', 2400);
    tracker = updateShuffleTracker(tracker, 'center', 2560);
    tracker = updateShuffleTracker(tracker, 'right', 3100);
    tracker = updateShuffleTracker(tracker, 'right', 3260);

    expect(tracker.repCount).toBe(2);
    expect(tracker.bestCombo).toBe(2);
    expect(tracker.comboStreak).toBe(2);
    expect(tracker.score).toBe(225);
    expect(tracker.lastFeedback).toBe('Sharp');
  });

  it('does not count a rep when the side change happens inside cooldown', () => {
    let tracker = createInitialShuffleTracker();
    tracker = { ...tracker, lockedZone: 'center', repArmed: true };

    tracker = updateShuffleTracker(tracker, 'left', 0);
    tracker = updateShuffleTracker(tracker, 'left', 160);
    tracker = updateShuffleTracker(tracker, 'right', 700);
    tracker = updateShuffleTracker(tracker, 'right', 860);
    expect(tracker.repCount).toBe(1);

    tracker = updateShuffleTracker(tracker, 'center', 900);
    tracker = updateShuffleTracker(tracker, 'center', 1040);
    tracker = updateShuffleTracker(tracker, 'left', 1100);
    tracker = updateShuffleTracker(tracker, 'left', 1200);

    expect(tracker.repCount).toBe(1);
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
