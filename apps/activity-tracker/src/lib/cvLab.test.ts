import { describe, expect, it } from 'vitest';
import {
  assessPose,
  createInitialShuffleTracker,
  getGuidanceText,
  getShuffleZone,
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
});

describe('updateShuffleTracker', () => {
  it('counts a rep after a stable left-to-right shuffle', () => {
    let tracker = createInitialShuffleTracker();

    tracker = updateShuffleTracker(tracker, 'left', 0);
    tracker = updateShuffleTracker(tracker, 'left', 140);
    expect(tracker.repCount).toBe(0);
    expect(tracker.lastSideZone).toBe('left');

    tracker = updateShuffleTracker(tracker, 'center', 300);
    tracker = updateShuffleTracker(tracker, 'center', 450);
    expect(tracker.lockedZone).toBe('center');

    tracker = updateShuffleTracker(tracker, 'right', 700);
    tracker = updateShuffleTracker(tracker, 'right', 860);

    expect(tracker.repCount).toBe(1);
    expect(tracker.lastDirection).toBe('left-to-right');
    expect(tracker.lastSideZone).toBe('right');
  });

  it('does not count a rep when the side change happens inside cooldown', () => {
    let tracker = createInitialShuffleTracker();

    tracker = updateShuffleTracker(tracker, 'left', 0);
    tracker = updateShuffleTracker(tracker, 'left', 160);
    tracker = updateShuffleTracker(tracker, 'right', 700);
    tracker = updateShuffleTracker(tracker, 'right', 860);
    expect(tracker.repCount).toBe(1);

    tracker = updateShuffleTracker(tracker, 'left', 900);
    tracker = updateShuffleTracker(tracker, 'left', 1040);

    expect(tracker.repCount).toBe(1);
    expect(tracker.lastSideZone).toBe('left');
  });
});
