import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Platform, Pressable, StyleSheet, Text, View } from 'react-native';
import { BodyText, Heading, Pill, PrimaryButton, Screen, SecondaryButton, SectionCard, Subheading } from '../components/Ui';
import {
  DEFAULT_ZONE_THRESHOLDS,
  assessDrillReadyState,
  assessPose,
  createInitialShuffleTracker,
  getDrillSummaryLine,
  getGuidanceText,
  getQualityLabel,
  getSetupChecklistState,
  getShuffleZone,
  mapNormalizedXForMirror,
  primeShuffleTrackerForRun,
  updateShuffleTracker,
  type ComboFeedback,
  type DrillReadyState,
  type PoseSnapshot,
  type PoseQualityState,
  type ShuffleDirection,
  type ShuffleTrackerState,
  type ShuffleZone,
} from '../lib/cvLab';
import { loadCvDrillPersonalBest, saveCvDrillPersonalBest } from '../lib/storage';
import { useAppState } from '../state/AppState';
import type { CvDrillPersonalBest } from '../types/models';

type MediaPipeLandmark = { x: number; y: number; visibility?: number };
type MediaPipeResults = { poseLandmarks?: MediaPipeLandmark[] };
type MediaPipePoseLike = {
  setOptions: (options: Record<string, unknown>) => void;
  onResults: (callback: (results: MediaPipeResults) => void) => void;
  send: (input: { image: HTMLVideoElement }) => Promise<void>;
  close?: () => void;
  reset?: () => void;
};

type CoachCue = 'Drive right' | 'Drive left' | 'Return to center';
type DrillPhase = 'setup' | 'countdown' | 'running' | 'complete';
type ArenaTargetSide = 'left' | 'right' | 'center';

declare global {
  interface Window {
    Pose?: new (config: { locateFile: (file: string) => string }) => MediaPipePoseLike;
  }
}

interface CvLabState {
  repCount: number;
  zone: ShuffleZone;
  quality: PoseQualityState;
  confidence: number;
  stanceWidth: number;
  bodyCenterX: number | null;
  lastDirection: ShuffleDirection;
  poseDetected: boolean;
  hipsVisible: boolean;
  kneesVisible: boolean;
  anklesVisible: boolean;
  lowerBodyVisible: boolean;
  readyState: DrillReadyState;
  comboStreak: number;
  bestCombo: number;
  score: number;
  lastFeedback: ComboFeedback | null;
}

interface DrillResult {
  reps: number;
  bestCombo: number;
  score: number;
  completionStatus: string;
  summaryLine: string;
  rewardTitle: string;
  isPersonalBest: boolean;
  personalBest: CvDrillPersonalBest;
}

const DRILL_ID = 'lateral-shuffle-gate';
const DRILL_NAME = 'Magical Drill Engine — Lateral Shuffle Gate';
const DRILL_PURPOSE = 'Build sharp feet, late-game engine, and balanced side-to-side defending movement.';
const DRILL_DURATION_MS = 30_000;
const COUNTDOWN_STEPS = ['3', '2', '1', 'Go'] as const;
const CANVAS_HEIGHT = 420;
const MEDIAPIPE_POSE_SCRIPT = 'https://cdn.jsdelivr.net/npm/@mediapipe/pose/pose.js';
const SETUP_INSTRUCTION = 'Turn off orientation lock and rotate your phone sideways for the best drill experience.';
const ROTATE_PROMPT = 'Turn your phone sideways.';
const ROTATE_PROMPT_HINT = 'If the screen does not rotate, turn off orientation lock.';
const SKELETON_CONNECTIONS: Array<[number, number]> = [
  [11, 12],
  [11, 23],
  [12, 24],
  [23, 24],
  [23, 25],
  [24, 26],
  [25, 27],
  [26, 28],
];
const FEEDBACK_DURATION_MS = 1100;
const SETUP_READY_STABILIZATION_MS = 350;

const EMPTY_READY_STATE: DrillReadyState = {
  inFrame: false,
  inStartZone: false,
  stanceReady: false,
  poseReady: false,
  ready: false,
};

const INITIAL_LAB_STATE: CvLabState = {
  repCount: 0,
  zone: 'unknown',
  quality: 'missing',
  confidence: 0,
  stanceWidth: 0,
  bodyCenterX: null,
  lastDirection: null,
  poseDetected: false,
  hipsVisible: false,
  kneesVisible: false,
  anklesVisible: false,
  lowerBodyVisible: false,
  readyState: EMPTY_READY_STATE,
  comboStreak: 0,
  bestCombo: 0,
  score: 0,
  lastFeedback: null,
};

export function CvLabScreen({ onBack }: { onBack: () => void }) {
  if (Platform.OS !== 'web') {
    return (
      <Screen>
        <SecondaryButton onPress={onBack} title="Back" />
        <SectionCard>
          <Pill label="CV Lab" active />
          <Subheading>Browser camera required</Subheading>
          <BodyText>
            This prototype only runs in the web build because it depends on browser camera APIs and a web pose model.
          </BodyText>
        </SectionCard>
      </Screen>
    );
  }

  return <WebCvLabScreen onBack={onBack} />;
}

function WebCvLabScreen({ onBack }: { onBack: () => void }) {
  const { profile, attributes, progress } = useAppState();
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const poseRef = useRef<MediaPipePoseLike | null>(null);
  const animationFrameRef = useRef<number | null>(null);
  const feedbackTimeoutRef = useRef<number | null>(null);
  const setupReadyTimeoutRef = useRef<number | null>(null);
  const countdownTimeoutRef = useRef<number | null>(null);
  const runTimerRef = useRef<number | null>(null);
  const runStartedAtRef = useRef<number | null>(null);
  const isProcessingFrameRef = useRef(false);
  const trackerRef = useRef<ShuffleTrackerState>(createInitialShuffleTracker());
  const isCameraRunningRef = useRef(false);
  const drillPhaseRef = useRef<DrillPhase>('setup');

  const [labState, setLabState] = useState<CvLabState>(INITIAL_LAB_STATE);
  const [isStarting, setIsStarting] = useState(false);
  const [isCameraRunning, setIsCameraRunning] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [showDebugSkeleton, setShowDebugSkeleton] = useState(false);
  const [showDebugFrame, setShowDebugFrame] = useState(false);
  const [showDebugPanels, setShowDebugPanels] = useState(false);
  const [feedbackVisible, setFeedbackVisible] = useState(false);
  const [feedbackBurstKey, setFeedbackBurstKey] = useState(0);
  const [feedbackLabel, setFeedbackLabel] = useState<ComboFeedback>('Clean');
  const [phase, setPhase] = useState<DrillPhase>('setup');
  const [countdownIndex, setCountdownIndex] = useState<number | null>(null);
  const [timeRemainingMs, setTimeRemainingMs] = useState(DRILL_DURATION_MS);
  const [personalBest, setPersonalBest] = useState<CvDrillPersonalBest | null>(null);
  const [result, setResult] = useState<DrillResult | null>(null);
  const [cameraArenaOpen, setCameraArenaOpen] = useState(false);
  const [cameraStartAttempted, setCameraStartAttempted] = useState(false);
  const [setupReadyStable, setSetupReadyStable] = useState(false);
  const [viewportSize, setViewportSize] = useState(() => ({
    width: typeof window === 'undefined' ? 0 : window.innerWidth,
    height: typeof window === 'undefined' ? 0 : window.innerHeight,
  }));
  const [videoDimensions, setVideoDimensions] = useState({ width: 0, height: 0 });
  const [mirrorEnabled, setMirrorEnabled] = useState(true);
  const isArenaMode = cameraArenaOpen;

  useEffect(() => {
    drillPhaseRef.current = phase;
  }, [phase]);

  useEffect(() => {
    let cancelled = false;

    async function hydratePersonalBest() {
      const stored = await loadCvDrillPersonalBest(DRILL_ID);
      if (!cancelled) {
        setPersonalBest(stored);
      }
    }

    hydratePersonalBest().catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    const updateViewportSize = () => {
      setViewportSize({ width: window.innerWidth, height: window.innerHeight });
    };

    updateViewportSize();
    window.addEventListener('resize', updateViewportSize);
    window.addEventListener('orientationchange', updateViewportSize);

    return () => {
      window.removeEventListener('resize', updateViewportSize);
      window.removeEventListener('orientationchange', updateViewportSize);
    };
  }, []);

  useEffect(() => {
    if (typeof document === 'undefined' || !cameraArenaOpen) {
      return;
    }

    const { body, documentElement } = document;
    const previousBodyOverflow = body.style.overflow;
    const previousBodyOverscrollBehavior = body.style.overscrollBehavior;
    const previousBodyTouchAction = body.style.touchAction;
    const previousBodyBackground = body.style.background;
    const previousDocumentOverflow = documentElement.style.overflow;
    const previousDocumentOverscrollBehavior = documentElement.style.overscrollBehavior;

    body.style.overflow = 'hidden';
    body.style.overscrollBehavior = 'none';
    body.style.touchAction = 'none';
    body.style.background = '#020617';
    documentElement.style.overflow = 'hidden';
    documentElement.style.overscrollBehavior = 'none';

    return () => {
      body.style.overflow = previousBodyOverflow;
      body.style.overscrollBehavior = previousBodyOverscrollBehavior;
      body.style.touchAction = previousBodyTouchAction;
      body.style.background = previousBodyBackground;
      documentElement.style.overflow = previousDocumentOverflow;
      documentElement.style.overscrollBehavior = previousDocumentOverscrollBehavior;
    };
  }, [cameraArenaOpen]);

  const qualityLabel = useMemo(() => getQualityLabel(labState.quality), [labState.quality]);
  const confidenceLabel = useMemo(() => getConfidenceLabel(labState.confidence, labState.quality), [labState.confidence, labState.quality]);
  const isLandscapeViewport = viewportSize.width >= viewportSize.height;
  const setupChecklist = useMemo(
    () => getSetupChecklistState({
      cameraReady: isCameraRunning,
      isLandscapeViewport,
      readyState: labState.readyState,
    }),
    [isCameraRunning, isLandscapeViewport, labState.readyState],
  );
  const labReady = useMemo(
    () => isCameraRunning && phase === 'setup' && setupReadyStable,
    [isCameraRunning, phase, setupReadyStable],
  );
  const readinessLabel = useMemo(() => (setupChecklist.ready ? 'Ready' : 'Not ready'), [setupChecklist.ready]);
  const coachCue = useMemo(
    () => getCoachCue({ phase, quality: labState.quality, zone: labState.zone, lastDirection: labState.lastDirection, readyState: labState.readyState }),
    [labState.lastDirection, labState.quality, labState.readyState, labState.zone, phase],
  );
  const targetDirectionLabel = useMemo(() => getTargetDirectionLabel(coachCue), [coachCue]);
  const sessionStatusLabel = useMemo(
    () => getSessionStatusLabel({
      isCameraRunning,
      isStarting,
      hasError: Boolean(cameraError),
      readinessLabel,
      phase,
    }),
    [cameraError, isCameraRunning, isStarting, phase, readinessLabel],
  );
  const liveGuidanceText = useMemo(
    () => getGuidanceText(labState.quality, labState.zone, labState.readyState),
    [labState.quality, labState.readyState, labState.zone],
  );
  const setupInstructionTitle = setupChecklist.primaryInstruction;
  const setupInstructionHint = setupChecklist.instructionHint;
  const countdownLabel = countdownIndex === null ? null : COUNTDOWN_STEPS[countdownIndex];
  const timerLabel = phase === 'running' || phase === 'complete' ? formatDuration(timeRemainingMs) : formatDuration(DRILL_DURATION_MS);
  const personalBestLabel = personalBest ? `${personalBest.reps} reps • ${personalBest.score} score` : 'No mark yet';
  const showRotatePrompt = cameraArenaOpen && !isLandscapeViewport;
  const showDebugCards = showDebugPanels;
  const rotationAppliedLabel = 'none';

  useEffect(() => {
    if (setupReadyTimeoutRef.current !== null) {
      window.clearTimeout(setupReadyTimeoutRef.current);
      setupReadyTimeoutRef.current = null;
    }

    if (phase !== 'setup' || !setupChecklist.ready) {
      setSetupReadyStable(false);
      return;
    }

    setupReadyTimeoutRef.current = window.setTimeout(() => {
      setSetupReadyStable(true);
      setupReadyTimeoutRef.current = null;
    }, SETUP_READY_STABILIZATION_MS);

    return () => {
      if (setupReadyTimeoutRef.current !== null) {
        window.clearTimeout(setupReadyTimeoutRef.current);
        setupReadyTimeoutRef.current = null;
      }
    };
  }, [phase, setupChecklist.ready]);

  const stopCamera = useCallback(() => {
    isCameraRunningRef.current = false;
    isProcessingFrameRef.current = false;

    if (animationFrameRef.current !== null) {
      cancelAnimationFrame(animationFrameRef.current);
      animationFrameRef.current = null;
    }

    if (feedbackTimeoutRef.current !== null) {
      window.clearTimeout(feedbackTimeoutRef.current);
      feedbackTimeoutRef.current = null;
    }

    if (setupReadyTimeoutRef.current !== null) {
      window.clearTimeout(setupReadyTimeoutRef.current);
      setupReadyTimeoutRef.current = null;
    }

    if (countdownTimeoutRef.current !== null) {
      window.clearTimeout(countdownTimeoutRef.current);
      countdownTimeoutRef.current = null;
    }

    if (runTimerRef.current !== null) {
      window.clearInterval(runTimerRef.current);
      runTimerRef.current = null;
    }

    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;

    if (videoRef.current) {
      videoRef.current.pause();
      videoRef.current.srcObject = null;
    }

    const canvas = canvasRef.current;
    if (canvas) {
      const context = canvas.getContext('2d');
      context?.clearRect(0, 0, canvas.width, canvas.height);
    }

    trackerRef.current = createInitialShuffleTracker();
    runStartedAtRef.current = null;
    setFeedbackVisible(false);
    setCountdownIndex(null);
    setPhase('setup');
    setResult(null);
    setTimeRemainingMs(DRILL_DURATION_MS);
    setSetupReadyStable(false);
    setLabState(INITIAL_LAB_STATE);
    setVideoDimensions({ width: 0, height: 0 });
    setMirrorEnabled(true);
    setIsCameraRunning(false);
  }, []);

  useEffect(() => {
    return () => {
      stopCamera();
      poseRef.current?.close?.();
      poseRef.current = null;
    };
  }, [stopCamera]);

  const resetToSetup = useCallback(() => {
    trackerRef.current = createInitialShuffleTracker();
    runStartedAtRef.current = null;
    setLabState(INITIAL_LAB_STATE);
    setFeedbackVisible(false);
    setCountdownIndex(null);
    setPhase('setup');
    setResult(null);
    setTimeRemainingMs(DRILL_DURATION_MS);
    setSetupReadyStable(false);
    if (feedbackTimeoutRef.current !== null) {
      window.clearTimeout(feedbackTimeoutRef.current);
      feedbackTimeoutRef.current = null;
    }
    if (countdownTimeoutRef.current !== null) {
      window.clearTimeout(countdownTimeoutRef.current);
      countdownTimeoutRef.current = null;
    }
    if (setupReadyTimeoutRef.current !== null) {
      window.clearTimeout(setupReadyTimeoutRef.current);
      setupReadyTimeoutRef.current = null;
    }
    if (runTimerRef.current !== null) {
      window.clearInterval(runTimerRef.current);
      runTimerRef.current = null;
    }
    setCameraError(null);
  }, []);

  const drawOverlay = useCallback(
    (landmarks?: MediaPipeLandmark[]) => {
      const canvas = canvasRef.current;
      const video = videoRef.current;
      if (!canvas || !video) {
        return;
      }

      const width = video.videoWidth || 960;
      const height = video.videoHeight || 540;
      setVideoDimensions((previous) => (
        previous.width === width && previous.height === height
          ? previous
          : { width, height }
      ));
      if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width;
        canvas.height = height;
      }

      const context = canvas.getContext('2d');
      if (!context) {
        return;
      }

      context.clearRect(0, 0, canvas.width, canvas.height);

      const leftZoneWidth = canvas.width * DEFAULT_ZONE_THRESHOLDS.leftMax;
      const rightZoneStart = canvas.width * DEFAULT_ZONE_THRESHOLDS.rightMin;
      const centerZoneX = canvas.width * DEFAULT_ZONE_THRESHOLDS.centerMin;
      const centerZoneWidth = canvas.width * (DEFAULT_ZONE_THRESHOLDS.centerMax - DEFAULT_ZONE_THRESHOLDS.centerMin);
      const targetSide = getCueTargetSide(coachCue);
      const hitSide = feedbackVisible ? getHitTargetSide(labState.lastDirection) : null;
      const zoneTop = canvas.height * 0.18;
      const zoneHeight = canvas.height * 0.56;

      const vignette = context.createRadialGradient(canvas.width * 0.5, canvas.height * 0.54, canvas.width * 0.18, canvas.width * 0.5, canvas.height * 0.58, canvas.width * 0.72);
      vignette.addColorStop(0, 'rgba(15, 23, 42, 0)');
      vignette.addColorStop(1, 'rgba(2, 6, 23, 0.5)');
      context.fillStyle = vignette;
      context.fillRect(0, 0, canvas.width, canvas.height);

      drawArenaFloor(context, canvas.width, canvas.height);
      drawZoneGlow(context, {
        x: 0,
        width: leftZoneWidth,
        height: canvas.height,
        color: `rgba(56, 189, 248, ${getZoneHighlightAlpha('left', labState.zone, targetSide)})`,
        edge: 'left',
      });
      drawZoneGlow(context, {
        x: rightZoneStart,
        width: canvas.width - rightZoneStart,
        height: canvas.height,
        color: `rgba(250, 204, 21, ${getZoneHighlightAlpha('right', labState.zone, targetSide)})`,
        edge: 'right',
      });

      drawTargetZone(context, {
        x: 0,
        width: leftZoneWidth,
        top: zoneTop,
        height: zoneHeight,
        label: 'LEFT TARGET',
        color: '#38bdf8',
        isActive: targetSide === 'left',
        isOccupied: labState.zone === 'left',
      });
      drawTargetZone(context, {
        x: centerZoneX,
        width: centerZoneWidth,
        top: canvas.height * 0.24,
        height: canvas.height * 0.44,
        label: 'RESET ZONE',
        color: '#34d399',
        isActive: targetSide === 'center',
        isOccupied: labState.zone === 'center',
      });
      drawTargetZone(context, {
        x: rightZoneStart,
        width: canvas.width - rightZoneStart,
        top: zoneTop,
        height: zoneHeight,
        label: 'RIGHT TARGET',
        color: '#facc15',
        isActive: targetSide === 'right',
        isOccupied: labState.zone === 'right',
      });

      context.save();
      context.strokeStyle = 'rgba(248, 250, 252, 0.18)';
      context.lineWidth = Math.max(4, canvas.width * 0.0036);
      context.beginPath();
      context.moveTo(canvas.width * 0.5, canvas.height * 0.24);
      context.lineTo(canvas.width * 0.5, canvas.height * 0.92);
      context.stroke();
      context.restore();

      if (showDebugFrame) {
        context.setLineDash([12, 10]);
        context.strokeStyle = 'rgba(255,255,255,0.55)';
        context.lineWidth = 2;
        context.strokeRect(canvas.width * 0.2, canvas.height * 0.16, canvas.width * 0.6, canvas.height * 0.68);
        context.setLineDash([]);
      }

      drawDirectionalArrow(context, {
        side: targetSide,
        centerX: canvas.width * 0.5,
        baseY: canvas.height * 0.14,
        width: canvas.width,
        color: targetSide === 'left' ? 'rgba(56, 189, 248, 0.96)' : targetSide === 'right' ? 'rgba(250, 204, 21, 0.96)' : 'rgba(248, 250, 252, 0.94)',
      });

      drawCone(context, canvas.width * 0.12, canvas.height * 0.86, {
        isActive: targetSide === 'left',
        hitFlash: hitSide === 'left',
        accent: targetSide === 'left' ? 'blue' : 'orange',
      });
      drawCone(context, canvas.width * 0.88, canvas.height * 0.86, {
        isActive: targetSide === 'right',
        hitFlash: hitSide === 'right',
        accent: targetSide === 'right' ? 'gold' : 'orange',
      });

      if (!landmarks?.length || !showDebugSkeleton) {
        return;
      }

      const toScreenX = (value: number) => mapNormalizedXForMirror(value, mirrorEnabled) ?? value;

      context.strokeStyle = 'rgba(56, 189, 248, 0.95)';
      context.lineWidth = 4;
      for (const [fromIndex, toIndex] of SKELETON_CONNECTIONS) {
        const from = landmarks[fromIndex];
        const to = landmarks[toIndex];
        if (!from || !to) {
          continue;
        }
        context.beginPath();
        context.moveTo(toScreenX(from.x) * canvas.width, from.y * canvas.height);
        context.lineTo(toScreenX(to.x) * canvas.width, to.y * canvas.height);
        context.stroke();
      }

      for (const landmark of landmarks) {
        context.fillStyle = 'rgba(250, 204, 21, 0.95)';
        context.beginPath();
        context.arc(toScreenX(landmark.x) * canvas.width, landmark.y * canvas.height, 4.5, 0, Math.PI * 2);
        context.fill();
      }
    },
    [coachCue, labState.readyState.inStartZone, mirrorEnabled, showDebugFrame, showDebugSkeleton],
  );

  const processPoseResults = useCallback(
    (results: MediaPipeResults) => {
      drawOverlay(results.poseLandmarks);

      if (!results.poseLandmarks?.length) {
        setLabState((previous) => ({
          ...previous,
          quality: 'missing',
          zone: 'unknown',
          confidence: 0,
          stanceWidth: 0,
          bodyCenterX: null,
          poseDetected: false,
          hipsVisible: false,
          kneesVisible: false,
          anklesVisible: false,
          lowerBodyVisible: false,
          readyState: EMPTY_READY_STATE,
        }));
        isProcessingFrameRef.current = false;
        return;
      }

      const snapshot: PoseSnapshot = {
        leftShoulder: results.poseLandmarks[11],
        rightShoulder: results.poseLandmarks[12],
        leftHip: results.poseLandmarks[23],
        rightHip: results.poseLandmarks[24],
        leftKnee: results.poseLandmarks[25],
        rightKnee: results.poseLandmarks[26],
        leftAnkle: results.poseLandmarks[27],
        rightAnkle: results.poseLandmarks[28],
      };

      const assessment = assessPose(snapshot);
      const screenBodyCenterX = mapNormalizedXForMirror(assessment.bodyCenterX, mirrorEnabled);
      const zone = getShuffleZone(screenBodyCenterX);
      const readyState = assessDrillReadyState(assessment, zone);
      const isReadyForReps = assessment.lowerBodyVisible && (assessment.quality === 'good' || assessment.quality === 'fair');

      if (drillPhaseRef.current === 'running' && isReadyForReps && zone !== 'unknown') {
        trackerRef.current = updateShuffleTracker(trackerRef.current, zone, performance.now());
      }

      setLabState((previous) => {
        const nextState: CvLabState = {
          repCount: trackerRef.current.repCount,
          zone,
          quality: assessment.quality,
          confidence: assessment.confidence,
          stanceWidth: assessment.stanceWidth,
          bodyCenterX: screenBodyCenterX,
          lastDirection: trackerRef.current.lastDirection,
          poseDetected: assessment.poseDetected,
          hipsVisible: assessment.hipsVisible,
          kneesVisible: assessment.kneesVisible,
          anklesVisible: assessment.anklesVisible,
          lowerBodyVisible: assessment.lowerBodyVisible,
          readyState,
          comboStreak: trackerRef.current.comboStreak,
          bestCombo: trackerRef.current.bestCombo,
          score: trackerRef.current.score,
          lastFeedback: trackerRef.current.lastFeedback,
        };

        const unchanged =
          previous.repCount === nextState.repCount &&
          previous.zone === nextState.zone &&
          previous.quality === nextState.quality &&
          previous.lastDirection === nextState.lastDirection &&
          previous.poseDetected === nextState.poseDetected &&
          previous.hipsVisible === nextState.hipsVisible &&
          previous.kneesVisible === nextState.kneesVisible &&
          previous.anklesVisible === nextState.anklesVisible &&
          previous.lowerBodyVisible === nextState.lowerBodyVisible &&
          previous.score === nextState.score &&
          previous.comboStreak === nextState.comboStreak &&
          previous.bestCombo === nextState.bestCombo &&
          previous.lastFeedback === nextState.lastFeedback &&
          previous.readyState.ready === nextState.readyState.ready &&
          previous.readyState.inFrame === nextState.readyState.inFrame &&
          previous.readyState.inStartZone === nextState.readyState.inStartZone &&
          previous.readyState.stanceReady === nextState.readyState.stanceReady &&
          previous.readyState.poseReady === nextState.readyState.poseReady &&
          Math.abs(previous.confidence - nextState.confidence) < 0.015 &&
          Math.abs(previous.stanceWidth - nextState.stanceWidth) < 0.015 &&
          Math.abs((previous.bodyCenterX ?? 0) - (nextState.bodyCenterX ?? 0)) < 0.015;

        return unchanged ? previous : nextState;
      });

      isProcessingFrameRef.current = false;
    },
    [drawOverlay, mirrorEnabled],
  );

  useEffect(() => {
    if (!isCameraRunning) {
      return;
    }

    drawOverlay();
  }, [drawOverlay, isCameraRunning, showDebugFrame, showDebugSkeleton]);

  useEffect(() => {
    if (phase !== 'countdown' || countdownIndex === null) {
      return;
    }

    const delay = countdownIndex === COUNTDOWN_STEPS.length - 1 ? 700 : 1000;
    countdownTimeoutRef.current = window.setTimeout(() => {
      setCountdownIndex((current) => {
        if (current === null) {
          return current;
        }
        if (current >= COUNTDOWN_STEPS.length - 1) {
          trackerRef.current = primeShuffleTrackerForRun(performance.now());
          setLabState((previous) => ({
            ...previous,
            repCount: 0,
            score: 0,
            comboStreak: 0,
            bestCombo: 0,
            lastFeedback: null,
            lastDirection: null,
          }));
          setFeedbackVisible(false);
          runStartedAtRef.current = performance.now();
          setTimeRemainingMs(DRILL_DURATION_MS);
          setCountdownIndex(null);
          setPhase('running');
          return null;
        }
        return current + 1;
      });
    }, delay);

    return () => {
      if (countdownTimeoutRef.current !== null) {
        window.clearTimeout(countdownTimeoutRef.current);
        countdownTimeoutRef.current = null;
      }
    };
  }, [countdownIndex, phase]);

  const finishRun = useCallback(async () => {
    if (runTimerRef.current !== null) {
      window.clearInterval(runTimerRef.current);
      runTimerRef.current = null;
    }
    runStartedAtRef.current = null;
    setTimeRemainingMs(0);
    setPhase('complete');

    const tracker = trackerRef.current;
    const nextBest: CvDrillPersonalBest = {
      drillId: DRILL_ID,
      reps: Math.max(personalBest?.reps ?? 0, tracker.repCount),
      score: Math.max(personalBest?.score ?? 0, tracker.score),
      bestCombo: Math.max(personalBest?.bestCombo ?? 0, tracker.bestCombo),
      updatedAt: new Date().toISOString(),
    };
    const isPersonalBest =
      tracker.repCount > (personalBest?.reps ?? 0) ||
      tracker.score > (personalBest?.score ?? 0) ||
      tracker.bestCombo > (personalBest?.bestCombo ?? 0);

    if (isPersonalBest) {
      await saveCvDrillPersonalBest(nextBest);
      setPersonalBest(nextBest);
    }

    setResult({
      reps: tracker.repCount,
      bestCombo: tracker.bestCombo,
      score: tracker.score,
      completionStatus: tracker.repCount > 0 ? 'Drill complete' : 'No reps landed',
      summaryLine: getDrillSummaryLine(tracker.repCount, tracker.bestCombo, isPersonalBest),
      rewardTitle: tracker.bestCombo >= 4 ? 'Engine Builder' : tracker.repCount >= 4 ? 'Sharp Shifter' : 'Lane Worker',
      isPersonalBest,
      personalBest: isPersonalBest ? nextBest : (personalBest ?? nextBest),
    });
  }, [personalBest]);

  useEffect(() => {
    if (phase !== 'running') {
      return;
    }

    runTimerRef.current = window.setInterval(() => {
      if (runStartedAtRef.current === null) {
        return;
      }
      const elapsed = performance.now() - runStartedAtRef.current;
      const remaining = Math.max(0, DRILL_DURATION_MS - elapsed);
      setTimeRemainingMs(remaining);
      if (remaining <= 0) {
        finishRun().catch(() => undefined);
      }
    }, 100);

    return () => {
      if (runTimerRef.current !== null) {
        window.clearInterval(runTimerRef.current);
        runTimerRef.current = null;
      }
    };
  }, [finishRun, phase]);

  useEffect(() => {
    if (phase !== 'running' || labState.repCount <= 0 || !labState.lastFeedback) {
      return;
    }

    setFeedbackLabel(labState.lastFeedback);
    setFeedbackBurstKey((previous) => previous + 1);
    setFeedbackVisible(true);

    if (feedbackTimeoutRef.current !== null) {
      window.clearTimeout(feedbackTimeoutRef.current);
    }

    feedbackTimeoutRef.current = window.setTimeout(() => {
      setFeedbackVisible(false);
      feedbackTimeoutRef.current = null;
    }, FEEDBACK_DURATION_MS);
  }, [labState.lastFeedback, labState.repCount, phase]);

  const pumpFrames = useCallback(() => {
    const video = videoRef.current;
    const pose = poseRef.current;

    if (!isCameraRunningRef.current) {
      return;
    }

    if (video && pose && video.readyState >= 2 && !isProcessingFrameRef.current) {
      isProcessingFrameRef.current = true;
      pose.send({ image: video }).catch((error: unknown) => {
        isProcessingFrameRef.current = false;
        setCameraError(error instanceof Error ? error.message : 'Pose processing failed.');
      });
    }

    animationFrameRef.current = requestAnimationFrame(pumpFrames);
  }, []);

  const ensurePoseScript = useCallback(async () => {
    if (window.Pose) {
      return;
    }

    await new Promise<void>((resolve, reject) => {
      const existingScript = document.querySelector<HTMLScriptElement>('script[data-cv-lab="mediapipe-pose"]');
      if (existingScript) {
        existingScript.addEventListener('load', () => resolve(), { once: true });
        existingScript.addEventListener('error', () => reject(new Error('Failed to load MediaPipe Pose.')), { once: true });
        return;
      }

      const script = document.createElement('script');
      script.src = MEDIAPIPE_POSE_SCRIPT;
      script.async = true;
      script.dataset.cvLab = 'mediapipe-pose';
      script.onload = () => resolve();
      script.onerror = () => reject(new Error('Failed to load MediaPipe Pose.'));
      document.body.appendChild(script);
    });
  }, []);

  const startCamera = useCallback(async () => {
    setIsStarting(true);
    setCameraError(null);

    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error('Camera APIs are not available in this browser.');
      }

      await ensurePoseScript();

      if (!window.Pose) {
        throw new Error('MediaPipe Pose did not initialize.');
      }

      if (!poseRef.current) {
        const pose = new window.Pose({
          locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/pose/${file}`,
        });
        pose.setOptions({
          modelComplexity: 0,
          smoothLandmarks: true,
          enableSegmentation: false,
          selfieMode: false,
          minDetectionConfidence: 0.5,
          minTrackingConfidence: 0.5,
        });
        pose.onResults(processPoseResults);
        poseRef.current = pose;
      }

      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          facingMode: 'user',
          width: { ideal: 1280 },
          height: { ideal: 720 },
        },
      });

      const video = videoRef.current;
      if (!video) {
        stream.getTracks().forEach((track) => track.stop());
        throw new Error('Video preview element was not ready.');
      }

      streamRef.current = stream;
      const videoTrack = stream.getVideoTracks()[0];
      const trackFacingMode = videoTrack?.getSettings().facingMode;
      setMirrorEnabled(typeof trackFacingMode === 'string' ? trackFacingMode === 'user' : true);
      video.srcObject = stream;
      await video.play();

      resetToSetup();
      isCameraRunningRef.current = true;
      setIsCameraRunning(true);

      if (animationFrameRef.current !== null) {
        cancelAnimationFrame(animationFrameRef.current);
      }
      animationFrameRef.current = requestAnimationFrame(pumpFrames);
    } catch (error) {
      stopCamera();
      setCameraError(error instanceof Error ? error.message : 'Unable to start the CV Lab camera.');
    } finally {
      setIsStarting(false);
    }
  }, [ensurePoseScript, processPoseResults, pumpFrames, resetToSetup, stopCamera]);

  const startDrill = useCallback(() => {
    if (!labReady) {
      return;
    }

    trackerRef.current = createInitialShuffleTracker();
    setResult(null);
    setFeedbackVisible(false);
    setTimeRemainingMs(DRILL_DURATION_MS);
    setCountdownIndex(0);
    setPhase('countdown');
  }, [labReady]);

  const runAgain = useCallback(() => {
    resetToSetup();
  }, [resetToSetup]);

  const requestCameraStart = useCallback(() => {
    setCameraStartAttempted(true);
    void startCamera();
  }, [startCamera]);

  const openCameraArena = useCallback(() => {
    resetToSetup();
    setCameraArenaOpen(true);
    setCameraStartAttempted(false);
    setShowDebugPanels(false);
  }, [resetToSetup]);

  const closeCameraArena = useCallback(() => {
    stopCamera();
    setCameraArenaOpen(false);
    setCameraStartAttempted(false);
    setShowDebugPanels(false);
  }, [stopCamera]);

  const exitArena = useCallback(() => {
    if (phase === 'running') {
      finishRun().catch(() => undefined);
      return;
    }

    closeCameraArena();
  }, [closeCameraArena, finishRun, phase]);

  useEffect(() => {
    if (!cameraArenaOpen || cameraStartAttempted || isCameraRunning || isStarting) {
      return;
    }

    setCameraStartAttempted(true);
    void startCamera();
  }, [cameraArenaOpen, cameraStartAttempted, isCameraRunning, isStarting, startCamera]);

  const videoStyle = useMemo<React.CSSProperties>(
    () => ({
      position: 'absolute',
      inset: 0,
      width: '100%',
      height: '100%',
      objectFit: 'cover',
      transform: mirrorEnabled ? 'scaleX(-1)' : undefined,
      borderRadius: isArenaMode ? 0 : 24,
      backgroundColor: '#020617',
    }),
    [isArenaMode, mirrorEnabled],
  );

  const canvasStyle = useMemo<React.CSSProperties>(
    () => ({
      position: 'absolute',
      inset: 0,
      width: '100%',
      height: '100%',
      borderRadius: isArenaMode ? 0 : 24,
      pointerEvents: 'none',
    }),
    [isArenaMode],
  );

  const previewFrameStyle = useMemo<React.CSSProperties>(
    () => ({
      position: isArenaMode ? 'fixed' : 'relative',
      inset: isArenaMode ? 0 : undefined,
      width: isArenaMode ? '100vw' : '100%',
      minHeight: isArenaMode ? '100dvh' : CANVAS_HEIGHT,
      height: isArenaMode ? '100dvh' : 'auto',
      aspectRatio: isArenaMode ? undefined : '16 / 9',
      overflow: 'hidden',
      borderRadius: isArenaMode ? 0 : 24,
      background: isArenaMode ? '#020617' : 'radial-gradient(circle at top, rgba(30,41,59,0.92), rgba(2,6,23,0.98))',
      border: isArenaMode ? 'none' : '1px solid rgba(148, 163, 184, 0.35)',
      boxShadow: isArenaMode ? '0 32px 80px rgba(15, 23, 42, 0.46)' : '0 24px 60px rgba(15, 23, 42, 0.32)',
      zIndex: isArenaMode ? 9999 : 1,
    }),
    [isArenaMode],
  );

  const overlayHudStyle = useMemo<React.CSSProperties>(
    () => ({
      position: 'absolute',
      inset: 0,
      pointerEvents: 'none',
    }),
    [],
  );

  const feedbackStyle = useMemo<React.CSSProperties>(
    () => ({
      position: 'absolute',
      left: '50%',
      top: '34%',
      transform: `translate(-50%, -50%) scale(${feedbackVisible ? 1 : 0.86})`,
      opacity: feedbackVisible ? 1 : 0,
      transition: 'opacity 180ms ease, transform 220ms ease',
      pointerEvents: 'none',
    }),
    [feedbackVisible],
  );

  const coachCueStyle = useMemo<React.CSSProperties>(
    () => ({
      position: 'absolute',
      top: isArenaMode ? 112 : 88,
      left: '50%',
      transform: 'translateX(-50%)',
      width: isArenaMode ? 'min(72vw, 760px)' : 'min(72%, 320px)',
      pointerEvents: 'none',
    }),
    [isArenaMode],
  );

  const countdownStyle = useMemo<React.CSSProperties>(
    () => ({
      position: 'absolute',
      inset: 0,
      display: countdownLabel ? 'flex' : 'none',
      alignItems: 'center',
      justifyContent: 'center',
      pointerEvents: 'none',
      background: countdownLabel ? 'rgba(2,6,23,0.22)' : 'transparent',
    }),
    [countdownLabel],
  );

  if (cameraArenaOpen) {
    return (
      <FullScreenCvArena
        cameraError={cameraError}
        cameraStartAttempted={cameraStartAttempted}
        canvasRef={canvasRef}
        canvasStyle={canvasStyle}
        coachCue={coachCue}
        coachCueStyle={coachCueStyle}
        confidenceLabel={confidenceLabel}
        countdownLabel={countdownLabel}
        countdownStyle={countdownStyle}
        feedbackBurstKey={feedbackBurstKey}
        feedbackLabel={feedbackLabel}
        feedbackStyle={feedbackStyle}
        liveGuidanceText={liveGuidanceText}
        setupChecklist={setupChecklist}
        setupInstructionHint={setupInstructionHint}
        setupInstructionTitle={setupInstructionTitle}
        setupReadyStable={setupReadyStable}
        isCameraRunning={isCameraRunning}
        isStarting={isStarting}
        labReady={labReady}
        labState={labState}
        overlayHudStyle={overlayHudStyle}
        personalBestLabel={personalBestLabel}
        phase={phase}
        previewFrameStyle={previewFrameStyle}
        profileName={profile?.name ?? 'Player'}
        progressLabel={progress ? `Lv ${progress.level}` : 'CV Lab'}
        rotationAppliedLabel={rotationAppliedLabel}
        baseAttributes={attributes}
        qualityLabel={qualityLabel}
        readinessLabel={readinessLabel}
        result={result}
        sessionStatusLabel={sessionStatusLabel}
        showDebugCards={showDebugCards}
        showDebugFrame={showDebugFrame}
        showDebugPanels={showDebugPanels}
        showDebugSkeleton={showDebugSkeleton}
        showRotatePrompt={showRotatePrompt}
        targetDirectionLabel={targetDirectionLabel}
        timerLabel={timerLabel}
        videoDimensions={videoDimensions}
        videoRef={videoRef}
        videoStyle={videoStyle}
        viewportSize={viewportSize}
        mirrorEnabled={mirrorEnabled}
        onCloseArena={closeCameraArena}
        onExitArena={exitArena}
        onRunAgain={runAgain}
        onStartCamera={requestCameraStart}
        onStartDrill={startDrill}
        onToggleDebugFrame={() => setShowDebugFrame((previous) => !previous)}
        onToggleDebugPanels={() => setShowDebugPanels((previous) => !previous)}
        onToggleDebugSkeleton={() => setShowDebugSkeleton((previous) => !previous)}
      />
    );
  }

  return (
    <Screen>
      <SecondaryButton onPress={onBack} title="Back" />
      <Heading>{DRILL_NAME}</Heading>
      <BodyText muted>{DRILL_PURPOSE}</BodyText>
      <SectionCard>
        <Pill label="CV Lab isolated prototype" active />
        <Subheading>Ready the station</Subheading>
        <BodyText>Stand 6–10 feet back with your full body visible, then open the dedicated camera arena.</BodyText>
        <BodyText>{SETUP_INSTRUCTION}</BodyText>
        <View style={styles.buttonRow}>
          <PrimaryButton onPress={openCameraArena} title="Start camera" />
        </View>
        <View style={styles.checklist}>
          <ReadyStatusItem done label="Setup page stays scrollable until camera starts" />
          <ReadyStatusItem done label="Camera opens in a dedicated full-screen arena" />
          <ReadyStatusItem done label="Arena handles permission, readiness, drill flow, and exit" />
        </View>
      </SectionCard>
    </Screen>
  );
}

interface FullScreenCvArenaProps {
  cameraError: string | null;
  cameraStartAttempted: boolean;
  canvasRef: React.RefObject<HTMLCanvasElement | null>;
  canvasStyle: React.CSSProperties;
  coachCue: CoachCue;
  coachCueStyle: React.CSSProperties;
  confidenceLabel: string;
  countdownLabel: string | null;
  countdownStyle: React.CSSProperties;
  feedbackBurstKey: number;
  feedbackLabel: ComboFeedback;
  feedbackStyle: React.CSSProperties;
  liveGuidanceText: string;
  setupChecklist: ReturnType<typeof getSetupChecklistState>;
  setupInstructionHint: string;
  setupInstructionTitle: string;
  setupReadyStable: boolean;
  isCameraRunning: boolean;
  isStarting: boolean;
  labReady: boolean;
  labState: CvLabState;
  overlayHudStyle: React.CSSProperties;
  personalBestLabel: string;
  phase: DrillPhase;
  previewFrameStyle: React.CSSProperties;
  profileName: string;
  progressLabel: string;
  rotationAppliedLabel: string;
  baseAttributes: Record<string, number> | null;
  qualityLabel: string;
  readinessLabel: 'Ready' | 'Not ready';
  result: DrillResult | null;
  sessionStatusLabel: string;
  showDebugCards: boolean;
  showDebugFrame: boolean;
  showDebugPanels: boolean;
  showDebugSkeleton: boolean;
  showRotatePrompt: boolean;
  targetDirectionLabel: string;
  timerLabel: string;
  videoDimensions: { width: number; height: number };
  videoRef: React.RefObject<HTMLVideoElement | null>;
  videoStyle: React.CSSProperties;
  viewportSize: { width: number; height: number };
  mirrorEnabled: boolean;
  onCloseArena: () => void;
  onExitArena: () => void;
  onRunAgain: () => void;
  onStartCamera: () => void;
  onStartDrill: () => void;
  onToggleDebugFrame: () => void;
  onToggleDebugPanels: () => void;
  onToggleDebugSkeleton: () => void;
}

function FullScreenCvArena({
  cameraError,
  cameraStartAttempted,
  canvasRef,
  canvasStyle,
  coachCue,
  coachCueStyle,
  confidenceLabel,
  countdownLabel,
  countdownStyle,
  feedbackBurstKey,
  feedbackLabel,
  feedbackStyle,
  liveGuidanceText,
  setupChecklist,
  setupInstructionHint,
  setupInstructionTitle,
  setupReadyStable,
  isCameraRunning,
  isStarting,
  labReady,
  labState,
  overlayHudStyle,
  personalBestLabel,
  phase,
  previewFrameStyle,
  profileName,
  progressLabel,
  rotationAppliedLabel,
  baseAttributes,
  qualityLabel,
  readinessLabel,
  result,
  sessionStatusLabel,
  showDebugCards,
  showDebugFrame,
  showDebugPanels,
  showDebugSkeleton,
  showRotatePrompt,
  targetDirectionLabel,
  timerLabel,
  videoDimensions,
  videoRef,
  videoStyle,
  viewportSize,
  mirrorEnabled,
  onCloseArena,
  onExitArena,
  onRunAgain,
  onStartCamera,
  onStartDrill,
  onToggleDebugFrame,
  onToggleDebugPanels,
  onToggleDebugSkeleton,
}: FullScreenCvArenaProps) {
  const showSetupPanel = phase === 'setup';
  const showActiveHud = !showSetupPanel;
  const resultData = phase === 'complete' ? result : null;
  const showResultPanel = resultData !== null;
  const showCameraBootState = showSetupPanel && !isCameraRunning;
  const startButtonLabel = showCameraBootState ? (isStarting ? '…' : '↻') : '▶';
  const showRunHud = phase === 'running' || phase === 'countdown';
  const comboValue = labState.comboStreak > 0 ? `x${labState.comboStreak}` : 'x0';
  const readinessChips = [
    { done: setupChecklist.cameraReady, label: 'Camera ready' },
    { done: setupChecklist.fullLowerBodyVisible, label: 'Full lower body visible' },
    { done: setupChecklist.playerCentered, label: 'Player centered' },
    { done: setupChecklist.stanceWideEnough, label: 'Stance wide enough' },
    { done: setupChecklist.orientationReady, label: 'Orientation ready' },
  ];

  return (
    <div style={stylesWeb.fullScreenArenaRoot}>
      <div style={previewFrameStyle}>
        <video muted playsInline ref={videoRef} style={videoStyle} />
        <canvas ref={canvasRef} style={canvasStyle} />

        <div style={overlayHudStyle}>
          <div style={stylesWeb.navTopRight}>
            <IconCircleButton icon={showDebugPanels ? '🐞' : '⚙'} label={showDebugPanels ? 'Hide debug controls' : 'Show debug controls'} onPress={onToggleDebugPanels} />
            <IconCircleButton icon="✕" label={phase === 'running' ? 'End drill' : 'Exit arena'} onPress={onExitArena} tone="danger" />
          </div>
          {showActiveHud ? (
            <div style={stylesWeb.hudTopLeft}>
              <HudCard label="Reps" value={`${labState.repCount}`} subvalue={labState.score > 0 ? `${labState.score} score` : 'Live count'} accent={phase === 'running' ? 'success' : 'neutral'} />
            </div>
          ) : null}
          {showActiveHud ? (
            <div style={stylesWeb.hudTopRight}>
              <HudCard label="Timer" value={timerLabel} subvalue={phase === 'running' ? 'Work window live' : sessionStatusLabel} accent={phase === 'running' ? 'warning' : 'neutral'} />
            </div>
          ) : null}
          {showRunHud ? (
            <div style={stylesWeb.hudBottomLeft}>
              <HudCard label="Combo" value={comboValue} subvalue={labState.bestCombo > 0 ? `Best ${labState.bestCombo}` : 'Build streak'} accent={labState.comboStreak >= 2 ? 'success' : 'neutral'} />
            </div>
          ) : null}
          <div style={stylesWeb.readinessDock}>
            {showSetupPanel ? (
              <div style={stylesWeb.setupDockCard}>
                <div style={stylesWeb.readinessMeterCard}>
                  <div style={stylesWeb.readinessMeterHeader}>
                    <span style={stylesWeb.readinessMeterLabel}>Setup readiness</span>
                    <span style={stylesWeb.readinessMeterValue}>{setupChecklist.progressCount}/{setupChecklist.totalCount} ready</span>
                  </div>
                  <div style={stylesWeb.readinessMeterTrack}>
                    <div
                      style={{
                        ...stylesWeb.readinessMeterFill,
                        width: `${(setupChecklist.progressCount / setupChecklist.totalCount) * 100}%`,
                      }}
                    />
                  </div>
                </div>
                <div style={stylesWeb.readinessChipRow}>
                  {readinessChips.map((chip) => (
                    <ReadyChip key={chip.label} done={chip.done} label={chip.label} />
                  ))}
                </div>
                <div style={stylesWeb.startDock}>
                  {showCameraBootState ? (
                    <div style={stylesWeb.bootStatusCard}>
                      <div style={stylesWeb.bootStatusTitle}>{isStarting ? 'Camera starting…' : cameraStartAttempted ? 'Waiting for camera…' : 'Opening arena…'}</div>
                      <div style={stylesWeb.bootStatusBody}>{cameraError ?? 'Allow camera access to begin.'}</div>
                    </div>
                  ) : (
                    <div style={stylesWeb.guidanceDock}>
                      <div style={stylesWeb.guidanceTitle}>{setupInstructionTitle}</div>
                      <div style={stylesWeb.guidanceBody}>{setupInstructionHint}</div>
                      <div style={stylesWeb.guidanceFooter}>{setupReadyStable ? 'Start is unlocked.' : 'Start unlocks when all five setup checks are ready.'}</div>
                    </div>
                  )}
                  <Pressable
                    accessibilityLabel={showCameraBootState ? (isStarting ? 'Starting camera' : 'Retry camera') : labReady ? 'Start drill' : 'Start drill disabled until ready'}
                    disabled={showCameraBootState ? isStarting : !labReady}
                    onPress={showCameraBootState ? onStartCamera : onStartDrill}
                    style={[
                      styles.floatingPlayButton,
                      styles.compactPlayButton,
                      (showCameraBootState ? isStarting : !labReady) ? styles.floatingPlayButtonDisabled : null,
                    ]}
                  >
                    <Text style={styles.floatingPlayButtonText}>{startButtonLabel}</Text>
                  </Pressable>
                </div>
              </div>
            ) : null}
          </div>
        </div>

        <div key={feedbackBurstKey} style={feedbackStyle}>
          <div style={stylesWeb.feedbackBubble}>
            <div style={stylesWeb.feedbackPlus}>+1</div>
            <div style={stylesWeb.feedbackGoodMove}>{feedbackLabel}</div>
          </div>
        </div>

        {showActiveHud ? (
          <div style={coachCueStyle}>
            <CoachCueOverlay cue={coachCue} />
          </div>
        ) : null}

        {showRotatePrompt ? (
          <div style={stylesWeb.rotatePromptWrap}>
            <div style={stylesWeb.rotatePromptCard}>
              <div style={stylesWeb.rotatePromptIcon}>↻</div>
              <div style={stylesWeb.rotatePromptTitle}>{ROTATE_PROMPT}</div>
              <div style={stylesWeb.rotatePromptBody}>{ROTATE_PROMPT_HINT}</div>
            </div>
          </div>
        ) : null}

        <div style={countdownStyle}>
          {countdownLabel ? <div style={stylesWeb.countdownText}>{countdownLabel}</div> : null}
        </div>
      </div>

      {showResultPanel ? (
        <div style={stylesWeb.bottomPanelWrap}>
          <SectionCard style={styles.arenaPanelCard}>
            <Pill label={resultData!.isPersonalBest ? 'New personal best' : 'Run complete'} active={resultData!.isPersonalBest} />
            <Subheading>Score screen</Subheading>
            <View style={styles.metricsGrid}>
              <MetricCard label="Total reps" value={`${resultData!.reps}`} tone={resultData!.reps > 0 ? 'success' : 'neutral'} />
              <MetricCard label="Best combo" value={`x${resultData!.bestCombo}`} tone={resultData!.bestCombo >= 2 ? 'success' : 'neutral'} />
              <MetricCard label="Final score" value={`${resultData!.score}`} tone={resultData!.score > 0 ? 'success' : 'neutral'} />
              <MetricCard label="Status" value={resultData!.completionStatus} tone={resultData!.reps > 0 ? 'success' : 'neutral'} />
            </View>
            <BodyText>{resultData!.summaryLine}</BodyText>
            <BodyText muted>Personal best: {resultData!.personalBest.reps} reps • {resultData!.personalBest.score} score • best combo x{resultData!.personalBest.bestCombo}</BodyText>
            <View style={styles.buttonRow}>
              <PrimaryButton onPress={onRunAgain} title="Run it again" />
              <SecondaryButton onPress={onCloseArena} title="Exit to setup" />
            </View>
          </SectionCard>

          <RewardSummaryCard
            profileName={profileName}
            rewardTitle={resultData!.rewardTitle}
            reps={resultData!.reps}
            score={resultData!.score}
            bestCombo={resultData!.bestCombo}
            isPersonalBest={resultData!.isPersonalBest}
            progressLabel={progressLabel}
            baseAttributes={baseAttributes}
          />
        </div>
      ) : null}

      {showDebugCards ? (
        <div style={stylesWeb.debugPanelWrap}>
          <SectionCard style={styles.arenaPanelCard}>
            <Subheading>Debug overlay</Subheading>
            <BodyText>{liveGuidanceText}</BodyText>
            <BodyText muted>Live cue: {coachCue}</BodyText>
            <BodyText muted>Current target: {targetDirectionLabel}</BodyText>
            <BodyText muted>Personal best: {personalBestLabel}</BodyText>
            <View style={styles.toggleRow}>
              <DebugToggle active={showDebugSkeleton} label={showDebugSkeleton ? '🐞 Skeleton' : '🐞 Skeleton off'} onPress={onToggleDebugSkeleton} />
              <DebugToggle active={showDebugFrame} label={showDebugFrame ? '⚙ Frame' : '⚙ Frame off'} onPress={onToggleDebugFrame} />
            </View>
            <View style={styles.metricsGrid}>
              <MetricCard label="Camera" value={isCameraRunning ? 'Live' : 'Offline'} tone={isCameraRunning ? 'success' : 'neutral'} />
              <MetricCard label="Readiness" value={readinessLabel} tone={setupChecklist.ready ? 'success' : 'neutral'} />
              <MetricCard label="Pose" value={labState.poseDetected ? 'Locked' : 'Searching'} tone={labState.poseDetected ? 'success' : 'neutral'} />
              <MetricCard label="Lower body" value={labState.lowerBodyVisible ? 'Visible' : 'Missing'} tone={labState.lowerBodyVisible ? 'success' : 'neutral'} />
              <MetricCard label="Confidence" value={confidenceLabel} tone={labState.quality === 'good' ? 'success' : 'neutral'} />
              <MetricCard label="Phase" value={phase.toUpperCase()} tone={phase === 'running' ? 'success' : 'neutral'} />
              <MetricCard label="Hips visible" value={getVisibleLabel(labState.hipsVisible)} tone={labState.hipsVisible ? 'success' : 'neutral'} />
              <MetricCard label="Knees visible" value={getVisibleLabel(labState.kneesVisible)} tone={labState.kneesVisible ? 'success' : 'neutral'} />
              <MetricCard label="Ankles visible" value={getVisibleLabel(labState.anklesVisible)} tone={labState.anklesVisible ? 'success' : 'neutral'} />
              <MetricCard label="Current zone" value={labState.zone.toUpperCase()} tone="neutral" />
              <MetricCard label="Quality" value={qualityLabel} tone={labState.quality === 'good' ? 'success' : 'neutral'} />
              <MetricCard label="Last direction" value={labState.lastDirection ?? '—'} tone="neutral" />
              <MetricCard label="Stance width" value={`${(labState.stanceWidth * 100).toFixed(0)}%`} tone="neutral" />
              <MetricCard label="Hip center" value={labState.bodyCenterX === null ? '—' : labState.bodyCenterX.toFixed(2)} tone="neutral" />
              <MetricCard label="Viewport" value={`${isLandscapeViewportLabel(viewportSize)} • ${viewportSize.width}×${viewportSize.height}`} tone="neutral" />
              <MetricCard label="Video" value={videoDimensions.width > 0 && videoDimensions.height > 0 ? `${videoDimensions.width}×${videoDimensions.height}` : '—'} tone="neutral" />
              <MetricCard label="Mirror" value={mirrorEnabled ? 'On' : 'Off'} tone="neutral" />
              <MetricCard label="Rotation" value={rotationAppliedLabel} tone="neutral" />
            </View>
          </SectionCard>
        </div>
      ) : null}
    </div>
  );
}

function ReadyStatusItem({ done, label }: { done: boolean; label: string }) {
  return (
    <View style={[styles.readyItem, done ? styles.readyItemDone : null]}>
      <View style={[styles.readyDot, done ? styles.readyDotDone : null]} />
      <BodyText>{label}</BodyText>
    </View>
  );
}

function ReadyChip({ done, label }: { done: boolean; label: string }) {
  return (
    <div style={done ? stylesWeb.readyChipDone : stylesWeb.readyChipIdle}>
      <span style={stylesWeb.readyChipIcon}>{done ? '●' : '○'}</span>
      <span style={stylesWeb.readyChipLabel}>{label}</span>
    </div>
  );
}

function IconCircleButton({
  icon,
  label,
  onPress,
  tone = 'neutral',
}: {
  icon: string;
  label: string;
  onPress: () => void;
  tone?: 'neutral' | 'danger';
}) {
  return (
    <Pressable accessibilityLabel={label} onPress={onPress} style={[styles.iconCircleButton, tone === 'danger' ? styles.iconCircleButtonDanger : null]}>
      <Text style={styles.iconCircleButtonText}>{icon}</Text>
    </Pressable>
  );
}

function RewardSummaryCard({
  profileName,
  rewardTitle,
  reps,
  score,
  bestCombo,
  isPersonalBest,
  progressLabel,
  baseAttributes,
}: {
  profileName: string;
  rewardTitle: string;
  reps: number;
  score: number;
  bestCombo: number;
  isPersonalBest: boolean;
  progressLabel: string;
  baseAttributes: Record<string, number> | null;
}) {
  const agilityBoost = reps >= 6 ? 2 : 1;
  const staminaBoost = score >= 300 ? 2 : 1;
  const reactionBoost = bestCombo >= 3 ? 2 : 1;

  return (
    <SectionCard style={styles.rewardCard}>
      <View style={styles.rewardHeader}>
        <View style={styles.rewardIdentity}>
          <Text style={styles.rewardName}>{profileName}</Text>
          <Text style={styles.rewardSubtitle}>{rewardTitle} • Magical Drill Engine</Text>
        </View>
        <Pill label={progressLabel} active />
      </View>

      <View style={styles.rewardStatsRow}>
        <View style={styles.rewardStatBox}>
          <Text style={styles.rewardStatValue}>{reps}</Text>
          <Text style={styles.rewardStatLabel}>Reps</Text>
        </View>
        <View style={styles.rewardStatBox}>
          <Text style={styles.rewardStatValue}>{score}</Text>
          <Text style={styles.rewardStatLabel}>Score</Text>
        </View>
        <View style={styles.rewardStatBox}>
          <Text style={styles.rewardStatValue}>x{bestCombo}</Text>
          <Text style={styles.rewardStatLabel}>Best combo</Text>
        </View>
      </View>

      <View style={styles.rewardGrid}>
        <RewardAttributeTile label="Agility" value={`+${agilityBoost}`} />
        <RewardAttributeTile label="Stamina" value={`+${staminaBoost}`} />
        <RewardAttributeTile label="Reaction" value={`+${reactionBoost}`} />
        <RewardAttributeTile label="Engine" value={reps >= 6 ? 'UP' : 'LIVE'} />
        <RewardAttributeTile label="Match-readiness" value={score >= 300 ? 'HIGH' : 'BUILD'} />
        <RewardAttributeTile label="Card note" value={isPersonalBest ? 'PB' : 'LOCKED'} />
      </View>

      <Text style={styles.rewardFootnote}>
        {baseAttributes ? `Base agility ${baseAttributes.agility} • base stamina ${baseAttributes.stamina} • base reaction ${baseAttributes.reaction}` : 'Reward summary only — CV Lab stays isolated from mission progression.'}
      </Text>
    </SectionCard>
  );
}

function RewardAttributeTile({ label, value }: { label: string; value: string }) {
  return (
    <View style={styles.rewardTile}>
      <Text style={styles.rewardTileLabel}>{label}</Text>
      <Text style={styles.rewardTileValue}>{value}</Text>
    </View>
  );
}

function MetricCard({
  label,
  value,
  tone,
}: {
  label: string;
  value: string;
  tone: 'success' | 'neutral';
}) {
  return (
    <SectionCard style={[styles.metricCard, tone === 'success' ? styles.metricCardSuccess : null]}>
      <BodyText muted>{label}</BodyText>
      <Subheading>{value}</Subheading>
    </SectionCard>
  );
}

function DebugToggle({ active, label, onPress }: { active: boolean; label: string; onPress: () => void }) {
  return (
    <Pressable onPress={onPress} style={[styles.debugToggle, active ? styles.debugToggleActive : null]}>
      <Text style={[styles.debugToggleText, active ? styles.debugToggleTextActive : null]}>{label}</Text>
    </Pressable>
  );
}

function HudCard({
  label,
  value,
  subvalue,
  accent,
}: {
  label: string;
  value: string;
  subvalue?: string;
  accent: 'success' | 'neutral' | 'warning';
}) {
  return (
    <div style={getHudCardStyle(accent)}>
      <div style={stylesWeb.hudLabel}>{label}</div>
      <div style={stylesWeb.hudValue}>{value}</div>
      {subvalue ? <div style={stylesWeb.hudSubvalue}>{subvalue}</div> : null}
    </div>
  );
}

function CoachCueOverlay({ cue }: { cue: CoachCue }) {
  return (
    <div style={getCoachCueStyle(cue)}>
      <div style={stylesWeb.coachCueEyebrow}>Coach cue</div>
      <div style={stylesWeb.coachCueText}>{cue}</div>
    </div>
  );
}

function getVisibleLabel(isVisible: boolean) {
  return isVisible ? 'Yes' : 'No';
}

function isLandscapeViewportLabel(viewportSize: { width: number; height: number }) {
  return viewportSize.width >= viewportSize.height ? 'Landscape' : 'Portrait';
}

function getConfidenceLabel(confidence: number, quality: PoseQualityState) {
  if (quality === 'missing') {
    return 'No pose';
  }
  if (confidence >= 0.72) {
    return 'High';
  }
  if (confidence >= 0.5) {
    return 'Medium';
  }
  return 'Low';
}

function getCoachCue({
  phase,
  quality,
  zone,
  lastDirection,
  readyState,
}: {
  phase: DrillPhase;
  quality: PoseQualityState;
  zone: ShuffleZone;
  lastDirection: ShuffleDirection;
  readyState: DrillReadyState;
}): CoachCue {
  if (phase === 'setup' || phase === 'countdown') {
    return readyState.inStartZone ? 'Return to center' : 'Return to center';
  }
  if (phase === 'complete') {
    return 'Return to center';
  }
  if (quality === 'missing' || quality === 'low' || zone === 'transition') {
    return 'Return to center';
  }
  if (zone === 'left') {
    return 'Drive right';
  }
  if (zone === 'right') {
    return 'Drive left';
  }
  if (lastDirection === 'left-to-right') {
    return 'Drive left';
  }
  return 'Drive right';
}

function getTargetDirectionLabel(cue: CoachCue) {
  if (cue === 'Drive left') {
    return 'Left';
  }
  if (cue === 'Drive right') {
    return 'Right';
  }
  return 'Center';
}

function getSessionStatusLabel({
  isCameraRunning,
  isStarting,
  hasError,
  readinessLabel,
  phase,
}: {
  isCameraRunning: boolean;
  isStarting: boolean;
  hasError: boolean;
  readinessLabel: 'Ready' | 'Not ready';
  phase: DrillPhase;
}) {
  if (hasError) {
    return 'Camera issue';
  }
  if (isStarting) {
    return 'Starting';
  }
  if (!isCameraRunning) {
    return 'Camera idle';
  }
  if (phase === 'countdown') {
    return 'Countdown';
  }
  if (phase === 'running') {
    return 'Drill live';
  }
  if (phase === 'complete') {
    return 'Score screen';
  }
  return readinessLabel;
}

function formatDuration(elapsedMs: number) {
  const totalSeconds = Math.max(0, Math.ceil(elapsedMs / 1000));
  const minutes = Math.floor(totalSeconds / 60);
  const seconds = totalSeconds % 60;
  return `${minutes}:${seconds.toString().padStart(2, '0')}`;
}

function getCueTargetSide(cue: CoachCue): ArenaTargetSide {
  if (cue === 'Drive left') {
    return 'left';
  }
  if (cue === 'Drive right') {
    return 'right';
  }
  return 'center';
}

function getHitTargetSide(direction: ShuffleDirection): ArenaTargetSide | null {
  if (direction === 'left-to-right') {
    return 'right';
  }
  if (direction === 'right-to-left') {
    return 'left';
  }
  return null;
}

function getZoneHighlightAlpha(side: ArenaTargetSide, zone: ShuffleZone, targetSide: ArenaTargetSide) {
  if (side === targetSide) {
    return zone === side ? 0.34 : 0.24;
  }
  if (side === 'center' && zone === 'center') {
    return 0.28;
  }
  if (zone === side) {
    return 0.18;
  }
  return 0.1;
}

function drawArenaFloor(context: CanvasRenderingContext2D, width: number, height: number) {
  const floorTop = height * 0.57;
  const floorGradient = context.createLinearGradient(0, floorTop, 0, height);
  floorGradient.addColorStop(0, 'rgba(15, 23, 42, 0.02)');
  floorGradient.addColorStop(0.24, 'rgba(8, 47, 73, 0.16)');
  floorGradient.addColorStop(0.62, 'rgba(15, 118, 110, 0.26)');
  floorGradient.addColorStop(1, 'rgba(2, 132, 199, 0.08)');
  context.fillStyle = floorGradient;
  context.fillRect(0, floorTop, width, height - floorTop);

  context.save();
  context.strokeStyle = 'rgba(226, 232, 240, 0.14)';
  context.lineWidth = Math.max(2, width * 0.0022);
  context.beginPath();
  context.moveTo(width * 0.5, floorTop);
  context.lineTo(width * 0.18, height);
  context.moveTo(width * 0.5, floorTop);
  context.lineTo(width * 0.82, height);
  context.stroke();

  for (let index = 0; index < 5; index += 1) {
    const t = index / 4;
    const y = floorTop + ((height - floorTop) * (t ** 1.16));
    const inset = width * (0.07 + (0.22 * (1 - t)));
    context.beginPath();
    context.moveTo(inset, y);
    context.lineTo(width - inset, y);
    context.strokeStyle = index === 2 ? 'rgba(248, 250, 252, 0.26)' : 'rgba(226, 232, 240, 0.12)';
    context.stroke();
  }
  context.restore();
}

function drawTargetZone(
  context: CanvasRenderingContext2D,
  params: {
    x: number;
    width: number;
    top: number;
    height: number;
    label: string;
    color: string;
    isActive: boolean;
    isOccupied: boolean;
  },
) {
  const { x, width, top, height, label, color, isActive, isOccupied } = params;
  const zoneGradient = context.createLinearGradient(0, top, 0, top + height);
  zoneGradient.addColorStop(0, isActive ? `${color}${isOccupied ? '70' : '55'}` : `${color}24`);
  zoneGradient.addColorStop(1, 'rgba(15, 23, 42, 0.02)');

  context.save();
  context.fillStyle = zoneGradient;
  context.fillRect(x, top, width, height);
  context.strokeStyle = isActive ? 'rgba(248, 250, 252, 0.68)' : 'rgba(226, 232, 240, 0.22)';
  context.lineWidth = Math.max(3, context.canvas.width * 0.0032);
  context.setLineDash(isActive ? [] : [14, 12]);
  context.strokeRect(x, top, width, height);
  context.setLineDash([]);

  const pillWidth = Math.min(width * 0.74, context.canvas.width * 0.19);
  const pillHeight = Math.max(34, context.canvas.height * 0.08);
  const pillX = x + ((width - pillWidth) / 2);
  const pillY = top + (context.canvas.height * 0.045);
  const pillGradient = context.createLinearGradient(0, pillY, 0, pillY + pillHeight);
  pillGradient.addColorStop(0, isActive ? 'rgba(15, 23, 42, 0.92)' : 'rgba(15, 23, 42, 0.68)');
  pillGradient.addColorStop(1, isActive ? 'rgba(30, 41, 59, 0.88)' : 'rgba(30, 41, 59, 0.56)');
  context.fillStyle = pillGradient;
  context.beginPath();
  context.roundRect(pillX, pillY, pillWidth, pillHeight, pillHeight / 2);
  context.fill();
  context.strokeStyle = isActive ? 'rgba(248, 250, 252, 0.36)' : 'rgba(148, 163, 184, 0.2)';
  context.lineWidth = 2;
  context.stroke();

  context.shadowColor = 'rgba(15, 23, 42, 0.5)';
  context.shadowBlur = 14;
  context.fillStyle = '#f8fafc';
  context.font = `900 ${Math.round(context.canvas.width * 0.024)}px Inter, sans-serif`;
  context.textAlign = 'center';
  context.textBaseline = 'middle';
  context.fillText(label, x + (width / 2), pillY + (pillHeight / 2) + 1);
  context.restore();
}

function drawDirectionalArrow(
  context: CanvasRenderingContext2D,
  params: {
    side: ArenaTargetSide;
    centerX: number;
    baseY: number;
    width: number;
    color: string;
  },
) {
  if (params.side === 'center') {
    context.save();
    context.fillStyle = 'rgba(248, 250, 252, 0.82)';
    context.font = `900 ${Math.round(context.canvas.width * 0.03)}px Inter, sans-serif`;
    context.textAlign = 'center';
    context.fillText('RESET', params.centerX, params.baseY);
    context.restore();
    return;
  }

  const direction = params.side === 'left' ? -1 : 1;
  const tailLength = params.width * 0.12;
  const headSize = params.width * 0.034;
  const startX = params.centerX - (direction * tailLength * 0.5);
  const endX = params.centerX + (direction * tailLength * 0.5);

  context.save();
  context.strokeStyle = params.color;
  context.fillStyle = params.color;
  context.lineCap = 'round';
  context.lineWidth = Math.max(8, params.width * 0.008);
  context.shadowColor = params.color;
  context.shadowBlur = 18;
  context.beginPath();
  context.moveTo(startX, params.baseY);
  context.lineTo(endX, params.baseY);
  context.stroke();
  context.beginPath();
  context.moveTo(endX, params.baseY);
  context.lineTo(endX - (direction * headSize), params.baseY - headSize * 0.68);
  context.lineTo(endX - (direction * headSize), params.baseY + headSize * 0.68);
  context.closePath();
  context.fill();
  context.restore();
}

function drawZoneGlow(
  context: CanvasRenderingContext2D,
  params: { x: number; width: number; height: number; color: string; edge: 'left' | 'right' },
) {
  const gradient = context.createLinearGradient(
    params.edge === 'left' ? 0 : params.x,
    0,
    params.edge === 'left' ? params.x + params.width : context.canvas.width,
    0,
  );

  if (params.edge === 'left') {
    gradient.addColorStop(0, params.color);
    gradient.addColorStop(1, 'rgba(15, 23, 42, 0)');
  } else {
    gradient.addColorStop(0, 'rgba(15, 23, 42, 0)');
    gradient.addColorStop(1, params.color);
  }

  context.fillStyle = gradient;
  context.fillRect(params.x, 0, params.width, params.height);
}

function drawCone(
  context: CanvasRenderingContext2D,
  x: number,
  y: number,
  params: { isActive: boolean; hitFlash: boolean; accent: 'orange' | 'gold' | 'blue' },
) {
  const scale = params.isActive ? 1.82 : 1.54;
  const height = 156 * scale;
  const width = 88 * scale;
  const baseWidth = 142 * scale;
  const baseHeight = 24 * scale;
  const glowColor = params.accent === 'blue' ? 'rgba(56, 189, 248, 0.88)' : params.accent === 'gold' ? 'rgba(250, 204, 21, 0.92)' : 'rgba(249, 115, 22, 0.82)';

  context.save();
  context.translate(x, y);

  context.fillStyle = 'rgba(2, 6, 23, 0.42)';
  context.beginPath();
  context.ellipse(0, 14 * scale, baseWidth * 0.62, baseHeight, 0, 0, Math.PI * 2);
  context.fill();

  if (params.isActive || params.hitFlash) {
    context.strokeStyle = params.hitFlash ? 'rgba(255,255,255,0.92)' : glowColor;
    context.lineWidth = params.hitFlash ? 10 * scale : 8 * scale;
    context.shadowColor = glowColor;
    context.shadowBlur = params.hitFlash ? 36 : 26;
    context.beginPath();
    context.ellipse(0, 8 * scale, baseWidth * 0.72, baseHeight * 1.24, 0, 0, Math.PI * 2);
    context.stroke();
  }

  context.shadowColor = params.isActive ? glowColor : 'rgba(249, 115, 22, 0.42)';
  context.shadowBlur = params.isActive ? 30 : 18;
  context.shadowOffsetY = 0;

  const bodyGradient = context.createLinearGradient(0, -height, 0, 0);
  bodyGradient.addColorStop(0, params.isActive ? '#ffd56b' : '#ffb347');
  bodyGradient.addColorStop(0.18, '#ff9a3d');
  bodyGradient.addColorStop(0.66, '#f97316');
  bodyGradient.addColorStop(1, '#c2410c');
  context.fillStyle = bodyGradient;
  context.beginPath();
  context.moveTo(0, -height);
  context.bezierCurveTo(-width * 0.04, -height * 0.76, -width * 0.18, -height * 0.42, -width * 0.5, -12 * scale);
  context.lineTo(-baseWidth / 2, 0);
  context.lineTo(baseWidth / 2, 0);
  context.lineTo(width * 0.5, -12 * scale);
  context.bezierCurveTo(width * 0.18, -height * 0.42, width * 0.04, -height * 0.76, 0, -height);
  context.closePath();
  context.fill();

  context.shadowBlur = 0;
  context.strokeStyle = 'rgba(255,255,255,0.18)';
  context.lineWidth = 2.5 * scale;
  context.stroke();

  const highlightGradient = context.createLinearGradient(-width * 0.3, -height * 0.92, width * 0.22, -height * 0.18);
  highlightGradient.addColorStop(0, 'rgba(255,255,255,0.54)');
  highlightGradient.addColorStop(1, 'rgba(255,255,255,0)');
  context.fillStyle = highlightGradient;
  context.beginPath();
  context.moveTo(-width * 0.14, -height * 0.88);
  context.quadraticCurveTo(-width * 0.34, -height * 0.46, -width * 0.18, -height * 0.12);
  context.lineTo(-width * 0.02, -height * 0.12);
  context.quadraticCurveTo(-width * 0.16, -height * 0.46, -width * 0.02, -height * 0.86);
  context.closePath();
  context.fill();

  context.fillStyle = 'rgba(255,255,255,0.96)';
  context.beginPath();
  context.roundRect(-width * 0.39, -height * 0.7, width * 0.78, 11 * scale, 6 * scale);
  context.fill();
  context.beginPath();
  context.roundRect(-width * 0.44, -height * 0.44, width * 0.88, 13 * scale, 6 * scale);
  context.fill();

  context.fillStyle = 'rgba(15, 23, 42, 0.2)';
  context.beginPath();
  context.roundRect(-baseWidth * 0.53, -2 * scale, baseWidth * 1.06, 12 * scale, 8 * scale);
  context.fill();

  context.fillStyle = 'rgba(248, 250, 252, 0.82)';
  context.font = `900 ${Math.round(22 * scale)}px Inter, sans-serif`;
  context.textAlign = 'center';
  context.textBaseline = 'middle';
  context.fillText(params.accent === 'blue' ? 'L' : 'R', 0, -height * 0.22);

  context.restore();
}

function getHudCardStyle(accent: 'success' | 'neutral' | 'warning'): React.CSSProperties {
  if (accent === 'success') {
    return stylesWeb.hudCardSuccess;
  }
  if (accent === 'warning') {
    return stylesWeb.hudCardWarning;
  }
  return stylesWeb.hudCardNeutral;
}

function getCoachCueStyle(cue: CoachCue): React.CSSProperties {
  if (cue === 'Drive left') {
    return stylesWeb.coachCueBlue;
  }
  if (cue === 'Drive right') {
    return stylesWeb.coachCueGold;
  }
  return stylesWeb.coachCueNeutral;
}

const styles = StyleSheet.create({
  buttonRow: {
    gap: 12,
  },
  checklist: {
    gap: 8,
  },
  readyItem: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 10,
    borderRadius: 14,
    backgroundColor: '#f8fafc',
    paddingHorizontal: 12,
    paddingVertical: 10,
  },
  readyItemDone: {
    backgroundColor: '#ecfdf5',
  },
  readyDot: {
    width: 10,
    height: 10,
    borderRadius: 999,
    backgroundColor: '#94a3b8',
  },
  readyDotDone: {
    backgroundColor: '#16a34a',
  },
  previewHeaderRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    gap: 12,
    flexWrap: 'wrap',
  },
  toggleRow: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 10,
  },
  debugToggle: {
    minHeight: 34,
    borderRadius: 999,
    borderWidth: 1,
    borderColor: '#cbd5e1',
    backgroundColor: '#f8fafc',
    paddingHorizontal: 12,
    justifyContent: 'center',
  },
  debugToggleActive: {
    backgroundColor: '#0f172a',
    borderColor: '#0f172a',
  },
  debugToggleText: {
    fontSize: 13,
    fontWeight: '700',
    color: '#334155',
  },
  debugToggleTextActive: {
    color: '#f8fafc',
  },
  metricsGrid: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 12,
  },
  metricCard: {
    backgroundColor: '#ffffff',
    minWidth: 160,
    flexGrow: 1,
  },
  metricCardSuccess: {
    borderColor: '#22c55e',
    backgroundColor: '#f0fdf4',
  },
  arenaPanelCard: {
    backgroundColor: 'rgba(15, 23, 42, 0.94)',
    borderColor: 'rgba(148, 163, 184, 0.28)',
    width: '100%',
    maxWidth: 760,
  },
  iconCircleButton: {
    width: 42,
    height: 42,
    borderRadius: 999,
    alignItems: 'center',
    justifyContent: 'center',
    backgroundColor: 'rgba(15, 23, 42, 0.84)',
    borderWidth: 1,
    borderColor: 'rgba(248, 250, 252, 0.18)',
    shadowColor: '#0f172a',
    shadowOpacity: 0.28,
    shadowRadius: 18,
    shadowOffset: { width: 0, height: 10 },
  },
  iconCircleButtonDanger: {
    backgroundColor: 'rgba(127, 29, 29, 0.9)',
    borderColor: 'rgba(254, 202, 202, 0.24)',
  },
  iconCircleButtonText: {
    color: '#f8fafc',
    fontSize: 18,
    fontWeight: '800',
  },
  compactPlayButton: {
    width: 62,
    height: 62,
    shadowRadius: 18,
    shadowOffset: { width: 0, height: 10 },
  },
  floatingPlayButton: {
    width: 78,
    height: 78,
    borderRadius: 999,
    alignItems: 'center',
    justifyContent: 'center',
    backgroundColor: '#facc15',
    borderWidth: 1,
    borderColor: 'rgba(15, 23, 42, 0.2)',
    shadowColor: '#f59e0b',
    shadowOpacity: 0.34,
    shadowRadius: 22,
    shadowOffset: { width: 0, height: 12 },
  },
  floatingPlayButtonDisabled: {
    opacity: 0.56,
  },
  floatingPlayButtonText: {
    color: '#0f172a',
    fontSize: 28,
    fontWeight: '900',
  },
  rewardCard: {
    backgroundColor: '#0f172a',
    borderColor: '#1e293b',
  },
  rewardHeader: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'flex-start',
    gap: 12,
  },
  rewardIdentity: {
    flex: 1,
    gap: 4,
  },
  rewardName: {
    fontSize: 24,
    fontWeight: '800',
    color: '#f8fafc',
  },
  rewardSubtitle: {
    fontSize: 14,
    color: '#cbd5e1',
  },
  rewardStatsRow: {
    flexDirection: 'row',
    gap: 12,
  },
  rewardStatBox: {
    flex: 1,
    borderRadius: 16,
    backgroundColor: '#1e293b',
    padding: 12,
    alignItems: 'center',
  },
  rewardStatValue: {
    fontSize: 22,
    fontWeight: '800',
    color: '#f8fafc',
  },
  rewardStatLabel: {
    fontSize: 12,
    color: '#cbd5e1',
  },
  rewardGrid: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 10,
  },
  rewardTile: {
    width: '47%',
    borderRadius: 14,
    backgroundColor: '#1e293b',
    padding: 12,
  },
  rewardTileLabel: {
    fontSize: 12,
    color: '#cbd5e1',
  },
  rewardTileValue: {
    marginTop: 4,
    fontSize: 20,
    fontWeight: '800',
    color: '#f8fafc',
  },
  rewardFootnote: {
    fontSize: 12,
    color: '#94a3b8',
  },
});

const stylesWeb: Record<string, React.CSSProperties> = {
  fullScreenArenaRoot: {
    position: 'fixed',
    inset: 0,
    width: '100vw',
    height: '100dvh',
    background: '#020617',
    zIndex: 9999,
    overflow: 'hidden',
  },
  bottomPanelWrap: {
    position: 'absolute',
    left: '50%',
    bottom: '20px',
    transform: 'translateX(-50%)',
    width: 'min(92vw, 860px)',
    display: 'flex',
    flexDirection: 'column',
    gap: '12px',
    zIndex: 10001,
  },
  debugPanelWrap: {
    position: 'absolute',
    right: '20px',
    top: '84px',
    width: 'min(92vw, 520px)',
    zIndex: 10001,
  },
  navTopLeft: {
    position: 'absolute',
    top: '20px',
    left: '20px',
    display: 'flex',
    gap: '12px',
    pointerEvents: 'auto',
  },
  navTopRight: {
    position: 'absolute',
    top: '20px',
    right: '20px',
    display: 'flex',
    flexDirection: 'row',
    gap: '12px',
    pointerEvents: 'auto',
  },
  hudCardNeutral: {
    borderRadius: 18,
    padding: '12px 14px',
    background: 'rgba(15, 23, 42, 0.66)',
    border: '1px solid rgba(255,255,255,0.12)',
    backdropFilter: 'blur(12px)',
    boxShadow: '0 12px 28px rgba(15, 23, 42, 0.22)',
    color: '#f8fafc',
  },
  hudCardSuccess: {
    borderRadius: 18,
    padding: '12px 14px',
    background: 'rgba(22, 163, 74, 0.74)',
    border: '1px solid rgba(187, 247, 208, 0.5)',
    backdropFilter: 'blur(12px)',
    boxShadow: '0 12px 28px rgba(22, 163, 74, 0.24)',
    color: '#f8fafc',
  },
  hudCardWarning: {
    borderRadius: 18,
    padding: '12px 14px',
    background: 'rgba(245, 158, 11, 0.76)',
    border: '1px solid rgba(254, 240, 138, 0.5)',
    backdropFilter: 'blur(12px)',
    boxShadow: '0 12px 28px rgba(245, 158, 11, 0.26)',
    color: '#0f172a',
  },
  hudLabel: {
    fontSize: 11,
    fontWeight: 800,
    textTransform: 'uppercase',
    letterSpacing: '0.08em',
    opacity: 0.82,
  },
  hudValue: {
    marginTop: 6,
    fontSize: 32,
    fontWeight: 800,
    lineHeight: 1.05,
  },
  hudSubvalue: {
    marginTop: 6,
    fontSize: 12,
    fontWeight: 600,
    opacity: 0.88,
  },
  hudTopLeft: {
    position: 'absolute',
    top: '88px',
    left: '20px',
    width: 'min(22vw, 220px)',
    minWidth: '140px',
  },
  hudTopRight: {
    position: 'absolute',
    top: '88px',
    right: '20px',
    width: 'min(22vw, 220px)',
    minWidth: '140px',
  },
  hudBottomLeft: {
    position: 'absolute',
    left: '20px',
    bottom: '20px',
    width: 'min(24vw, 240px)',
    minWidth: '150px',
  },
  hudBottomRight: {
    position: 'absolute',
    right: '20px',
    bottom: '20px',
    width: 'min(28vw, 300px)',
    minWidth: '170px',
  },
  readinessDock: {
    position: 'absolute',
    right: '16px',
    bottom: '22px',
    display: 'flex',
    flexDirection: 'column',
    alignItems: 'stretch',
    width: 'min(420px, calc(100vw - 32px))',
    pointerEvents: 'none',
  },
  setupDockCard: {
    display: 'flex',
    flexDirection: 'column',
    gap: '10px',
    padding: '14px',
    borderRadius: '22px',
    background: 'rgba(15, 23, 42, 0.76)',
    border: '1px solid rgba(148, 163, 184, 0.18)',
    backdropFilter: 'blur(14px)',
    boxShadow: '0 20px 48px rgba(15, 23, 42, 0.32)',
    pointerEvents: 'auto',
  },
  readinessMeterCard: {
    width: '100%',
    borderRadius: '16px',
    padding: '10px 12px',
    background: 'rgba(2, 6, 23, 0.34)',
    border: '1px solid rgba(148, 163, 184, 0.14)',
    color: '#f8fafc',
  },
  readinessMeterHeader: {
    display: 'flex',
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    gap: '12px',
  },
  readinessMeterLabel: {
    fontSize: '12px',
    fontWeight: 800,
    textTransform: 'uppercase',
    letterSpacing: '0.08em',
    color: '#cbd5e1',
  },
  readinessMeterValue: {
    fontSize: '13px',
    fontWeight: 800,
    color: '#f8fafc',
  },
  readinessMeterTrack: {
    marginTop: '10px',
    width: '100%',
    height: '10px',
    borderRadius: '999px',
    background: 'rgba(30, 41, 59, 0.95)',
    overflow: 'hidden',
  },
  readinessMeterFill: {
    height: '100%',
    borderRadius: '999px',
    background: 'linear-gradient(90deg, rgba(56,189,248,0.96), rgba(34,197,94,0.96))',
    transition: 'width 180ms ease',
  },
  readinessChipRow: {
    display: 'flex',
    flexWrap: 'wrap',
    justifyContent: 'flex-start',
    gap: '6px',
    maxWidth: '100%',
  },
  readyChipIdle: {
    display: 'inline-flex',
    alignItems: 'center',
    gap: '8px',
    borderRadius: '999px',
    padding: '8px 12px',
    background: 'rgba(15, 23, 42, 0.76)',
    border: '1px solid rgba(148, 163, 184, 0.22)',
    color: '#cbd5e1',
    backdropFilter: 'blur(10px)',
  },
  readyChipDone: {
    display: 'inline-flex',
    alignItems: 'center',
    gap: '8px',
    borderRadius: '999px',
    padding: '8px 12px',
    background: 'rgba(22, 163, 74, 0.82)',
    border: '1px solid rgba(187, 247, 208, 0.42)',
    color: '#f8fafc',
    backdropFilter: 'blur(10px)',
  },
  readyChipIcon: {
    fontSize: '12px',
    lineHeight: 1,
  },
  readyChipLabel: {
    fontSize: '12px',
    fontWeight: 800,
    letterSpacing: '0.02em',
  },
  startDock: {
    display: 'flex',
    flexDirection: 'row',
    alignItems: 'flex-end',
    justifyContent: 'space-between',
    gap: '12px',
    width: '100%',
  },
  bootStatusCard: {
    flex: 1,
    borderRadius: '16px',
    padding: '12px 14px',
    background: 'rgba(2, 6, 23, 0.32)',
    border: '1px solid rgba(148, 163, 184, 0.14)',
    color: '#f8fafc',
  },
  bootStatusTitle: {
    fontSize: '14px',
    fontWeight: 800,
  },
  bootStatusBody: {
    marginTop: '4px',
    fontSize: '12px',
    color: '#cbd5e1',
    lineHeight: 1.4,
  },
  guidanceDock: {
    flex: 1,
    borderRadius: '16px',
    padding: '12px 14px',
    background: 'rgba(2, 6, 23, 0.32)',
    border: '1px solid rgba(148, 163, 184, 0.14)',
    color: '#f8fafc',
    fontSize: '13px',
    fontWeight: 700,
    lineHeight: 1.4,
    textAlign: 'left',
  },
  guidanceTitle: {
    fontSize: '18px',
    fontWeight: 900,
    lineHeight: 1.15,
    color: '#f8fafc',
  },
  guidanceBody: {
    marginTop: '6px',
    fontSize: '12px',
    fontWeight: 700,
    lineHeight: 1.4,
    color: '#cbd5e1',
  },
  guidanceFooter: {
    marginTop: '8px',
    fontSize: '11px',
    fontWeight: 800,
    color: '#93c5fd',
    textTransform: 'uppercase',
    letterSpacing: '0.06em',
  },
  rotatePromptWrap: {
    position: 'absolute',
    inset: 0,
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'center',
    padding: '32px',
    pointerEvents: 'none',
    background: 'rgba(2, 6, 23, 0.42)',
  },
  rotatePromptCard: {
    maxWidth: '520px',
    borderRadius: '28px',
    padding: '28px 32px',
    background: 'rgba(15, 23, 42, 0.88)',
    border: '1px solid rgba(148, 163, 184, 0.24)',
    textAlign: 'center',
    color: '#f8fafc',
    boxShadow: '0 28px 64px rgba(15, 23, 42, 0.48)',
  },
  rotatePromptIcon: {
    fontSize: '56px',
    lineHeight: 1,
  },
  rotatePromptTitle: {
    marginTop: '10px',
    fontSize: 'clamp(28px, 5vw, 44px)',
    fontWeight: 900,
    lineHeight: 1.05,
  },
  rotatePromptBody: {
    marginTop: '10px',
    fontSize: 'clamp(16px, 2.2vw, 22px)',
    fontWeight: 700,
    lineHeight: 1.35,
    color: '#cbd5e1',
  },
  feedbackBubble: {
    minWidth: '190px',
    borderRadius: '999px',
    padding: '18px 28px',
    background: 'linear-gradient(135deg, rgba(250,204,21,0.95), rgba(249,115,22,0.95))',
    boxShadow: '0 20px 46px rgba(249, 115, 22, 0.42)',
    color: '#0f172a',
    textAlign: 'center',
  },
  feedbackPlus: {
    fontSize: 34,
    fontWeight: 900,
    lineHeight: 1,
  },
  feedbackGoodMove: {
    marginTop: 4,
    fontSize: 16,
    fontWeight: 800,
    letterSpacing: '0.02em',
  },
  coachCueGold: {
    borderRadius: '24px',
    padding: '18px 22px',
    background: 'linear-gradient(135deg, rgba(245,158,11,0.92), rgba(249,115,22,0.92))',
    color: '#0f172a',
    textAlign: 'center',
    boxShadow: '0 12px 28px rgba(249,115,22,0.26)',
  },
  coachCueBlue: {
    borderRadius: '24px',
    padding: '18px 22px',
    background: 'linear-gradient(135deg, rgba(56,189,248,0.92), rgba(59,130,246,0.92))',
    color: '#f8fafc',
    textAlign: 'center',
    boxShadow: '0 12px 28px rgba(59,130,246,0.26)',
  },
  coachCueNeutral: {
    borderRadius: '24px',
    padding: '18px 22px',
    background: 'linear-gradient(135deg, rgba(30,41,59,0.92), rgba(51,65,85,0.92))',
    color: '#f8fafc',
    textAlign: 'center',
    boxShadow: '0 12px 28px rgba(15,23,42,0.26)',
  },
  coachCueEyebrow: {
    fontSize: 14,
    fontWeight: 800,
    textTransform: 'uppercase',
    letterSpacing: '0.12em',
    opacity: 0.8,
  },
  coachCueText: {
    marginTop: 8,
    fontSize: 40,
    fontWeight: 900,
    lineHeight: 1.05,
  },
  countdownText: {
    fontSize: 'clamp(72px, 14vw, 132px)',
    fontWeight: 900,
    color: '#f8fafc',
    textShadow: '0 18px 42px rgba(15, 23, 42, 0.44)',
    letterSpacing: '-0.04em',
  },
};
