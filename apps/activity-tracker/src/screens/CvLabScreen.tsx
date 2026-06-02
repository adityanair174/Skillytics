import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Platform, Pressable, StyleSheet, Text, View } from 'react-native';
import { BodyText, Heading, Pill, PrimaryButton, Screen, SecondaryButton, SectionCard, Subheading } from '../components/Ui';
import {
  DEFAULT_ZONE_THRESHOLDS,
  assessPose,
  createInitialShuffleTracker,
  getGuidanceText,
  getQualityLabel,
  getShuffleZone,
  updateShuffleTracker,
  type PoseSnapshot,
  type PoseQualityState,
  type ShuffleDirection,
  type ShuffleTrackerState,
  type ShuffleZone,
} from '../lib/cvLab';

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
}

const CANVAS_HEIGHT = 420;
const MEDIAPIPE_POSE_SCRIPT = 'https://cdn.jsdelivr.net/npm/@mediapipe/pose/pose.js';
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
const FEEDBACK_DURATION_MS = 1400;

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
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const poseRef = useRef<MediaPipePoseLike | null>(null);
  const animationFrameRef = useRef<number | null>(null);
  const feedbackTimeoutRef = useRef<number | null>(null);
  const sessionTimerRef = useRef<number | null>(null);
  const sessionStartedAtRef = useRef<number | null>(null);
  const isProcessingFrameRef = useRef(false);
  const trackerRef = useRef<ShuffleTrackerState>(createInitialShuffleTracker());
  const isCameraRunningRef = useRef(false);

  const [labState, setLabState] = useState<CvLabState>(INITIAL_LAB_STATE);
  const [isStarting, setIsStarting] = useState(false);
  const [isCameraRunning, setIsCameraRunning] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [showDebugSkeleton, setShowDebugSkeleton] = useState(true);
  const [showDebugFrame, setShowDebugFrame] = useState(false);
  const [feedbackVisible, setFeedbackVisible] = useState(false);
  const [feedbackBurstKey, setFeedbackBurstKey] = useState(0);
  const [elapsedMs, setElapsedMs] = useState(0);

  const qualityLabel = useMemo(() => getQualityLabel(labState.quality), [labState.quality]);
  const guidanceText = useMemo(() => getGuidanceText(labState.quality, labState.zone), [labState.quality, labState.zone]);
  const confidenceLabel = useMemo(() => getConfidenceLabel(labState.confidence, labState.quality), [labState.confidence, labState.quality]);
  const labReady = useMemo(
    () => isCameraRunning && labState.lowerBodyVisible && (labState.quality === 'good' || labState.quality === 'fair'),
    [isCameraRunning, labState.lowerBodyVisible, labState.quality],
  );
  const readinessLabel = useMemo(() => (labReady ? 'Ready' : 'Not ready'), [labReady]);
  const coachCue = useMemo(() => getCoachCue(labState.zone, labState.quality, labState.lastDirection), [labState.zone, labState.quality, labState.lastDirection]);
  const targetDirectionLabel = useMemo(() => getTargetDirectionLabel(coachCue), [coachCue]);
  const sessionStatusLabel = useMemo(
    () => getSessionStatusLabel({
      isCameraRunning,
      isStarting,
      hasError: Boolean(cameraError),
      readinessLabel,
    }),
    [cameraError, isCameraRunning, isStarting, readinessLabel],
  );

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

    if (sessionTimerRef.current !== null) {
      window.clearInterval(sessionTimerRef.current);
      sessionTimerRef.current = null;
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

    setFeedbackVisible(false);
    setElapsedMs(0);
    sessionStartedAtRef.current = null;
    setIsCameraRunning(false);
  }, []);

  useEffect(() => {
    return () => {
      stopCamera();
      poseRef.current?.close?.();
      poseRef.current = null;
    };
  }, [stopCamera]);

  const resetSession = useCallback(() => {
    trackerRef.current = createInitialShuffleTracker();
    setLabState(INITIAL_LAB_STATE);
    setFeedbackVisible(false);
    if (feedbackTimeoutRef.current !== null) {
      window.clearTimeout(feedbackTimeoutRef.current);
      feedbackTimeoutRef.current = null;
    }
    if (isCameraRunningRef.current) {
      sessionStartedAtRef.current = performance.now();
      setElapsedMs(0);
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
      const cue = getCoachCue(labState.zone, labState.quality, labState.lastDirection);

      drawZoneGlow(context, {
        x: 0,
        width: leftZoneWidth,
        height: canvas.height,
        color: cue === 'Drive left' ? 'rgba(14, 165, 233, 0.44)' : 'rgba(34, 197, 94, 0.24)',
        edge: 'left',
      });
      drawZoneGlow(context, {
        x: rightZoneStart,
        width: canvas.width - rightZoneStart,
        height: canvas.height,
        color: cue === 'Drive right' ? 'rgba(250, 204, 21, 0.46)' : 'rgba(34, 197, 94, 0.24)',
        edge: 'right',
      });

      context.fillStyle = 'rgba(148, 163, 184, 0.1)';
      context.fillRect(centerZoneX, canvas.height * 0.18, centerZoneWidth, canvas.height * 0.62);

      context.fillStyle = 'rgba(255,255,255,0.82)';
      context.font = `700 ${Math.round(canvas.width * 0.022)}px Inter, sans-serif`;
      context.textAlign = 'center';
      context.fillText('LEFT TARGET', leftZoneWidth * 0.48, canvas.height * 0.16);
      context.fillText('RIGHT TARGET', rightZoneStart + (canvas.width - rightZoneStart) * 0.52, canvas.height * 0.16);
      context.fillStyle = 'rgba(226, 232, 240, 0.78)';
      context.fillText('RESET LANE', centerZoneX + (centerZoneWidth / 2), canvas.height * 0.22);

      if (showDebugFrame) {
        context.setLineDash([12, 10]);
        context.strokeStyle = 'rgba(255,255,255,0.55)';
        context.lineWidth = 2;
        context.strokeRect(canvas.width * 0.2, canvas.height * 0.16, canvas.width * 0.6, canvas.height * 0.68);
        context.setLineDash([]);
      }

      drawCone(context, canvas.width * 0.14, canvas.height * 0.76, cue === 'Drive left');
      drawCone(context, canvas.width * 0.86, canvas.height * 0.76, cue === 'Drive right');

      if (!landmarks?.length || !showDebugSkeleton) {
        return;
      }

      context.strokeStyle = 'rgba(56, 189, 248, 0.95)';
      context.lineWidth = 4;
      for (const [fromIndex, toIndex] of SKELETON_CONNECTIONS) {
        const from = landmarks[fromIndex];
        const to = landmarks[toIndex];
        if (!from || !to) {
          continue;
        }
        context.beginPath();
        context.moveTo(from.x * canvas.width, from.y * canvas.height);
        context.lineTo(to.x * canvas.width, to.y * canvas.height);
        context.stroke();
      }

      for (const landmark of landmarks) {
        context.fillStyle = 'rgba(250, 204, 21, 0.95)';
        context.beginPath();
        context.arc(landmark.x * canvas.width, landmark.y * canvas.height, 4.5, 0, Math.PI * 2);
        context.fill();
      }
    },
    [labState.lastDirection, labState.quality, labState.zone, showDebugFrame, showDebugSkeleton],
  );

  const processPoseResults = useCallback(
    (results: MediaPipeResults) => {
      drawOverlay(results.poseLandmarks);

      if (!results.poseLandmarks?.length) {
        setLabState((previous) => {
          if (previous.quality === 'missing' && previous.zone === 'unknown') {
            return previous;
          }
          return {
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
          };
        });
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
      const zone = getShuffleZone(assessment.bodyCenterX);
      const isReadyForReps = assessment.lowerBodyVisible && (assessment.quality === 'good' || assessment.quality === 'fair');
      const nextZone = isReadyForReps ? zone : 'unknown';

      if (isReadyForReps && nextZone !== 'unknown') {
        trackerRef.current = updateShuffleTracker(trackerRef.current, nextZone, performance.now());
      }

      setLabState((previous) => {
        const nextState: CvLabState = {
          repCount: trackerRef.current.repCount,
          zone: nextZone,
          quality: assessment.quality,
          confidence: assessment.confidence,
          stanceWidth: assessment.stanceWidth,
          bodyCenterX: assessment.bodyCenterX,
          lastDirection: trackerRef.current.lastDirection,
          poseDetected: assessment.poseDetected,
          hipsVisible: assessment.hipsVisible,
          kneesVisible: assessment.kneesVisible,
          anklesVisible: assessment.anklesVisible,
          lowerBodyVisible: assessment.lowerBodyVisible,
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
          Math.abs(previous.confidence - nextState.confidence) < 0.015 &&
          Math.abs(previous.stanceWidth - nextState.stanceWidth) < 0.015 &&
          Math.abs((previous.bodyCenterX ?? 0) - (nextState.bodyCenterX ?? 0)) < 0.015;

        return unchanged ? previous : nextState;
      });

      isProcessingFrameRef.current = false;
    },
    [drawOverlay],
  );

  useEffect(() => {
    if (!isCameraRunning) {
      return;
    }

    sessionTimerRef.current = window.setInterval(() => {
      if (sessionStartedAtRef.current === null) {
        return;
      }
      setElapsedMs(performance.now() - sessionStartedAtRef.current);
    }, 1000);

    return () => {
      if (sessionTimerRef.current !== null) {
        window.clearInterval(sessionTimerRef.current);
        sessionTimerRef.current = null;
      }
    };
  }, [isCameraRunning]);

  useEffect(() => {
    if (!isCameraRunning) {
      return;
    }

    drawOverlay();
  }, [drawOverlay, isCameraRunning, showDebugFrame, showDebugSkeleton]);

  useEffect(() => {
    if (labState.repCount <= 0) {
      return;
    }

    setFeedbackBurstKey((previous) => previous + 1);
    setFeedbackVisible(true);

    if (feedbackTimeoutRef.current !== null) {
      window.clearTimeout(feedbackTimeoutRef.current);
    }

    feedbackTimeoutRef.current = window.setTimeout(() => {
      setFeedbackVisible(false);
      feedbackTimeoutRef.current = null;
    }, FEEDBACK_DURATION_MS);
  }, [labState.repCount]);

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
      const existingScript = document.querySelector<HTMLScriptElement>(`script[data-cv-lab="mediapipe-pose"]`);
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
      video.srcObject = stream;
      await video.play();

      trackerRef.current = createInitialShuffleTracker();
      sessionStartedAtRef.current = performance.now();
      setElapsedMs(0);
      setFeedbackVisible(false);
      setLabState(INITIAL_LAB_STATE);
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
  }, [ensurePoseScript, processPoseResults, pumpFrames, stopCamera]);

  const videoStyle = useMemo<React.CSSProperties>(
    () => ({
      position: 'absolute',
      inset: 0,
      width: '100%',
      height: '100%',
      objectFit: 'cover',
      borderRadius: 24,
      backgroundColor: '#020617',
    }),
    [],
  );

  const canvasStyle = useMemo<React.CSSProperties>(
    () => ({
      position: 'absolute',
      inset: 0,
      width: '100%',
      height: '100%',
      borderRadius: 24,
      pointerEvents: 'none',
    }),
    [],
  );

  const previewFrameStyle = useMemo<React.CSSProperties>(
    () => ({
      position: 'relative',
      width: '100%',
      minHeight: CANVAS_HEIGHT,
      aspectRatio: '16 / 9',
      overflow: 'hidden',
      borderRadius: 24,
      background: 'radial-gradient(circle at top, rgba(30,41,59,0.92), rgba(2,6,23,0.98))',
      border: '1px solid rgba(148, 163, 184, 0.35)',
      boxShadow: '0 24px 60px rgba(15, 23, 42, 0.32)',
    }),
    [],
  );

  const overlayHudStyle = useMemo<React.CSSProperties>(
    () => ({
      position: 'absolute',
      top: 18,
      left: 18,
      right: 18,
      display: 'grid',
      gridTemplateColumns: 'repeat(3, minmax(0, 1fr))',
      gap: 10,
      pointerEvents: 'none',
      alignItems: 'start',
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
      top: 88,
      left: '50%',
      transform: 'translateX(-50%)',
      width: 'min(72%, 320px)',
      pointerEvents: 'none',
    }),
    [],
  );

  return (
    <Screen>
      <SecondaryButton onPress={onBack} title="Back" />
      <Heading>CV Lab: lateral shuffle</Heading>
      <BodyText muted>
        Browser-camera prototype for one drill only. Reps count when your hip center reaches the opposite cone zone with usable pose quality.
      </BodyText>

      <SectionCard>
        <Pill label="Milestone 2 prototype" active />
        <Subheading>Setup panel</Subheading>
        <BodyText>Before starting, make sure the camera can see the full lower body needed for lateral shuffle detection.</BodyText>
        <View style={styles.checklist}>
          <SetupChecklistItem text="Place phone 6–10 feet away." />
          <SetupChecklistItem text="Keep hips, knees, and ankles visible." />
          <SetupChecklistItem text="Use good lighting." />
          <SetupChecklistItem text="Stand inside the frame before starting." />
        </View>
        <View style={styles.buttonRow}>
          <PrimaryButton
            disabled={isStarting || isCameraRunning}
            onPress={startCamera}
            title={isStarting ? 'Starting camera…' : 'Start browser camera'}
          />
          <SecondaryButton disabled={!isCameraRunning} onPress={stopCamera} title="Stop camera" />
          <SecondaryButton onPress={resetSession} title="Reset reps" />
        </View>
        {cameraError ? <BodyText>{cameraError}</BodyText> : null}
      </SectionCard>

      <SectionCard>
        <View style={styles.previewHeaderRow}>
          <Subheading>Drill Arena</Subheading>
          <View style={styles.toggleRow}>
            <DebugToggle
              active={showDebugSkeleton}
              label={showDebugSkeleton ? 'Hide debug skeleton' : 'Show debug skeleton'}
              onPress={() => setShowDebugSkeleton((previous) => !previous)}
            />
            <DebugToggle
              active={showDebugFrame}
              label={showDebugFrame ? 'Hide debug frame' : 'Show debug frame'}
              onPress={() => setShowDebugFrame((previous) => !previous)}
            />
          </View>
        </View>
        <div style={previewFrameStyle}>
          <video muted playsInline ref={videoRef} style={videoStyle} />
          <canvas ref={canvasRef} style={canvasStyle} />

          <div style={overlayHudStyle}>
            <HudCard label="Reps" value={`${labState.repCount}`} subvalue={labReady ? 'Counting' : 'Paused'} accent={labReady ? 'success' : 'neutral'} />
            <HudCard label="Readiness" value={readinessLabel} subvalue={sessionStatusLabel} accent={labReady ? 'success' : 'warning'} />
            <HudCard label="Timer" value={isCameraRunning ? formatDuration(elapsedMs) : '—'} subvalue={isCameraRunning ? 'Session live' : 'Camera idle'} accent="neutral" />
          </div>

          <div key={feedbackBurstKey} style={feedbackStyle}>
            <div style={stylesWeb.feedbackBubble}>
              <div style={stylesWeb.feedbackPlus}>+1</div>
              <div style={stylesWeb.feedbackGoodMove}>Good move</div>
            </div>
          </div>

          <div style={coachCueStyle}>
            <CoachCueOverlay cue={coachCue} />
          </div>
        </div>
      </SectionCard>

      <SectionCard>
        <Subheading>Arena status</Subheading>
        <View style={styles.metricsGrid}>
          <MetricCard label="Camera" value={isCameraRunning ? 'Live' : 'Offline'} tone={isCameraRunning ? 'success' : 'neutral'} />
          <MetricCard label="Readiness" value={readinessLabel} tone={labReady ? 'success' : 'neutral'} />
          <MetricCard label="Pose" value={labState.poseDetected ? 'Locked' : 'Searching'} tone={labState.poseDetected ? 'success' : 'neutral'} />
          <MetricCard label="Lower body" value={labState.lowerBodyVisible ? 'Visible' : 'Missing'} tone={labState.lowerBodyVisible ? 'success' : 'neutral'} />
          <MetricCard label="Rep counter" value={labReady ? 'Enabled' : 'Paused'} tone={labReady ? 'success' : 'neutral'} />
          <MetricCard label="Confidence" value={confidenceLabel} tone={labState.quality === 'good' ? 'success' : 'neutral'} />
        </View>
      </SectionCard>

      <SectionCard>
        <Subheading>Coach feed</Subheading>
        <BodyText>{guidanceText}</BodyText>
        <BodyText muted>Current target: {targetDirectionLabel}</BodyText>
        <BodyText muted>Pose confidence: {(labState.confidence * 100).toFixed(0)}%</BodyText>
        <BodyText muted>Current quality: {qualityLabel}</BodyText>
      </SectionCard>

      <SectionCard>
        <Subheading>Debug readout</Subheading>
        <View style={styles.metricsGrid}>
          <MetricCard label="Hips visible" value={getVisibleLabel(labState.hipsVisible)} tone={labState.hipsVisible ? 'success' : 'neutral'} />
          <MetricCard label="Knees visible" value={getVisibleLabel(labState.kneesVisible)} tone={labState.kneesVisible ? 'success' : 'neutral'} />
          <MetricCard label="Ankles visible" value={getVisibleLabel(labState.anklesVisible)} tone={labState.anklesVisible ? 'success' : 'neutral'} />
          <MetricCard label="Current zone" value={labState.zone.toUpperCase()} tone="neutral" />
          <MetricCard label="Quality" value={qualityLabel} tone={labState.quality === 'good' ? 'success' : 'neutral'} />
          <MetricCard label="Last direction" value={labState.lastDirection ?? '—'} tone="neutral" />
        </View>
      </SectionCard>

      <View style={styles.metricsGrid}>
        <MetricCard label="Stance width" value={`${(labState.stanceWidth * 100).toFixed(0)}%`} tone="neutral" />
        <MetricCard label="Hip center" value={labState.bodyCenterX === null ? '—' : labState.bodyCenterX.toFixed(2)} tone="neutral" />
        <MetricCard label="Cue" value={coachCue} tone="neutral" />
      </View>
    </Screen>
  );
}

function SetupChecklistItem({ text }: { text: string }) {
  return (
    <View style={styles.checklistItem}>
      <View style={styles.checklistDot} />
      <BodyText>{text}</BodyText>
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

function getCoachCue(zone: ShuffleZone, quality: PoseQualityState, lastDirection: ShuffleDirection): CoachCue {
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
}: {
  isCameraRunning: boolean;
  isStarting: boolean;
  hasError: boolean;
  readinessLabel: 'Ready' | 'Not ready';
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
  return readinessLabel;
}

function formatDuration(elapsedMs: number) {
  const totalSeconds = Math.max(0, Math.floor(elapsedMs / 1000));
  const minutes = Math.floor(totalSeconds / 60);
  const seconds = totalSeconds % 60;
  return `${minutes}:${seconds.toString().padStart(2, '0')}`;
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

function drawCone(context: CanvasRenderingContext2D, x: number, y: number, isActive: boolean) {
  const scale = isActive ? 1.28 : 1.12;
  const height = 132 * scale;
  const width = 74 * scale;
  const baseWidth = 118 * scale;

  context.save();
  context.translate(x, y);

  context.shadowColor = isActive ? 'rgba(250, 204, 21, 0.72)' : 'rgba(249, 115, 22, 0.42)';
  context.shadowBlur = isActive ? 34 : 20;
  context.shadowOffsetY = 0;

  context.fillStyle = isActive ? 'rgba(250, 204, 21, 0.98)' : 'rgba(249, 115, 22, 0.98)';
  context.beginPath();
  context.moveTo(0, -height);
  context.lineTo(-width / 2, -12 * scale);
  context.lineTo(-baseWidth / 2, 0);
  context.lineTo(baseWidth / 2, 0);
  context.lineTo(width / 2, -12 * scale);
  context.closePath();
  context.fill();

  context.shadowBlur = 0;
  context.fillStyle = 'rgba(255,255,255,0.96)';
  context.fillRect((-width * 0.36), -height * 0.72, width * 0.72, 9 * scale);
  context.fillRect((-width * 0.42), -height * 0.44, width * 0.84, 11 * scale);

  context.fillStyle = 'rgba(15, 23, 42, 0.22)';
  context.fillRect((-baseWidth * 0.52), 0, baseWidth * 1.04, 10 * scale);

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
  checklistItem: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 10,
  },
  checklistDot: {
    width: 8,
    height: 8,
    borderRadius: 999,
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
    minHeight: 38,
    borderRadius: 999,
    borderWidth: 1,
    borderColor: '#cbd5e1',
    backgroundColor: '#f8fafc',
    paddingHorizontal: 14,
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
});

const stylesWeb: Record<string, React.CSSProperties> = {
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
    fontSize: 28,
    fontWeight: 800,
    lineHeight: 1.05,
  },
  hudSubvalue: {
    marginTop: 6,
    fontSize: 12,
    fontWeight: 600,
    opacity: 0.88,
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
    borderRadius: '18px',
    padding: '10px 14px',
    background: 'linear-gradient(135deg, rgba(245,158,11,0.92), rgba(249,115,22,0.92))',
    color: '#0f172a',
    textAlign: 'center',
    boxShadow: '0 12px 28px rgba(249,115,22,0.26)',
  },
  coachCueBlue: {
    borderRadius: '18px',
    padding: '10px 14px',
    background: 'linear-gradient(135deg, rgba(56,189,248,0.92), rgba(59,130,246,0.92))',
    color: '#f8fafc',
    textAlign: 'center',
    boxShadow: '0 12px 28px rgba(59,130,246,0.26)',
  },
  coachCueNeutral: {
    borderRadius: '18px',
    padding: '10px 14px',
    background: 'linear-gradient(135deg, rgba(30,41,59,0.92), rgba(51,65,85,0.92))',
    color: '#f8fafc',
    textAlign: 'center',
    boxShadow: '0 12px 28px rgba(15,23,42,0.26)',
  },
  coachCueEyebrow: {
    fontSize: 10,
    fontWeight: 800,
    textTransform: 'uppercase',
    letterSpacing: '0.12em',
    opacity: 0.8,
  },
  coachCueText: {
    marginTop: 4,
    fontSize: 20,
    fontWeight: 900,
    lineHeight: 1.05,
  },
};
