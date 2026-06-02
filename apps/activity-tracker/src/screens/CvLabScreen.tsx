import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Platform, StyleSheet, View } from 'react-native';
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
  const isProcessingFrameRef = useRef(false);
  const trackerRef = useRef<ShuffleTrackerState>(createInitialShuffleTracker());
  const isCameraRunningRef = useRef(false);

  const [labState, setLabState] = useState<CvLabState>(INITIAL_LAB_STATE);
  const [isStarting, setIsStarting] = useState(false);
  const [isCameraRunning, setIsCameraRunning] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);

  const qualityLabel = useMemo(() => getQualityLabel(labState.quality), [labState.quality]);
  const guidanceText = useMemo(() => getGuidanceText(labState.quality, labState.zone), [labState.quality, labState.zone]);
  const confidenceLabel = useMemo(() => getConfidenceLabel(labState.confidence, labState.quality), [labState.confidence, labState.quality]);

  const stopCamera = useCallback(() => {
    isCameraRunningRef.current = false;
    isProcessingFrameRef.current = false;

    if (animationFrameRef.current !== null) {
      cancelAnimationFrame(animationFrameRef.current);
      animationFrameRef.current = null;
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
    setCameraError(null);
  }, []);

  const drawOverlay = useCallback((landmarks?: MediaPipeLandmark[]) => {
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

    context.fillStyle = 'rgba(34, 197, 94, 0.14)';
    context.fillRect(0, 0, leftZoneWidth, canvas.height);
    context.fillRect(rightZoneStart, 0, canvas.width - rightZoneStart, canvas.height);

    context.fillStyle = 'rgba(59, 130, 246, 0.1)';
    context.fillRect(centerZoneX, 0, centerZoneWidth, canvas.height);

    context.setLineDash([12, 10]);
    context.strokeStyle = 'rgba(255,255,255,0.55)';
    context.lineWidth = 2;
    context.strokeRect(canvas.width * 0.2, canvas.height * 0.16, canvas.width * 0.6, canvas.height * 0.68);
    context.setLineDash([]);

    drawCone(context, canvas.width * 0.18, canvas.height * 0.84);
    drawCone(context, canvas.width * 0.82, canvas.height * 0.84);

    if (!landmarks?.length) {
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
  }, []);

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
      const nextZone = assessment.quality === 'good' || assessment.quality === 'fair' ? zone : 'unknown';

      if (nextZone !== 'unknown') {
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
      background: 'linear-gradient(180deg, #0f172a 0%, #1e293b 100%)',
      border: '1px solid rgba(148, 163, 184, 0.35)',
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
        <Subheading>Live preview</Subheading>
        <div style={previewFrameStyle}>
          <video muted playsInline ref={videoRef} style={videoStyle} />
          <canvas ref={canvasRef} style={canvasStyle} />
        </div>
      </SectionCard>

      <SectionCard>
        <Subheading>Live pose status</Subheading>
        <View style={styles.metricsGrid}>
          <MetricCard label="Camera ready" value={isCameraRunning ? 'Ready' : 'Not ready'} tone={isCameraRunning ? 'success' : 'neutral'} />
          <MetricCard label="Pose" value={labState.poseDetected ? 'Detected' : 'Not detected'} tone={labState.poseDetected ? 'success' : 'neutral'} />
          <MetricCard label="Lower body" value={labState.lowerBodyVisible ? 'Visible' : 'Missing'} tone={labState.lowerBodyVisible ? 'success' : 'neutral'} />
          <MetricCard label="Confidence" value={confidenceLabel} tone={labState.quality === 'good' ? 'success' : 'neutral'} />
        </View>
      </SectionCard>

      <SectionCard>
        <Subheading>Debug readout</Subheading>
        <View style={styles.metricsGrid}>
          <MetricCard label="Hips visible" value={getVisibleLabel(labState.hipsVisible)} tone={labState.hipsVisible ? 'success' : 'neutral'} />
          <MetricCard label="Knees visible" value={getVisibleLabel(labState.kneesVisible)} tone={labState.kneesVisible ? 'success' : 'neutral'} />
          <MetricCard label="Ankles visible" value={getVisibleLabel(labState.anklesVisible)} tone={labState.anklesVisible ? 'success' : 'neutral'} />
          <MetricCard label="Current zone" value={labState.zone.toUpperCase()} tone="neutral" />
          <MetricCard label="Reps counted" value={`${labState.repCount}`} tone="success" />
          <MetricCard label="Quality" value={qualityLabel} tone={labState.quality === 'good' ? 'success' : 'neutral'} />
        </View>
      </SectionCard>

      <View style={styles.metricsGrid}>
        <MetricCard label="Stance width" value={`${(labState.stanceWidth * 100).toFixed(0)}%`} tone="neutral" />
        <MetricCard label="Hip center" value={labState.bodyCenterX === null ? '—' : labState.bodyCenterX.toFixed(2)} tone="neutral" />
        <MetricCard label="Last direction" value={labState.lastDirection ?? '—'} tone="neutral" />
      </View>

      <SectionCard>
        <Subheading>Coach feed</Subheading>
        <BodyText>{guidanceText}</BodyText>
        <BodyText muted>Pose confidence: {(labState.confidence * 100).toFixed(0)}%</BodyText>
        <BodyText muted>Current quality: {qualityLabel}</BodyText>
      </SectionCard>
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

function drawCone(context: CanvasRenderingContext2D, x: number, y: number) {
  context.fillStyle = 'rgba(34, 197, 94, 0.95)';
  context.beginPath();
  context.moveTo(x, y - 28);
  context.lineTo(x - 16, y + 18);
  context.lineTo(x + 16, y + 18);
  context.closePath();
  context.fill();

  context.fillStyle = 'rgba(250, 250, 250, 0.9)';
  context.fillRect(x - 8, y - 2, 16, 4);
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