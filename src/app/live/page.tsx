'use client';

import { unlockFeedbackAudio } from '@/lib/ui/feedback';
import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from 'react';
import {
  AppStep,
  CardDetectionResult,
  CardTrackingStatus,
  FootContourResult,
  FootTrackingStatus,
  MeasurementResult,
  MeasurementReadiness,
} from '@/types';
import { useCamera } from '@/hooks/useCamera';
import { useOpenCV } from '@/hooks/useOpenCV';
import { useMediaPipe } from '@/hooks/useMediaPipe';
import { useMeasurement } from '@/hooks/useMeasurement';
import { warmUpPipeline } from '@/lib/pipeline/warmUp';
import { StepIndicator } from '@/components/ui/StepIndicator';
import { Step1Instructions } from '@/components/steps/Step1Instructions';
import { Step2LiveView } from '@/components/steps/Step2LiveView';
import { Step3Results } from '@/components/steps/Step3Results';
import { initialFootTrackingStatus } from '@/lib/tracking/footTracker';
import { CARD_TRACK_TARGET_SAMPLES } from '@/constants';
import { captureFrameBlob, captureValidationSnapshot } from '@/lib/validation/capture';
import type { FootSide, ValidationCapture } from '@/lib/validation/store';
import type { FrameRois } from '@/lib/pipeline/analyzeFrame';
import { currentTiltPrior, enableDeviceTilt, tiltDiagnostics, tiltSourceNow } from '@/lib/sensors/deviceTilt';

const subscribeNever = () => () => {};

function initialCardTrackingStatus(): CardTrackingStatus {
  return {
    sampleCount: 0,
    targetSamples: CARD_TRACK_TARGET_SAMPLES,
    isStable: false,
    consistency: 0,
    issue: 'not-found',
    resetRequired: false,
  };
}

function initialReadiness(): MeasurementReadiness {
  return {
    cameraReady: false,
    cardDetected: false,
    cardStable: false,
    footDetected: false,
    homographyValid: false,
    trackingReady: false,
    canCapture: false,
    quality: 'low',
    confidence: 0,
    guidance: [],
    processingTimeMs: 0,
  };
}

/** The earlier live-scanning mode, kept to compare against photo mode (/measure). Not linked from the app. */
export default function LivePage() {
  const [step, setStep] = useState<AppStep>(1);
  const shouldStartCameraRef = useRef(false);
  const wasCameraActiveRef = useRef(false);
  const [cardDetection, setCardDetection] = useState<CardDetectionResult | null>(null);
  const [footContour, setFootContour] = useState<FootContourResult | null>(null);
  const [footTracking, setFootTracking] = useState<FootTrackingStatus>(
    initialFootTrackingStatus
  );
  const [referenceTracking, setReferenceTracking] = useState<CardTrackingStatus>(
    initialCardTrackingStatus
  );
  const [readiness, setReadiness] = useState<MeasurementReadiness>(initialReadiness);
  const [latestMeasurement, setLatestMeasurement] = useState<MeasurementResult | null>(null);
  const [finalMeasurement, setFinalMeasurement] = useState<MeasurementResult | null>(null);
  const [finalCapture, setFinalCapture] = useState<ValidationCapture | null>(null);
  const latestRoisRef = useRef<FrameRois | null>(null);
  // Left foot: foot guide left, card right (the card sits on the big-toe
  // side). Right foot mirrors it.
  const [footSide, setFootSide] = useState<FootSide>('left');

  const {
    videoRef,
    isActive,
    isStarting: cameraStarting,
    error: cameraError,
    startCamera,
    stopCamera,
    flipCamera,
    torchSupported,
    torchOn,
    toggleTorch,
  } = useCamera();
  const { isReady: opencvReady, error: opencvError } = useOpenCV();
  const {
    isReady: mediapipeReady,
    footSegmenterReady,
    error: mediapipeError,
    segmentFoot,
  } = useMediaPipe();
  const { processFrame, resetTracking } = useMeasurement();

  // Run the frame analysis once on a drawn scene while the instructions are
  // on screen: its first run is slow (every OpenCV routine runs for the first
  // time) and used to freeze the camera view right after the scan started.
  const stepRef = useRef(step);
  useEffect(() => {
    stepRef.current = step;
  }, [step]);
  const warmedUpRef = useRef(false);
  useEffect(() => {
    if (!opencvReady || warmedUpRef.current) return;
    const timer = setTimeout(() => {
      warmedUpRef.current = true;
      if (stepRef.current !== 1) return;
      try {
        warmUpPipeline();
      } catch {
        // Only a speed-up: the first real frame does the same work.
      }
    }, 300);
    return () => clearTimeout(timer);
  }, [opencvReady]);

  // Handle frame processing callback
  const handleProcessFrame = useCallback(
    (video: HTMLVideoElement, canvas: HTMLCanvasElement) => {
      const result = processFrame(
        video,
        canvas,
        footSegmenterReady ? segmentFoot : null,
        opencvReady,
        footSegmenterReady,
        footSide === 'right'
      );

      if (!result.processed) return;
      latestRoisRef.current = result.rois;
      setCardDetection(result.cardDetection);
      setFootContour(result.footContour);
      setFootTracking(result.trackingStatus ?? initialFootTrackingStatus());
      setReferenceTracking(result.cardTracking ?? initialCardTrackingStatus());
      setReadiness(result.readiness ?? initialReadiness());
      setLatestMeasurement(result.measurement);
    },
    [
      processFrame,
      segmentFoot,
      opencvReady,
      footSegmenterReady,
      footSide,
    ]
  );

  const handleStart = useCallback(() => {
    // Inside the tap: iOS only grants the tilt sensor from a user gesture.
    // Without it the measurement falls back to a "held level" prior.
    void enableDeviceTilt();
    // Also inside the tap: browsers only allow the success beep after one.
    unlockFeedbackAudio();
    // Switch to step 2 first so the <video> element mounts,
    // then useEffect will call startCamera once videoRef is ready.
    resetTracking();
    setFootTracking(initialFootTrackingStatus());
    setLatestMeasurement(null);
    setReferenceTracking(initialCardTrackingStatus());
    setReadiness(initialReadiness());
    shouldStartCameraRef.current = true;
    setStep(2);
  }, [resetTracking]);

  // Start camera only after Step 2 has mounted (videoRef is ready)
  useEffect(() => {
    if (shouldStartCameraRef.current && step === 2) {
      shouldStartCameraRef.current = false;
      void startCamera('environment');
    }
  }, [step, startCamera]);

  // Dev only: post the raw frame the phone could not measure to this
  // computer (app/api/debug-frame) so it can be replayed offline.
  // `saved`: the result the user just saved (sent automatically, so its
  // numbers reach the computer without being typed in).
  // Hidden tester tool on the public site: /live?debug=1 lets a tester
  // share the current frame (and its timing log) from the phone itself.
  // Nothing is uploaded anywhere; the tester chooses where to send it.
  const debugParam = useSyncExternalStore(
    subscribeNever,
    () => new URLSearchParams(window.location.search).has('debug'),
    () => false
  );

  const buildDebugRecord = useCallback(async (saved?: MeasurementResult) => {
    const { blob, capture } = await captureFrameBlob(
      videoRef.current,
      footContour,
      cardDetection,
      latestRoisRef.current
    );
    const record = {
      id: `${saved ? 'saved' : 'live'}-${Date.now()}`,
      createdAt: Date.now(),
      measuredLengthMm: (saved ?? latestMeasurement)?.footLengthMm ?? 0,
      measuredWidthMm: (saved ?? latestMeasurement)?.footWidthMm ?? 0,
      confidence: readiness.confidence,
      quality: readiness.quality,
      trueLengthMm: 0,
      trueWidthMm: null,
      footSide,
      note: `${saved ? `saved ${saved.footLengthMm?.toFixed(1)}x${saved.footWidthMm?.toFixed(1)}mm q ${saved.quality} c ${saved.confidence.toFixed(2)}; ` : ''}live: opencv ${opencvReady} model ${footSegmenterReady} frame ${readiness.processingTimeMs.toFixed(0)}ms [${Object.entries(readiness.stageTimesMs ?? {}).map(([stage, ms]) => `${stage} ${ms}`).join(', ')}] heap ${(((performance as Performance & { memory?: { usedJSHeapSize: number } }).memory?.usedJSHeapSize ?? 0) / 1e6).toFixed(0)}MB; card ${cardDetection?.issue ?? (cardDetection?.measurementReady ? 'ready' : 'none')}; foot ${footContour?.detected ? 'found' : 'none'}; guidance ${readiness.guidance.join(',')}; tilt ${tiltSourceNow()} [${tiltDiagnostics()}]`,
      userAgent: navigator.userAgent,
      capture,
      // Gravity reading at upload time, so the frame replays with the
      // same tilt prior the phone used (null: no fresh sensor reading).
      tiltPrior: currentTiltPrior(capture.frameWidth, capture.frameHeight) ?? null,
    };
    return { blob, record };
  }, [videoRef, footContour, cardDetection, latestMeasurement, readiness, opencvReady, footSegmenterReady, footSide]);

  const handlePrepareDebugFile = useCallback(async (): Promise<File> => {
    const { blob, record } = await buildDebugRecord();
    const frameImage = await new Promise<string>((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result));
      reader.onerror = () => reject(reader.error ?? new Error('read failed'));
      reader.readAsDataURL(blob);
    });
    const body = JSON.stringify({
      schema: 'foot-measure-validation/v1',
      exportedAt: new Date().toISOString(),
      records: [{ ...record, capture: { ...record.capture, frameImage } }],
    });
    const stamp = new Date().toISOString().replace(/[:.]/g, '-');
    return new File([body], `foot-frame-${stamp}.json`, { type: 'application/json' });
  }, [buildDebugRecord]);

  const handleSendDebugFrame = useCallback(async (saved?: MeasurementResult): Promise<string | null> => {
    try {
      const { blob, record } = await buildDebugRecord(saved);
      const form = new FormData();
      form.append('record', JSON.stringify(record));
      form.append('frame', blob, 'frame.png');
      const response = await fetch('/api/debug-frame', { method: 'POST', body: form });
      if (!response.ok) throw new Error(`server ${response.status}: ${(await response.text()).slice(0, 120)}`);
      return null;
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      console.warn('[DebugFrame] upload failed:', message);
      return message;
    }
  }, [buildDebugRecord]);

  const handleCapture = useCallback((measurement: MeasurementResult) => {
    // Keep the frame and geometry for an optional accuracy-test record.
    setFinalCapture(captureValidationSnapshot(
        videoRef.current,
        footContour,
        cardDetection,
        latestRoisRef.current
      ));
    // Dev: the saved result reaches this computer too (frame + numbers).
    if (process.env.NODE_ENV === 'development') void handleSendDebugFrame(measurement);
    setFinalMeasurement(measurement);
    setStep(3);
  }, [videoRef, footContour, cardDetection, handleSendDebugFrame]);

  const handleRemeasure = useCallback(() => {
    resetTracking();
    setFinalMeasurement(null);
    setFinalCapture(null);
    setLatestMeasurement(null);
    setCardDetection(null);
    setFootContour(null);
    setFootTracking(initialFootTrackingStatus());
    setReferenceTracking(initialCardTrackingStatus());
    setReadiness(initialReadiness());
    shouldStartCameraRef.current = true;
    setStep(2);
  }, [resetTracking]);

  const handleFlipCamera = useCallback(() => {
    resetTracking();
    setLatestMeasurement(null);
    setCardDetection(null);
    setFootContour(null);
    setFootTracking(initialFootTrackingStatus());
    setReferenceTracking(initialCardTrackingStatus());
    setReadiness(initialReadiness());
    flipCamera();
  }, [flipCamera, resetTracking]);

  // Stop camera when not in step 2
  useEffect(() => {
    if (step !== 2 && isActive) {
      stopCamera();
    }
  }, [step, isActive, stopCamera]);

  // A stopped/ended stream must invalidate every previously capturable frame.
  useEffect(() => {
    if (wasCameraActiveRef.current && !isActive) {
      resetTracking();
      setCardDetection(null);
      setFootContour(null);
      setFootTracking(initialFootTrackingStatus());
      setReferenceTracking(initialCardTrackingStatus());
      setReadiness(initialReadiness());
      setLatestMeasurement(null);
    }
    wasCameraActiveRef.current = isActive;
  }, [isActive, resetTracking]);

  return (
    <div className="min-h-screen bg-gray-950 flex flex-col">
      {/* Ambient gradient background */}
      <div className="fixed inset-0 pointer-events-none">
        <div className="absolute -top-32 -left-32 w-80 h-80 bg-indigo-600/15 rounded-full blur-3xl" />
        <div className="absolute -bottom-32 -right-32 w-80 h-80 bg-violet-600/10 rounded-full blur-3xl" />
        <div className="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 w-96 h-96 bg-emerald-600/5 rounded-full blur-3xl" />
      </div>

      {/* Content */}
      <div className="relative flex flex-col flex-1 w-full max-w-md mx-auto px-4 py-6 gap-6">
        {/* Header */}
        <div className="text-center">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-indigo-600/10 border border-indigo-500/20 text-indigo-400 text-xs font-medium mb-3">
            <span className="w-1.5 h-1.5 rounded-full bg-indigo-400 animate-pulse" />
            AI-Powered Foot Measurement
          </div>
          <h1 className="text-2xl font-bold text-white tracking-tight">FootMeasure</h1>
          <p className="mt-1 text-xs text-white/50">โหมดสแกนสด (แบบเดิม)</p>
        </div>

        {/* Step indicator */}
        <StepIndicator
          currentStep={step}
          opencvReady={opencvReady}
          mediapipeReady={mediapipeReady}
        />

        {/* Camera error banner */}
        {cameraError && (
          <div className="rounded-xl bg-red-500/10 border border-red-500/20 p-3 text-red-400 text-xs text-center">
            📷 {cameraError.message}
          </div>
        )}
        {opencvError && (
          <div className="rounded-xl bg-red-500/10 border border-red-500/20 p-3 text-red-400 text-xs text-center">
            Detection engine error: {opencvError}
          </div>
        )}
        {mediapipeError && (
          <div className="rounded-xl bg-amber-500/10 border border-amber-500/20 p-3 text-amber-300 text-xs text-center">
            {mediapipeError}
          </div>
        )}

        {/* Step content */}
        <div className="flex-1">
          {step === 1 && (
            <Step1Instructions
              onStart={handleStart}
              footSide={footSide}
              onFootSideChange={setFootSide}
              opencvReady={opencvReady}
              footSegmenterReady={footSegmenterReady}
            />
          )}

          {step === 2 && (
            <Step2LiveView
              videoRef={videoRef}
              cameraActive={isActive}
              cameraStarting={cameraStarting}
              cardDetection={cardDetection}
              cardTracking={referenceTracking}
              footContour={footContour}
              trackingStatus={footTracking}
              onProcessFrame={handleProcessFrame}
              onCapture={handleCapture}
              onFlipCamera={handleFlipCamera}
              onToggleTorch={torchSupported ? () => void toggleTorch() : undefined}
              torchOn={torchOn}
              onSendDebugFrame={process.env.NODE_ENV === 'development' ? handleSendDebugFrame : undefined}
              onPrepareDebugFile={process.env.NODE_ENV !== 'development' && debugParam ? handlePrepareDebugFile : undefined}
              latestMeasurement={latestMeasurement}
              opencvReady={opencvReady}
              footSegmenterReady={footSegmenterReady}
              readiness={readiness}
              footSide={footSide}
              onFootSideChange={setFootSide}
            />
          )}

          {step === 3 && finalMeasurement && (
            <Step3Results
              measurement={finalMeasurement}
              capture={finalCapture}
              onRemeasure={handleRemeasure}
              footSide={footSide}
            />
          )}
        </div>

        {/* Footer */}
        <div className="text-center text-[10px] text-white/20">
          All processing is done on-device · No data leaves your browser
        </div>
      </div>
    </div>
  );
}
