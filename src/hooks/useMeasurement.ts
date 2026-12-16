'use client';
/* eslint-disable @typescript-eslint/no-explicit-any -- OpenCV.js exposes an untyped global runtime. */

import { useCallback, useRef } from 'react';
import type {
  CardDetectionResult,
  CardTrackingStatus,
  FootContourResult,
  FootSegmentationMask,
  FootTrackingStatus,
  GuidanceCode,
  MeasurementReadiness,
  MeasurementResult,
} from '@/types';
import { deleteCardPatch, drawCardOverlay } from '@/lib/opencv/cardDetector';
import { drawFootOverlay } from '@/lib/opencv/footContour';
import { prepareFootSegmenterInput } from '@/lib/mediapipe/footSegmenter';
import { MaskTemporalFilter } from '@/lib/mediapipe/maskTemporalFilter';
import { buildMeasurementResultFromMillimeters } from '@/lib/calculations/dimensions';
import { canCaptureMeasurement } from '@/lib/calculations/measurementPolicy';
import { FootTracker } from '@/lib/tracking/footTracker';
import { CardTracker } from '@/lib/tracking/cardTracker';
import {
  analysisFrameSize,
  analyzeFrame,
  buildFrameCalibration,
  cardSourceRegion,
  computeFrameRois,
  type CardFollow,
  type CardSource,
  type FrameRois,
  type FrameSegmentation,
} from '@/lib/pipeline/analyzeFrame';
import { FrameProcessingGate } from '@/lib/performance/frameProcessingGate';
import { currentTiltPrior, tiltFromVerticalDeg } from '@/lib/sensors/deviceTilt';
import { CARD_FULL_SEARCH_EVERY, MAX_CAMERA_TILT_DEG } from '@/constants';

declare const cv: any;

interface OpenCvFrame {
  data: Uint8Array;
  delete(): void;
}

interface ProcessFrameResult {
  processed: boolean;
  cardDetection: CardDetectionResult | null;
  cardTracking: CardTrackingStatus | null;
  footContour: FootContourResult | null;
  trackingStatus: FootTrackingStatus | null;
  measurement: MeasurementResult | null;
  readiness: MeasurementReadiness | null;
  /** Search regions used for this frame (source pixels). */
  rois: FrameRois | null;
}

function unprocessedFrame(): ProcessFrameResult {
  return {
    processed: false,
    cardDetection: null,
    cardTracking: null,
    footContour: null,
    trackingStatus: null,
    measurement: null,
    readiness: null,
    rois: null,
  };
}

function averageLuminance(src: OpenCvFrame): number {
  const data = src.data;
  const pixelCount = Math.max(1, data.length / 4);
  const stepPixels = Math.max(1, Math.floor(pixelCount / 1200));
  let total = 0;
  let samples = 0;
  for (let pixel = 0; pixel < pixelCount; pixel += stepPixels) {
    const index = pixel * 4;
    total += data[index] * 0.2126 + data[index + 1] * 0.7152 + data[index + 2] * 0.0722;
    samples++;
  }
  return samples > 0 ? total / samples : 0;
}

function cardGuidance(result: CardDetectionResult | null): GuidanceCode | null {
  switch (result?.issue) {
    case 'too-small': return 'card-too-small';
    case 'too-large': return 'card-too-large';
    case 'too-tilted': return 'camera-tilted';
    case 'partially-occluded': return 'card-occluded';
    case 'wrong-shape': return 'card-wrong-shape';
    case 'outside-guide': return 'card-outside-guide';
    case 'homography-failed': return 'homography-failed';
    case 'not-found':
    default: return result?.detected ? null : 'card-not-found';
  }
}

function createReadiness(
  card: CardDetectionResult | null,
  cardTracking: CardTrackingStatus,
  foot: FootContourResult | null,
  tracking: FootTrackingStatus,
  measurement: MeasurementResult | null,
  lowLight: boolean,
  footOutsideGuide: boolean,
  cameraTilted = false,
  heelHidden = false,
  noWall = false
): MeasurementReadiness {
  const guidance: GuidanceCode[] = [];
  if (cameraTilted) guidance.push('camera-tilted');
  if (lowLight) guidance.push('low-light');
  const cardAdvice = cardGuidance(card);
  if (cardAdvice) guidance.push(cardAdvice);
  else if (noWall) guidance.push('no-wall');
  if (card?.detected && !cardTracking.isStable) guidance.push('card-unstable');
  if (!foot?.detected) guidance.push('foot-not-found');
  else if (footOutsideGuide) guidance.push('foot-outside-guide');
  else if (heelHidden) guidance.push('heel-hidden');
  if (foot?.detected && !tracking.isStable) guidance.push('hold-still');
  if (tracking.calibrationMode === 'ppm-fallback') guidance.push('ppm-fallback');

  const homographyValid =
    !!card?.measurementReady &&
    !!card.homography &&
    cardTracking.isStable;
  const canCapture = canCaptureMeasurement({
    cameraReady: true,
    cardStable: cardTracking.isStable,
    footDetected: !!foot?.detected,
    homographyValid,
    trackingReady: tracking.isStable,
    measurement,
  });
  return {
    cameraReady: true,
    cardDetected: !!card?.detected,
    cardStable: cardTracking.isStable,
    footDetected: !!foot?.detected,
    homographyValid,
    trackingReady: tracking.isStable,
    canCapture,
    quality: measurement?.quality ?? tracking.quality,
    confidence: measurement?.confidence ?? tracking.confidence,
    guidance: [...new Set(guidance)],
    processingTimeMs: 0,
  };
}

/** Orchestrate card calibration, foot segmentation, and robust 7-frame tracking. */
export function useMeasurement() {
  const footTrackerRef = useRef<FootTracker | null>(null);
  const cardTrackerRef = useRef<CardTracker | null>(null);
  const frameCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const segmenterCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const cardCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const lastFrameSizeRef = useRef('');
  const processingGateRef = useRef<FrameProcessingGate | null>(null);
  const maskFilterRef = useRef<MaskTemporalFilter | null>(null);
  const lastSegmentationKeyRef = useRef('');
  // Card outline accepted on the last frame, followed on the next ones; a
  // full search still runs every CARD_FULL_SEARCH_EVERY frames.
  const cardFollowRef = useRef<CardFollow | null>(null);
  const framesSinceCardSearchRef = useRef(0);
  if (maskFilterRef.current === null) maskFilterRef.current = new MaskTemporalFilter();
  if (footTrackerRef.current === null) footTrackerRef.current = new FootTracker();
  if (cardTrackerRef.current === null) cardTrackerRef.current = new CardTracker();
  if (processingGateRef.current === null) processingGateRef.current = new FrameProcessingGate();

  const resetTracking = useCallback(() => {
    footTrackerRef.current?.reset();
    cardTrackerRef.current?.reset();
    lastFrameSizeRef.current = '';
    processingGateRef.current?.reset();
    maskFilterRef.current?.reset();
    lastSegmentationKeyRef.current = '';
    deleteCardPatch(cardFollowRef.current?.patch);
    cardFollowRef.current = null;
    framesSinceCardSearchRef.current = 0;
  }, []);

  const processFrame = useCallback(
    (
      video: HTMLVideoElement,
      overlayCanvas: HTMLCanvasElement,
      segmentFootFn: ((image: HTMLCanvasElement, timestamp: number) => FootSegmentationMask | null) | null,
      opencvReady: boolean,
      footSegmenterReady: boolean,
      /** Right-foot layout (foot guide right, card guide left). */
      mirrored = false
    ): ProcessFrameResult => {
      const vw = video.videoWidth;
      const vh = video.videoHeight;
      const schedulingTime = performance.now();
      const processingGate = processingGateRef.current!;
      if (vw <= 0 || vh <= 0 || !processingGate.tryStart(schedulingTime)) return unprocessedFrame();
      const startedAt = performance.now();
      const footTracker = footTrackerRef.current!;
      const cardTracker = cardTrackerRef.current!;
      // Analyse at about 720 px across (the 720p cost the phone was tuned
      // for); the camera may deliver more, which only the card crop uses.
      const { width: fw, height: fh, scale: analysisScale } = analysisFrameSize(vw, vh);
      const output = unprocessedFrame();
      output.processed = true;
      let src: OpenCvFrame | null = null;
      let cardImage: OpenCvFrame | null = null;
      const stageTimes: Record<string, number> = {};
      let stageStart = startedAt;
      const markStage = (name: string) => {
        const now = performance.now();
        stageTimes[name] = Math.round(now - stageStart);
        stageStart = now;
      };

      try {
        const trackerTimestamp = video.currentTime > 0 ? video.currentTime * 1000 : schedulingTime;
        if (overlayCanvas.width !== fw) overlayCanvas.width = fw;
        if (overlayCanvas.height !== fh) overlayCanvas.height = fh;
        const overlayContext = overlayCanvas.getContext('2d');
        if (!overlayContext || !opencvReady || typeof cv === 'undefined' || !cv.Mat) {
          footTracker.reset();
          cardTracker.reset();
          output.trackingStatus = footTracker.getStatus();
          output.cardTracking = cardTracker.getStatus();
          return output;
        }
        overlayContext.clearRect(0, 0, fw, fh);

        // A new size or a switched foot side starts the tracks afresh.
        const frameSize = `${fw}x${fh}${mirrored ? ' mirrored' : ''}`;
        if (lastFrameSizeRef.current && lastFrameSizeRef.current !== frameSize) {
          footTracker.reset();
          cardTracker.reset();
          maskFilterRef.current?.reset();
          deleteCardPatch(cardFollowRef.current?.patch);
          cardFollowRef.current = null;
        }
        lastFrameSizeRef.current = frameSize;

        if (!frameCanvasRef.current) frameCanvasRef.current = document.createElement('canvas');
        const frameCanvas = frameCanvasRef.current;
        if (frameCanvas.width !== fw) frameCanvas.width = fw;
        if (frameCanvas.height !== fh) frameCanvas.height = fh;
        const frameContext = frameCanvas.getContext('2d', { willReadFrequently: true });
        if (!frameContext) return output;
        frameContext.drawImage(video, 0, 0, vw, vh, 0, 0, fw, fh);
        const currentFrame = cv.imread(frameCanvas) as OpenCvFrame;
        src = currentFrame;
        const lowLight = averageLuminance(currentFrame) < 55;
        markStage('read');

        const displayWidth = Math.max(1, overlayCanvas.clientWidth || fw);
        const displayHeight = Math.max(1, overlayCanvas.clientHeight || fh);
        const rois = computeFrameRois(fw, fh, displayWidth, displayHeight, mirrored);
        output.rois = rois;

        // Segment exactly the clamped foot guide; analyzeFrame checks
        // truncation against this same rectangle, so a foot cut off at the
        // search boundary can never be measured as a shorter foot.
        let segmentation: FrameSegmentation | null = null;
        if (footSegmenterReady && segmentFootFn) {
          if (!segmenterCanvasRef.current) segmenterCanvasRef.current = document.createElement('canvas');
          const prepared = prepareFootSegmenterInput(
            frameCanvas,
            segmenterCanvasRef.current,
            rois.footRoi,
            fw,
            fh
          );
          const mask = prepared ? segmentFootFn(prepared.canvas, performance.now()) : null;
          if (prepared && mask) {
            // Average the probability map over the last few frames so the
            // toe/heel edge does not flicker; a moved ROI starts a new average.
            const { roi, placement } = prepared;
            const segmentationKey = `${roi.x},${roi.y},${roi.width},${roi.height}`;
            const maskFilter = maskFilterRef.current!;
            if (segmentationKey !== lastSegmentationKeyRef.current) {
              maskFilter.reset();
              lastSegmentationKeyRef.current = segmentationKey;
            }
            const filtered = maskFilter.update(mask, trackerTimestamp);
            segmentation = { mask: filtered.mask, roi, placement };
          } else {
            maskFilterRef.current?.reset();
          }
        }

        markStage('seg');
        // The card's corners set the scale for everything, so they are found
        // on the camera's full resolution; only this small crop is read.
        let cardSource: CardSource | null = null;
        if (analysisScale > 1.05 && rois.cardGuide) {
          const region = cardSourceRegion(rois.cardGuide, analysisScale, vw, vh);
          if (!cardCanvasRef.current) cardCanvasRef.current = document.createElement('canvas');
          const cardCanvas = cardCanvasRef.current;
          if (cardCanvas.width !== region.width) cardCanvas.width = region.width;
          if (cardCanvas.height !== region.height) cardCanvas.height = region.height;
          const cardContext = cardCanvas.getContext('2d', { willReadFrequently: true });
          if (cardContext) {
            cardContext.drawImage(video, region.x, region.y, region.width, region.height, 0, 0, region.width, region.height);
            cardImage = cv.imread(cardCanvas) as OpenCvFrame;
            cardSource = { image: cardImage, originX: region.x, originY: region.y, scale: analysisScale };
          }
        }

        // Gravity gives the camera tilt far more precisely than the card's
        // foreshortening; a phone held too far from level is not measured.
        const tiltPrior = currentTiltPrior(fw, fh);
        const cameraTilted = !!tiltPrior && tiltFromVerticalDeg(tiltPrior) > MAX_CAMERA_TILT_DEG;
        const followCard = framesSinceCardSearchRef.current < CARD_FULL_SEARCH_EVERY - 1;
        const { cardDetection, footContour, footOutsideGuide, heelHidden, noWall, cardTracked, cardFollow } = analyzeFrame({
          src,
          frameWidth: fw,
          frameHeight: fh,
          rois,
          segmentation,
          useOpenCvFallback: !footSegmenterReady,
          tiltPrior,
          cardSource,
          liveVideo: true,
          cardFollow: followCard ? cardFollowRef.current : null,
        });
        deleteCardPatch(cardFollowRef.current?.patch);
        cardFollowRef.current = cardFollow;
        framesSinceCardSearchRef.current = cardTracked ? framesSinceCardSearchRef.current + 1 : 0;
        markStage('analyze');
        output.cardDetection = cardDetection;
        drawCardOverlay(overlayContext, cardDetection, 1, 1);
        const cardTracking = cardTracker.update(cardDetection, fw, fh, trackerTimestamp);
        output.cardTracking = cardTracking;
        output.footContour = footContour;
        // The model also outlines faces and hands (it never saw them in
        // training). Only draw the foot once the card shows this is the
        // floor scene, so a face or hand on screen is never outlined.
        if (footContour && cardDetection.detected) drawFootOverlay(overlayContext, footContour, 1, 1);
        const calibration = buildFrameCalibration(
          cardDetection,
          cardTracking,
          lowLight || cameraTilted,
          footOutsideGuide || heelHidden || noWall
        );

        const trackingUpdate = footTracker.update(footContour, calibration, trackerTimestamp);
        output.trackingStatus = trackingUpdate.status;
        let measurement: MeasurementResult | null = null;
        if (trackingUpdate.measurement && trackingUpdate.stabilizedFoot) {
          const tracked = trackingUpdate.measurement;
          measurement = buildMeasurementResultFromMillimeters(
            tracked.lengthMm,
            tracked.widthMm,
            tracked.ppm,
            {
              confidence: tracked.confidence,
              quality: tracked.quality,
              calibrationMode: tracked.calibrationMode,
              homographyValid: tracked.homographyValid,
              lengthUncertaintyMm: tracked.lengthUncertaintyMm,
              warnings: tracked.homographyValid
                ? []
                : ['กำลังใช้ PPM สำรอง ต้องจัดกล้องและบัตรใหม่ก่อนบันทึกผล'],
            }
          );
        }
        output.measurement = measurement;
        output.readiness = createReadiness(
          cardDetection,
          cardTracking,
          footContour,
          trackingUpdate.status,
          measurement,
          lowLight,
          footOutsideGuide,
          cameraTilted,
          heelHidden,
          noWall
        );
      } catch (error) {
        console.warn('[Measurement] Skipped frame after processing error:', error);
        const timestamp = video.currentTime > 0 ? video.currentTime * 1000 : schedulingTime;
        const cardStatus = cardTracker.update(null, fw, fh, timestamp);
        output.cardTracking = cardStatus;
        output.trackingStatus = footTracker.update(null, null, timestamp).status;
      } finally {
        src?.delete();
        cardImage?.delete();
        const processingTime = performance.now() - startedAt;
        processingGate.finish(processingTime);
        if (output.readiness) {
          markStage('rest');
          // OpenCV's heap only grows; a rising value means Mats are leaking.
          if (typeof cv !== 'undefined' && cv.HEAPU8) stageTimes.wasmMB = Math.round(cv.HEAPU8.length / 1e6);
          output.readiness.processingTimeMs = processingTime;
          output.readiness.stageTimesMs = stageTimes;
        }
      }
      return output;
    },
    []
  );

  return { processFrame, resetTracking };
}
