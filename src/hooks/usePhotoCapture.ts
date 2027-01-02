'use client';
/* eslint-disable @typescript-eslint/no-explicit-any -- OpenCV.js exposes an untyped global runtime. */

import { useCallback, useEffect, useRef, useState, type RefObject } from 'react';
import type { FootSegmentationMask, GuidanceCode } from '@/types';
import {
  CAPTURE_AIM_MIN_INTERVAL_MS,
  CAPTURE_BURST_FRAMES,
  CAPTURE_BURST_INTERVAL_MS,
  CAPTURE_CHECK_VALID_MS,
  CAPTURE_CARD_GUIDE_CHANGES,
  CAPTURE_MIN_AGREEING,
  CAPTURE_HEEL_ROOM,
  CAPTURE_HEEL_WAIT_MS,
  CAPTURE_HINT_AFTER_MS,
  CAPTURE_MANUAL_BUTTON_AFTER_MS,
  CAPTURE_MANUAL_WAIT_MS,
  CAPTURE_READY_WAIT_MS,
  CAPTURE_MAX_MOTION,
  CAPTURE_MIN_RELATIVE_SHARPNESS,
  CAPTURE_STEADY_MS,
  MAX_CAMERA_TILT_DEG,
} from '@/constants';
import { cardAim, footAim, motionBetween, onWallLine, sharpness, toGrey, toGreyThumb, type FootAim } from '@/lib/capture/aim';
import {
  agreeingStills,
  analyzeStill,
  type Agreement,
  type StillInput,
  type StillIssue,
  type StillResult,
} from '@/lib/capture/stills';
import type { CameraTiltPrior } from '@/lib/calculations/homography';
import { prepareFootSegmenterInput } from '@/lib/mediapipe/footSegmenter';
import { detectCard, resetCardSearchThrottle } from '@/lib/opencv/cardDetector';
import {
  analysisFrameSize,
  cardSourceRegion,
  clampRoiToFrame,
  computeFrameRois,
  type FrameRois,
  type FrameSegmentation,
} from '@/lib/pipeline/analyzeFrame';
import { currentTiltPrior, tiltFromVerticalDeg } from '@/lib/sensors/deviceTilt';

declare const cv: any;

type SegmentFoot = (image: HTMLCanvasElement, timestamp: number) => FootSegmentationMask | null;

/** One thing at a time the user has to fix; null when ready to shoot. */
export type AimHint =
  | GuidanceCode
  /** Which way to move the phone so the card meets the blue line. */
  | 'move-to-toes'
  | 'move-to-wall'
  /** The leg covers the end of the heel. */
  | 'show-heel'
  | 'steady'
  | 'checking'
  | null;

export interface AimState {
  foot: boolean;
  card: boolean;
  line: boolean;
  level: boolean;
  still: boolean;
  hint: AimHint;
  /** Time since the camera was ready passed the hint / button delays. */
  showHint: boolean;
  showButton: boolean;
}

const INITIAL_AIM: AimState = {
  foot: false, card: false, line: false, level: false, still: false,
  hint: 'checking', showHint: false, showButton: false,
};

interface Still {
  canvas: HTMLCanvasElement;
  tiltPrior?: CameraTiltPrior;
  sharpness: number;
}

/** Everything the review screen needs about the still it shows. */
export interface ReviewStill {
  canvas: HTMLCanvasElement;
  frameWidth: number;
  frameHeight: number;
  rois: FrameRois;
  segmentation: FrameSegmentation | null;
  tiltPrior?: CameraTiltPrior;
  result: StillResult;
}

export type BurstOutcome =
  | { kind: 'agreed'; still: ReviewStill; agreement: Agreement; stills: StillResult[] }
  /** The stills disagree: the outline must be checked by hand before a size is shown. */
  | { kind: 'unsure'; still: ReviewStill; stills: StillResult[] }
  /** Card found, foot not: the user marks the toe and the sides. */
  | { kind: 'mark-foot'; still: ReviewStill; stills: StillResult[] }
  | { kind: 'failed'; reason: StillIssue; stills: StillResult[] };

export type PhotoPhase = 'aiming' | 'shooting' | 'analysing' | 'done';

const THUMB_WIDTH = 96;
/** The thumbnail is averaged down from a copy this many times wider. */
const THUMB_FACTOR = 4;
const SHARP_WIDTH = 270;

export function releaseCanvas(canvas: HTMLCanvasElement): void {
  // Safari keeps a canvas's memory until its size is zero.
  canvas.width = 0;
  canvas.height = 0;
}

function sampleGrey(
  source: CanvasImageSource, sourceWidth: number, sourceHeight: number, canvas: HTMLCanvasElement, width: number, factor = 1
) {
  const readWidth = width * factor;
  const height = Math.max(1, Math.round((width * sourceHeight) / sourceWidth)) * factor;
  if (canvas.width !== readWidth) canvas.width = readWidth;
  if (canvas.height !== height) canvas.height = height;
  const context = canvas.getContext('2d', { willReadFrequently: true });
  if (!context) return null;
  context.drawImage(source, 0, 0, readWidth, height);
  const { data } = context.getImageData(0, 0, readWidth, height);
  return factor > 1 ? toGreyThumb(data, readWidth, factor) : toGrey(data);
}

/** The card area at full camera resolution, as an OpenCV image. The caller deletes `image`. */
function readCardSource(
  source: HTMLCanvasElement | HTMLVideoElement, fullWidth: number, fullHeight: number, scale: number, rois: FrameRois
): StillInput['cardSource'] {
  if (scale <= 1.05 || !rois.cardGuide) return null;
  const region = cardSourceRegion(rois.cardGuide, scale, fullWidth, fullHeight);
  const crop = document.createElement('canvas');
  crop.width = region.width;
  crop.height = region.height;
  const context = crop.getContext('2d', { willReadFrequently: true });
  if (!context) return null;
  context.drawImage(source, region.x, region.y, region.width, region.height, 0, 0, region.width, region.height);
  const image = cv.imread(crop);
  releaseCanvas(crop);
  return { image, originX: region.x, originY: region.y, scale };
}

/** Stills look further down than the foot guide, so a heel past the card is not cut off. */
function withHeelRoom(rois: FrameRois, width: number, height: number): FrameRois {
  const { footRoi } = rois;
  return {
    ...rois,
    footRoi: clampRoiToFrame({ ...footRoi, height: footRoi.height * (1 + CAPTURE_HEEL_ROOM) }, width, height),
  };
}

function segmentFrame(
  segment: SegmentFoot | null, frame: HTMLCanvasElement, modelInput: HTMLCanvasElement, rois: FrameRois
): FrameSegmentation | null {
  const prepared = segment ? prepareFootSegmenterInput(frame, modelInput, rois.footRoi, frame.width, frame.height) : null;
  const mask = prepared && segment ? segment(prepared.canvas, performance.now()) : null;
  return prepared && mask ? { mask, roi: prepared.roi, placement: prepared.placement } : null;
}

function growGuide(guide: FrameRois['cardGuide'], change: number): FrameRois['cardGuide'] {
  if (!guide) return guide;
  return {
    x: guide.x - guide.width * change,
    y: guide.y - guide.height * change,
    width: guide.width * (1 + 2 * change),
    height: guide.height * (1 + 2 * change),
  };
}

const pause = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));

/** The reason most stills were refused for; the card first, since everything needs it. */
function mainIssue(results: StillResult[]): StillIssue {
  const counts = new Map<StillIssue, number>();
  for (const { issue } of results) if (issue) counts.set(issue, (counts.get(issue) ?? 0) + 1);
  return [...counts.entries()].sort((a, b) => b[1] - a[1])[0]?.[0] ?? 'error';
}

interface PhotoCaptureOptions {
  videoRef: RefObject<HTMLVideoElement | null>;
  /** The element showing the video: its size decides where the guides lie. */
  viewRef: RefObject<HTMLElement | null>;
  active: boolean;
  opencvReady: boolean;
  segmentFoot: SegmentFoot | null;
  mirrored: boolean;
  onShot: () => void;
  onOutcome: (outcome: BurstOutcome, trigger: 'auto' | 'manual') => void;
}

/**
 * Photo mode: watch the camera with light checks until the foot, the card,
 * the wall line, the tilt and the hand are all right, shoot a burst, then
 * analyse the stills one by one with the camera already out of the way.
 */
export function usePhotoCapture({
  videoRef, viewRef, active, opencvReady, segmentFoot, mirrored, onShot, onOutcome,
}: PhotoCaptureOptions) {
  const [phase, setPhase] = useState<PhotoPhase>('aiming');
  const [aim, setAim] = useState<AimState>(INITIAL_AIM);
  const [progress, setProgress] = useState({ done: 0, total: 0 });
  const [manualWaiting, setManualWaiting] = useState(false);
  const [session, setSession] = useState(0);
  const manualRequestRef = useRef<number | null>(null);
  // The analysis outlives the camera effect: the camera is switched off as
  // soon as the burst is shot. Only a retake or leaving the page ends it.
  const runRef = useRef(0);
  useEffect(() => () => {
    runRef.current++;
  }, []);
  const callbacks = useRef({ onShot, onOutcome, segmentFoot });
  useEffect(() => {
    callbacks.current = { onShot, onOutcome, segmentFoot };
  });

  const restart = useCallback(() => {
    runRef.current++;
    manualRequestRef.current = null;
    setManualWaiting(false);
    setAim(INITIAL_AIM);
    setProgress({ done: 0, total: 0 });
    setPhase('aiming');
    setSession((value) => value + 1);
  }, []);

  const requestShot = useCallback(() => {
    manualRequestRef.current = performance.now();
    setManualWaiting(true);
  }, []);

  useEffect(() => {
    if (!active || !opencvReady) return;
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const thumb = document.createElement('canvas');
    const work = document.createElement('canvas');
    const segmenterInput = document.createElement('canvas');

    let previous: Float32Array | null = null;
    let stillSince: number | null = null;
    let inPlaceSince: number | null = null;
    let startedAt: number | null = null;
    let nextCheckAt = 0;
    let checkFootNext = true;
    /** Card turns in a row that did not end in a confirmed card. */
    let cardMisses = 0;
    let foot: { aim: FootAim; at: number } | null = null;
    let card: { ok: boolean; guidance: GuidanceCode | null; lineOffset: number | null; at: number; confirmed: boolean; heel: 'hidden' | 'partly' | 'seen' } | null = null;
    /** Since when the heel is in view, but not well. */
    let partlySince: number | null = null;
    let lowLight = false;
    let footTook = 0;
    let cardTook = 0;
    // Foot and card are checked in turns, so on a slow phone one result is
    // already old when the other arrives. A result stays good for longer
    // there; otherwise the two are never fresh together and nothing shoots.
    const validFor = () => CAPTURE_CHECK_VALID_MS + 2 * Math.max(footTook, cardTook);

    const geometry = (video: HTMLVideoElement) => {
      const { width, height, scale } = analysisFrameSize(video.videoWidth, video.videoHeight);
      const view = viewRef.current;
      const rois = computeFrameRois(width, height, view?.clientWidth || width, view?.clientHeight || height, mirrored);
      return { width, height, scale, rois };
    };

    const runCheck = (video: HTMLVideoElement, level: boolean) => {
      const { width, height, scale, rois } = geometry(video);
      if (work.width !== width) work.width = width;
      if (work.height !== height) work.height = height;
      const context = work.getContext('2d', { willReadFrequently: true });
      if (!context) return;
      context.drawImage(video, 0, 0, width, height);
      const segment = callbacks.current.segmentFoot;
      const footTurn = checkFootNext && !!segment;
      // Flipped first, so that a check that throws does not take the next turn too.
      checkFootNext = !checkFootNext;
      if (footTurn && segment) {
        const prepared = prepareFootSegmenterInput(work, segmenterInput, rois.footRoi, width, height);
        const mask = prepared && segment(prepared.canvas, performance.now());
        foot = { aim: prepared && mask ? footAim(mask, prepared.placement) : 'not-found', at: performance.now() };
      } else {
        let src: any = null;
        let cardSource: StillInput['cardSource'] = null;
        try {
          src = cv.imread(work);
          // Like the stills: another search area each time, because one that
          // fails on this card and floor keeps failing.
          const change = CAPTURE_CARD_GUIDE_CHANGES[cardMisses % CAPTURE_CARD_GUIDE_CHANGES.length];
          const cardRois = { ...rois, cardGuide: growGuide(rois.cardGuide, change) };
          const found = detectCard(src, width, height, {
            guideRect: cardRois.cardGuide,
            throttleColourSearch: true,
            longEdgeAcross: true,
          });
          const seen = cardAim(found, rois.footGuide);
          const footReady = foot?.aim === 'ok' && performance.now() - foot.at <= validFor();
          const askAnyway = !seen.ok && cardMisses % 2 === 1;
          cardMisses++;
          if (footReady && level && (askAnyway || (seen.ok && onWallLine(seen.lineOffset)))) {
            // The quick search accepts about half of the outlines the
            // measurement then refuses, so the last word before shooting is
            // the measurement itself. It also finds cards the quick search
            // keeps missing (white back on a light floor), so it is asked on
            // every second miss too. And it tells whether the heel is in view:
            // stills without it are refused, so they are not worth shooting.
            cardSource = readCardSource(video, video.videoWidth, video.videoHeight, scale, cardRois);
            const stillRois = withHeelRoom(cardRois, width, height);
            const still = analyzeStill({
              src, frameWidth: width, frameHeight: height, rois: stillRois, cardSource,
              segmentation: segmentFrame(segment, work, segmenterInput, stillRois),
              tiltPrior: currentTiltPrior(width, height),
            });
            const confirmed = still.card.measurementReady;
            if (confirmed) cardMisses = 0;
            card = {
              ...(confirmed || seen.ok ? cardAim(still.card, rois.footGuide) : seen),
              at: performance.now(),
              confirmed,
              heel: still.issue === 'heel-hidden' ? 'hidden' : still.heelPartly ? 'partly' : 'seen',
            };
            if (still.issue === null && still.heelPartly) partlySince ??= performance.now();
          } else if (seen.ok || !card?.ok || performance.now() - card.at > validFor() / 2) {
            // (One missed frame does not undo a card seen a moment ago.)
            card = { ...seen, at: performance.now(), confirmed: false, heel: 'seen' };
          }
        } finally {
          src?.delete();
          cardSource?.image.delete();
        }
      }
      return footTurn;
    };

    const shoot = async (video: HTMLVideoElement, trigger: 'auto' | 'manual') => {
      const run = ++runRef.current;
      const stopped = () => run !== runRef.current;
      setPhase('shooting');
      setManualWaiting(false);
      const sharpCanvas = document.createElement('canvas');
      const { width, height, scale, rois } = geometry(video);
      const stills: Still[] = [];
      for (let index = 0; index < CAPTURE_BURST_FRAMES && !stopped(); index++) {
        const canvas = document.createElement('canvas');
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
        const context = canvas.getContext('2d');
        if (!context) break;
        context.drawImage(video, 0, 0);
        const grey = sampleGrey(canvas, canvas.width, canvas.height, sharpCanvas, SHARP_WIDTH);
        stills.push({
          canvas,
          tiltPrior: currentTiltPrior(width, height),
          sharpness: grey ? sharpness(grey, SHARP_WIDTH) : 0,
        });
        if (index < CAPTURE_BURST_FRAMES - 1) await pause(CAPTURE_BURST_INTERVAL_MS);
      }
      releaseCanvas(sharpCanvas);
      if (stopped() || stills.length === 0) {
        stills.forEach((still) => releaseCanvas(still.canvas));
        return;
      }
      callbacks.current.onShot();
      setPhase('analysing');

      // Sharpest first; blurred ones only when needed for a vote.
      stills.sort((a, b) => b.sharpness - a.sharpness);
      const usable = stills.filter((still, index) =>
        index <= CAPTURE_MIN_AGREEING || still.sharpness >= stills[0].sharpness * CAPTURE_MIN_RELATIVE_SHARPNESS);
      const reviews: ReviewStill[] = [];
      setProgress({ done: 0, total: usable.length });
      for (const still of usable) {
        await pause(30); // let the progress paint
        if (stopped()) break;
        reviews.push(analyse(still, width, height, scale, rois, CAPTURE_CARD_GUIDE_CHANGES[reviews.length] ?? 0));
        setProgress({ done: reviews.length, total: usable.length });
      }
      if (stopped()) {
        stills.forEach((still) => releaseCanvas(still.canvas));
        return;
      }
      const outcome = decide(reviews);
      const kept = outcome.kind === 'failed' ? null : outcome.still.canvas;
      stills.forEach((still) => still.canvas !== kept && releaseCanvas(still.canvas));
      setPhase('done');
      callbacks.current.onOutcome(outcome, trigger);
    };

    const analyse = (
      still: Still, width: number, height: number, scale: number, rois: FrameRois, guideChange: number
    ): ReviewStill => {
      const stillRois = withHeelRoom(rois, width, height);
      const searchRois = { ...stillRois, cardGuide: growGuide(rois.cardGuide, guideChange) };
      const frame = document.createElement('canvas');
      const modelInput = document.createElement('canvas');
      frame.width = width;
      frame.height = height;
      let src: any = null;
      let cardSource: StillInput['cardSource'] = null;
      let segmentation: FrameSegmentation | null = null;
      let result: StillResult;
      try {
        const context = frame.getContext('2d', { willReadFrequently: true });
        if (!context) throw new Error('no 2d canvas');
        context.drawImage(still.canvas, 0, 0, width, height);
        src = cv.imread(frame);
        segmentation = segmentFrame(callbacks.current.segmentFoot, frame, modelInput, stillRois);
        cardSource = readCardSource(still.canvas, still.canvas.width, still.canvas.height, scale, searchRois);
        resetCardSearchThrottle(); // each still gets the full search
        result = analyzeStill({
          src, frameWidth: width, frameHeight: height, rois: searchRois, segmentation, cardSource, tiltPrior: still.tiltPrior,
        });
      } catch (error) {
        console.warn('[Photo] still skipped:', error);
        result = {
          issue: 'error',
          card: {
            detected: false, confidence: 0, widthPx: 0, heightPx: 0, corners: null, ppm: 0, homography: null,
            measurementReady: false, quality: 'low', issue: 'not-found', edgeConsistency: 0, perspectiveScore: 0, areaRatio: 0,
          },
          foot: null, toeEdge: null, lengthMm: 0, line: null, widthMm: 0, confidence: 0, heelMm: null, heelUnsure: false,
          heelPartly: false,
        };
      } finally {
        src?.delete();
        cardSource?.image.delete();
        releaseCanvas(frame);
        releaseCanvas(modelInput);
      }
      return {
        canvas: still.canvas, frameWidth: width, frameHeight: height, rois: stillRois, segmentation, tiltPrior: still.tiltPrior,
        result,
      };
    };

    const tick = () => {
      if (cancelled) return;
      const video = videoRef.current;
      if (!video || video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA || video.videoWidth <= 0) {
        timer = setTimeout(tick, 100);
        return;
      }
      const now = performance.now();
      startedAt ??= now;

      // Movement, on a tiny copy: cheap enough for every tick.
      const grey = sampleGrey(video, video.videoWidth, video.videoHeight, thumb, THUMB_WIDTH, THUMB_FACTOR);
      if (grey) {
        const still = previous !== null && motionBetween(previous, grey, THUMB_WIDTH) <= CAPTURE_MAX_MOTION;
        if (!still) stillSince = null;
        else stillSince ??= now;
        previous = grey;
        let light = 0;
        for (const value of grey) light += value;
        lowLight = light / grey.length < 55;
      }
      const { width, height } = analysisFrameSize(video.videoWidth, video.videoHeight);
      const tilt = currentTiltPrior(width, height);
      const level = !tilt || tiltFromVerticalDeg(tilt) <= MAX_CAMERA_TILT_DEG;

      if (now >= nextCheckAt) {
        const from = performance.now();
        let footTurn: boolean | undefined;
        try {
          footTurn = runCheck(video, level);
        } catch (error) {
          console.warn('[Photo] aim check failed:', error);
        }
        const took = performance.now() - from;
        if (footTurn === true) footTook = took;
        else if (footTurn === false) cardTook = took;
        nextCheckAt = performance.now() + Math.max(CAPTURE_AIM_MIN_INTERVAL_MS, took);
      }

      const fresh = (at: number) => performance.now() - at <= validFor();
      const hasModel = callbacks.current.segmentFoot !== null;
      const footFresh = foot && fresh(foot.at) ? foot : null;
      const cardFresh = card && fresh(card.at) ? card : null;
      const footOk = footFresh?.aim === 'ok';
      const cardOk = !!cardFresh?.ok;
      const lineOffset = cardFresh?.lineOffset ?? null;
      const lineOk = cardOk && onWallLine(lineOffset);
      // A better view of the heel is worth a short wait, not a long one.
      const waitForHeel = cardFresh?.heel === 'hidden' ||
        (cardFresh?.heel === 'partly' && (partlySince === null || performance.now() - partlySince < CAPTURE_HEEL_WAIT_MS));
      const steadyFor = stillSince === null ? 0 : performance.now() - stillSince;
      const steady = steadyFor >= CAPTURE_STEADY_MS;

      let hint: AimHint = null;
      if (!level) hint = 'camera-tilted';
      else if (lowLight) hint = 'low-light';
      else if (!footFresh || !cardFresh) hint = 'checking';
      else if (!cardOk) hint = cardFresh.guidance;
      // The wall is at the bottom of the picture. A card above the line has to
      // slide down the screen, which moving the phone toward the toes does.
      else if (!lineOk) hint = (lineOffset ?? 0) < 0 ? 'move-to-toes' : 'move-to-wall';
      else if (footFresh.aim === 'cut-off') hint = 'foot-outside-guide';
      else if (footFresh.aim === 'heel-off-line') hint = 'heel-hidden';
      else if (!footOk) hint = 'foot-not-found';
      else if (waitForHeel) hint = 'show-heel';
      else if (!steady) hint = 'steady';

      const elapsed = now - startedAt;
      const next: AimState = {
        foot: footOk && !waitForHeel, card: cardOk, line: lineOk, level, still: steady, hint,
        showHint: elapsed >= CAPTURE_HINT_AFTER_MS,
        showButton: !hasModel || elapsed >= CAPTURE_MANUAL_BUTTON_AFTER_MS,
      };
      setAim((current) =>
        (Object.keys(next) as (keyof AimState)[]).every((key) => current[key] === next[key]) ? current : next);

      const requestedAt = manualRequestRef.current;
      const manualReady = requestedAt !== null && level &&
        (steady || performance.now() - requestedAt >= CAPTURE_MANUAL_WAIT_MS);
      const inPlace = level && !lowLight && footOk && cardOk && !!cardFresh?.confirmed && !waitForHeel && lineOk;
      if (!inPlace) inPlaceSince = null;
      else inPlaceSince ??= performance.now();
      const autoReady = inPlaceSince !== null &&
        (steady || performance.now() - inPlaceSince >= CAPTURE_READY_WAIT_MS);
      if (autoReady || manualReady) {
        manualRequestRef.current = null;
        void shoot(video, autoReady ? 'auto' : 'manual');
        return;
      }
      timer = setTimeout(tick, 80);
    };
    tick();
    return () => {
      cancelled = true;
      if (timer) clearTimeout(timer);
      releaseCanvas(thumb);
      releaseCanvas(work);
      releaseCanvas(segmenterInput);
    };
  }, [active, opencvReady, mirrored, session, videoRef, viewRef]);

  return { phase, aim, progress, manualWaiting, requestShot, restart };
}

function decide(reviews: ReviewStill[]): BurstOutcome {
  const stills = reviews.map((review) => review.result);
  const agreement = agreeingStills(stills);
  if (agreement) return { kind: 'agreed', still: reviews[agreement.best], agreement, stills };
  const measured = reviews.filter(({ result }) => result.issue === null);
  // Stills are analysed sharpest first, so the first match is the clearest one.
  if (measured.length > 0) return { kind: 'unsure', still: measured[0], stills };
  const reason = mainIssue(stills);
  const withCard = reviews.find(({ result }) => result.card.measurementReady && result.card.corners);
  if (withCard && (reason === 'foot-not-found' || reason === 'not-a-foot')) {
    return { kind: 'mark-foot', still: withCard, stills };
  }
  return { kind: 'failed', reason, stills };
}
