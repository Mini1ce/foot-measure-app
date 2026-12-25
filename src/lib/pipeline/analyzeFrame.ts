/* eslint-disable @typescript-eslint/no-explicit-any -- OpenCV.js exposes an untyped global runtime. */
/**
 * Pure per-frame measurement pipeline shared by the React hook and the
 * offline accuracy simulation (scripts/accuracy-sim.cjs). It has no DOM,
 * React, or MediaPipe dependency: segmentation runs outside and is passed in.
 */
import { isOpenFloorBehindCard, wallCueBehindCard, type WallCue } from '@/lib/opencv/wallCheck';
import type {
  CardDetectionResult,
  CardTrackingStatus,
  FootContourResult,
  FootROI,
  FootSegmentationMask,
  LetterboxPlacement,
  Point,
} from '@/types';
import {
  colourOutlineAlternatives,
  enclosingCardAlternatives,
  detectCard,
  outsideInCardCorners,
  outwardEdgeAlternatives,
  parallelEdgeAlternatives,
  followCardPatch,
  cardPatchAround,
  withCardCorners,
  type CardPatch,
} from '@/lib/opencv/cardDetector';
import {
  detectFootContour,
  detectFootContourFromModelMask,
  type WallMeasurementContext,
} from '@/lib/opencv/footContour';
import { estimateCameraCenter, wallReferenceFromCard } from '@/lib/calculations/footGeometry';
import {
  calculateDisplayGuideRects,
  calculateObjectCoverGeometry,
  displayRectToSource,
} from '@/lib/camera/objectCover';
import { fitCardPose } from '@/lib/opencv/cardPose';
import { clamp01 } from '@/lib/math';
import { isValidPPM } from '@/lib/calculations/dimensions';
import {
  createCardHomography,
  refineCardHomographyWithCamera,
  type CameraFitReport,
  type CameraTiltPrior,
} from '@/lib/calculations/homography';
import { cardTrackingReference, type FootFrameCalibration } from '@/lib/tracking/footTracker';
import {
  ANALYSIS_SHORT_SIDE_PX,
  CAMERA_LEVEL_PRIOR_SIGMA_DEG,
  CARD_CAMERA_FIT_MAX_RMS_PX,
  CARD_CONFIDENCE_THRESHOLD,
  CARD_MAX_MEASUREMENT_AREA_RATIO,
  CARD_POSE_LEVEL_SIGMA_DEG,
  CARD_POSE_MIN_SCORE,
  CARD_MIN_MEASUREMENT_AREA_RATIO,
  FOOT_SEGMENTER_THRESHOLD,
  HEEL_VISIBLE_MAX_GAP_MM,
} from '@/constants';

/**
 * Nominal field of view across the long side of a phone's main camera
 * (24-28 mm equivalent lens). Only used to estimate camera height for the
 * small parallax correction; a 10% error changes results by about 0.3 mm.
 */
export const NOMINAL_LONG_SIDE_FOV_DEG = 67;

export function nominalFocalPx(frameWidth: number, frameHeight: number): number {
  return (Math.max(frameWidth, frameHeight) / 2) / Math.tan((NOMINAL_LONG_SIDE_FOV_DEG * Math.PI) / 360);
}

export interface FrameRois {
  /** Foot guide mapped to source pixels (may extend past the frame). */
  footGuide: FootROI;
  /** Foot guide clamped to integer in-frame pixels: the segmentation ROI. */
  footRoi: FootROI;
  /** Card guide in source pixels, or null when the display is unknown. */
  cardGuide: FootROI | null;
}

/** Integer, in-frame ROI: the same rectangle segmentation and contour search use. */
export function clampRoiToFrame(roi: FootROI, frameWidth: number, frameHeight: number): FootROI {
  const x = Math.max(0, Math.min(frameWidth, Math.floor(roi.x)));
  const y = Math.max(0, Math.min(frameHeight, Math.floor(roi.y)));
  return {
    x,
    y,
    width: Math.max(0, Math.min(frameWidth - x, Math.ceil(roi.width))),
    height: Math.max(0, Math.min(frameHeight - y, Math.ceil(roi.height))),
  };
}

export function computeFrameRois(
  frameWidth: number,
  frameHeight: number,
  displayWidth: number,
  displayHeight: number,
  /** Right-foot layout: foot guide on the right, card guide on the left. */
  mirrored = false
): FrameRois {
  const cover = calculateObjectCoverGeometry(frameWidth, frameHeight, displayWidth, displayHeight);
  const guides = calculateDisplayGuideRects(displayWidth, displayHeight, mirrored);
  const footGuide = cover && guides
    ? displayRectToSource(cover, guides.foot)
    : {
        x: frameWidth * (mirrored ? 1 - 0.08 - 0.68 : 0.08),
        y: frameHeight * 0.04,
        width: frameWidth * 0.68,
        height: frameHeight * 0.91,
      };
  return {
    footGuide,
    footRoi: clampRoiToFrame(footGuide, frameWidth, frameHeight),
    cardGuide: cover && guides ? displayRectToSource(cover, guides.card) : null,
  };
}

export interface FrameSegmentation {
  mask: FootSegmentationMask;
  roi: FootROI;
  placement: LetterboxPlacement;
}

/** Size the live pipeline analyses a camera frame at, and the scale back. */
export function analysisFrameSize(videoWidth: number, videoHeight: number): { width: number; height: number; scale: number } {
  const scale = Math.max(1, Math.min(videoWidth, videoHeight) / ANALYSIS_SHORT_SIDE_PX);
  return { width: Math.round(videoWidth / scale), height: Math.round(videoHeight / scale), scale };
}

/** Part of the camera frame at full resolution, around the card guide. */
export interface CardSource {
  /** RGBA OpenCV Mat. */
  image: any;
  /** Its top-left pixel in the full-resolution frame. */
  originX: number;
  originY: number;
  /** Full-resolution pixels per analysis-frame pixel (>= 1). */
  scale: number;
}

/**
 * Full-resolution crop (in full-resolution pixels) that card detection reads:
 * the card guide's search area plus a margin.
 */
export function cardSourceRegion(
  cardGuide: FootROI,
  scale: number,
  fullWidth: number,
  fullHeight: number
): FootROI {
  const padX = cardGuide.width * 0.6;
  const padY = cardGuide.height * 0.6;
  const x = Math.max(0, Math.floor((cardGuide.x - padX) * scale));
  const y = Math.max(0, Math.floor((cardGuide.y - padY) * scale));
  const right = Math.min(fullWidth, Math.ceil((cardGuide.x + cardGuide.width + padX) * scale));
  const bottom = Math.min(fullHeight, Math.ceil((cardGuide.y + cardGuide.height + padY) * scale));
  return { x, y, width: Math.max(1, right - x), height: Math.max(1, bottom - y) };
}

export interface FrameAnalysisInput {
  src: any;
  frameWidth: number;
  frameHeight: number;
  rois: FrameRois;
  /** Model output for rois.footRoi, or null when the model did not run. */
  segmentation: FrameSegmentation | null;
  /** Use the OpenCV colour/shape detector when no model is available. */
  useOpenCvFallback?: boolean;
  /**
   * Snap the model's toe outline to the camera image's sub-pixel edge
   * (default true). Off only for A/B comparisons on validation data.
   */
  refineToeEdge?: boolean;
  /**
   * Camera tilt prior for the card pose: from the phone's gravity sensor
   * when available. Undefined means "no sensor": the straight-down shot the
   * app asks for is used as a weak prior. Null disables any prior.
   */
  tiltPrior?: CameraTiltPrior | null;
  /** Full-resolution crop for card detection (analysis frame is downscaled). */
  cardSource?: CardSource | null;
  /** Consecutive live frames: lets costly fallback searches skip frames. */
  liveVideo?: boolean;
  /**
   * Fit the card outline as one rigid card (stills): steadier than edge by
   * edge, but too slow for every live frame.
   */
  wholeCard?: boolean;
  /** Keep this much foot outline past the card's wall-side edge, mm (see WallMeasurementContext). */
  heelRoomMm?: number;
  /**
   * The card accepted on the previous live frame. It is followed (its
   * outline shifted with the image) instead of searched for when its patch
   * is found again close by.
   */
  cardFollow?: CardFollow | null;
}

/** A card accepted on a live frame, for following it on the next one. */
export interface CardFollow {
  /** The accepted detection, analysis-frame pixels. */
  detection: CardDetectionResult;
  /** Patch of the card-detection image (cardSource crop, or the frame). */
  patch: CardPatch;
  /** Where that image sat: crop origin and scale (0, 0, 1 for the frame). */
  originX: number;
  originY: number;
  scale: number;
}

/** "Held level" prior used when no gravity reading is available. */
export const LEVEL_TILT_PRIOR: CameraTiltPrior = {
  down: [0, 0, 1],
  sigmaRad: (CAMERA_LEVEL_PRIOR_SIGMA_DEG * Math.PI) / 180,
};

export interface FrameAnalysis {
  cardDetection: CardDetectionResult;
  footContour: FootContourResult | null;
  /** The card's wall-side edge and the camera, when the card is ready. */
  wallContext: WallMeasurementContext | null;
  footOutsideGuide: boolean;
  /** Heel-against-wall frame whose heel can't be seen at the wall line. */
  heelHidden: boolean;
  /** Open floor behind the card: nothing stops the heel at the card's edge. */
  noWall: boolean;
  wallCue: WallCue | null;
  /** The card outline was followed from input.cardFollow, not searched. */
  cardTracked: boolean;
  /** Follow state for the next frame (caller deletes its patch), or null. */
  cardFollow: CardFollow | null;
}

/**
 * A card outline grown from a printed box must have floor outside this share
 * of its three most floor-like edges. Replays: whole card 0.87-0.92; outlines
 * with an edge on the card's print 0.25-0.74.
 */
const GROWN_CARD_MIN_FLOOR_SHARE = 0.8;

function quadArea(corners: Point[]): number {
  let twice = 0;
  for (let index = 0; index < corners.length; index++) {
    const point = corners[index];
    const next = corners[(index + 1) % corners.length];
    twice += point.x * next.y - next.x * point.y;
  }
  return Math.abs(twice) / 2;
}

/** Point inside a convex quad (either winding), with a tolerance in px. */
function insideQuad(point: Point, corners: Point[], tolerancePx: number): boolean {
  let sign = 0;
  for (let index = 0; index < 4; index++) {
    const a = corners[index];
    const b = corners[(index + 1) % 4];
    const length = Math.hypot(b.x - a.x, b.y - a.y);
    if (!(length > 0)) return false;
    const side = ((b.x - a.x) * (point.y - a.y) - (b.y - a.y) * (point.x - a.x)) / length;
    if (Math.abs(side) <= tolerancePx) continue;
    if (sign === 0) sign = Math.sign(side);
    else if (Math.sign(side) !== sign) return false;
  }
  return true;
}

/**
 * The detected card with its outline fitted again as one rigid card. The
 * pose already is a camera view, so its homography is used as it is.
 */
function fitWholeCard(
  detected: CardDetectionResult,
  outline: Point[],
  image: any,
  crop: CardSource | null,
  toFrame: (corners: Point[]) => Point[],
  input: FrameAnalysisInput,
  focalPx: number
): CardDetectionResult {
  const { frameWidth, frameHeight } = input;
  const scale = crop?.scale ?? 1;
  const fit = fitCardPose(
    image,
    outline,
    {
      focalPx: focalPx * scale,
      centerX: (frameWidth / 2) * scale - 0.5 - (crop?.originX ?? 0),
      centerY: (frameHeight / 2) * scale - 0.5 - (crop?.originY ?? 0),
    },
    input.tiltPrior ?? { down: [0, 0, 1], sigmaRad: (CARD_POSE_LEVEL_SIGMA_DEG * Math.PI) / 180 }
  );
  if (!fit) return { ...detected, measurementReady: false, issue: detected.issue ?? 'wrong-shape' };
  const corners = toFrame(fit.corners);
  const areaRatio = quadArea(corners) / (frameWidth * frameHeight);
  const issue: CardDetectionResult['issue'] =
    fit.score < CARD_POSE_MIN_SCORE ? 'wrong-shape'
    : areaRatio < CARD_MIN_MEASUREMENT_AREA_RATIO ? 'too-small'
    : areaRatio > CARD_MAX_MEASUREMENT_AREA_RATIO ? 'too-large'
    : null;
  const confidence = clamp01(CARD_CONFIDENCE_THRESHOLD + (0.3 * (fit.score - CARD_POSE_MIN_SCORE)) / 0.5);
  return withCardCorners(
    {
      ...detected,
      confidence,
      quality: issue ? 'low' : confidence >= 0.8 ? 'high' : 'medium',
      measurementReady: issue === null,
      issue,
      edgeConsistency: fit.edgeShare,
      perspectiveScore: 1,
      areaRatio,
      down: fit.down,
    },
    corners
  );
}

/** Heel end of the foot guide, as a share of its height: about 80 mm. */
const LEG_ZONE_SHARE = 0.25;

export function analyzeFrame(input: FrameAnalysisInput): FrameAnalysis {
  const { src, frameWidth, frameHeight, rois, segmentation } = input;
  const focalPx = nominalFocalPx(frameWidth, frameHeight);
  const tiltPrior = input.tiltPrior === undefined ? LEVEL_TILT_PRIOR : input.tiltPrior;
  const maxFitRmsPx = CARD_CAMERA_FIT_MAX_RMS_PX * Math.max(1, frameWidth / 720);
  const fitRms = (corners: Point[]): number => {
    const homography = createCardHomography(corners);
    if (!homography) return Infinity;
    const fit: CameraFitReport = {};
    refineCardHomographyWithCamera(homography, corners, frameWidth, frameHeight, focalPx, maxFitRmsPx, tiltPrior, fit);
    // Ungated cost, so two edge fixes that each still fail the gate alone
    // can be found one after the other; the gate below decides readiness.
    return fit.costPx ?? Infinity;
  };
  // Card corners are found on the full-resolution crop when one is given
  // (the analysis frame is downscaled for speed); every outline is mapped to
  // analysis-frame coordinates, with its sub-pixel precision, before scoring.
  const hires = input.cardSource && rois.cardGuide ? input.cardSource : null;
  const toFrame = (corners: Point[]): Point[] => (hires
    ? corners.map((point) => ({
        x: (point.x + hires.originX + 0.5) / hires.scale - 0.5,
        y: (point.y + hires.originY + 0.5) / hires.scale - 0.5,
      }))
    : corners);
  const cardImage = hires ? hires.image : src;
  const imageOriginX = hires ? hires.originX : 0;
  const imageOriginY = hires ? hires.originY : 0;
  const imageScale = hires ? hires.scale : 1;
  const follow = input.cardFollow;
  let tracked: CardDetectionResult | null = null;
  if (
    follow?.detection.corners &&
    follow.originX === imageOriginX &&
    follow.originY === imageOriginY &&
    follow.scale === imageScale
  ) {
    const shift = followCardPatch(cardImage, follow.patch);
    if (shift) {
      const dx = shift.x / imageScale;
      const dy = shift.y / imageScale;
      tracked = withCardCorners(
        follow.detection,
        follow.detection.corners.map((point) => ({ x: point.x + dx, y: point.y + dy }))
      );
    }
  }
  let detectedLocal: CardDetectionResult | null = null;
  if (!tracked && hires && rois.cardGuide) {
    const guide = rois.cardGuide;
    detectedLocal = detectCard(hires.image, hires.image.cols, hires.image.rows, {
      guideRect: {
        x: guide.x * hires.scale - hires.originX,
        y: guide.y * hires.scale - hires.originY,
        width: guide.width * hires.scale,
        height: guide.height * hires.scale,
      },
      frameArea: frameWidth * frameHeight * hires.scale * hires.scale,
      throttleColourSearch: input.liveVideo === true,
      longEdgeAcross: true,
    });
    if (!detectedLocal.detected) detectedLocal = null;
  }
  let detected = tracked ?? detectedLocal ?? detectCard(src, frameWidth, frameHeight, {
    guideRect: rois.cardGuide,
    throttleColourSearch: input.liveVideo === true,
    longEdgeAcross: true,
  });
  const localImage = detectedLocal ? cardImage : src;
  const mapLocal = detectedLocal ? toFrame : (corners: Point[]) => corners;
  let localCorners = detected.corners;
  const fitted = input.wholeCard && localCorners && !tracked
    ? fitWholeCard(detected, localCorners, localImage, detectedLocal ? hires : null, mapLocal, input, focalPx)
    : null;
  // A card-shaped box printed on the card (ID card fronts, a bank card's
  // art) is found instead of the card and refused as too small. Look for
  // the card itself around it: a larger outline of card shape that holds
  // the box and that a real camera explains.
  if (!fitted && detected.issue === 'too-small' && localCorners && !tracked) {
    const inner = localCorners;
    const options = enclosingCardAlternatives(localImage, inner);
    let grown: Point[] | null = null;
    let grownFloor = 0;
    let grownCost = Infinity;
    for (const option of options) {
      const corners = option.corners;
      const framed = mapLocal(corners);
      const cost = fitRms(framed);
      if (!inner.every((point) => insideQuad(point, corners, 2))) continue;
      if (quadArea(framed) < frameWidth * frameHeight * CARD_MIN_MEASUREMENT_AREA_RATIO) continue;
      // The card itself has floor all round it (but for the wall side); a
      // box inside the card, or an outline with an edge still on the card,
      // does not. The camera gate below still decides, after the edges are
      // refined.
      if (
        option.floorShare >= GROWN_CARD_MIN_FLOOR_SHARE &&
        cost <= maxFitRmsPx * 2 &&
        (option.floorShare > grownFloor + 0.02 || (option.floorShare > grownFloor - 0.02 && cost < grownCost))
      ) {
        grown = corners;
        grownFloor = Math.max(grownFloor, option.floorShare);
        grownCost = cost;
      }
    }
    if (grown) {
      localCorners = grown;
      detected = { ...withCardCorners(detected, mapLocal(grown)), measurementReady: true, issue: null };
    }
  }
  // An edge search can take a grout line or the magnetic stripe for a faint
  // card edge. Keep whichever outline (edges, or the colour boundary against
  // the floor) a camera held about level explains best.
  // A followed outline already won this selection on the frame it was
  // found; re-running it every frame only makes the outline jump.
  if (!fitted && detected.measurementReady && localCorners && !tracked) {
    let bestCost = fitRms(mapLocal(localCorners));
    let candidates = colourOutlineAlternatives(localImage, localCorners);
    const fromOutside = outsideInCardCorners(localImage, localCorners);
    if (fromOutside) candidates.push(fromOutside);
    // Greedy: each round tries moving one edge outward (off the magnetic
    // stripe onto the card's own edge) from the best outline so far.
    for (let round = 0; round < 4; round++) {
      const current: Point[] = localCorners!;
      candidates = [
        ...candidates,
        ...outwardEdgeAlternatives(localImage, current),
        ...parallelEdgeAlternatives(localImage, current),
      ];
      let improved = false;
      for (const corners of candidates) {
        const moved = Math.max(...corners.map((point, index) =>
          Math.hypot(point.x - current[index].x, point.y - current[index].y)
        ));
        if (moved < 0.75) continue;
        const cost = fitRms(mapLocal(corners));
        if (cost < bestCost - 0.15) {
          bestCost = cost;
          localCorners = corners;
          improved = true;
        }
      }
      candidates = [];
      if (!improved) break;
    }
  }
  if (localCorners && (detectedLocal || localCorners !== detected.corners)) {
    detected = withCardCorners(detected, mapLocal(localCorners));
  }
  const cameraFit: CameraFitReport = {};
  const cardDetection = fitted ?? (detected.homography && detected.corners
    ? {
        ...detected,
        homography: refineCardHomographyWithCamera(
          detected.homography,
          detected.corners,
          frameWidth,
          frameHeight,
          focalPx,
          maxFitRmsPx,
          tiltPrior,
          cameraFit
        ),
      }
    : detected);
  // Corners no held-still pinhole camera could see (one edge snapped to the
  // stripe or a grout line) would otherwise fall back to the free 8-parameter
  // homography, which turns a few pixels into centimetres at the toe.
  if (
    !fitted &&
    cardDetection.measurementReady &&
    !((cameraFit.rmsPx ?? Infinity) <= maxFitRmsPx)
  ) {
    cardDetection.measurementReady = false;
    cardDetection.issue = 'wrong-shape';
  }
  const geometryHomography = cardDetection.measurementReady ? cardDetection.homography : null;
  const wall = geometryHomography ? wallReferenceFromCard(cardDetection.corners, geometryHomography) : null;
  const wallContext: WallMeasurementContext | null = wall && geometryHomography
    ? {
        wall,
        camera: estimateCameraCenter(
          geometryHomography,
          frameWidth,
          frameHeight,
          nominalFocalPx(frameWidth, frameHeight)
        ),
        edgeSource: input.refineToeEdge === false ? undefined : src,
        heelRoomMm: input.heelRoomMm,
      }
    : null;

  let footContour: FootContourResult | null = null;
  if (segmentation) {
    footContour = detectFootContourFromModelMask(
      segmentation.mask,
      segmentation.roi,
      segmentation.placement,
      frameWidth,
      frameHeight,
      FOOT_SEGMENTER_THRESHOLD,
      cardDetection.corners,
      geometryHomography,
      wallContext
    );
  } else if (input.useOpenCvFallback) {
    footContour = detectFootContour(
      src,
      rois.footRoi,
      frameWidth,
      frameHeight,
      cardDetection.corners,
      geometryHomography,
      wallContext
    );
  }

  // A foot touching the search boundary may be cut off; never measure it.
  const roi = rois.footRoi;
  const margin = Math.max(4, Math.min(roi.width, roi.height) * 0.015);
  const checkedPoints = footContour?.measuredRegionPoints ?? footContour?.contourPoints ?? [];
  // In a still, what touches the border next to the heel or past the card's
  // edge is the leg. It changes neither the toe nor the ball of the foot.
  const isLeg = (point: Point): boolean => {
    if (!wall || !input.heelRoomMm) return false;
    const [a, b] = wall.imageLine;
    const lineY = a.y + ((b.y - a.y) * (point.x - a.x)) / (b.x - a.x);
    return point.y > lineY - roi.height * LEG_ZONE_SHARE;
  };
  const footOutsideGuide = !!footContour?.detected && checkedPoints.some(
    (point) =>
      (point.x <= roi.x + margin ||
        point.y <= roi.y + margin ||
        point.x >= roi.x + roi.width - margin ||
        point.y >= roi.y + roi.height - margin) &&
      !isLeg(point)
  );
  const wallCue = wall && cardDetection.corners ? wallCueBehindCard(src, cardDetection.corners, wall.imageLine, footContour?.contourPoints ?? []) : null;
  const noWall = isOpenFloorBehindCard(wallCue, input.heelRoomMm !== undefined);
  const heelHidden =
    !!footContour?.detected &&
    !!wall &&
    (footContour.heelGapMm ?? 0) > HEEL_VISIBLE_MAX_GAP_MM &&
    !heelEndClippedBySearchArea(footContour.contourPoints, wall.imageLine, roi, margin);
  let cardFollow: CardFollow | null = null;
  if (input.liveVideo && cardDetection.measurementReady && cardDetection.corners) {
    const inImage = cardDetection.corners.map((point) => ({
      x: (point.x + 0.5) * imageScale - 0.5 - imageOriginX,
      y: (point.y + 0.5) * imageScale - 0.5 - imageOriginY,
    }));
    const patch = cardPatchAround(cardImage, inImage);
    if (patch) {
      cardFollow = { detection: cardDetection, patch, originX: imageOriginX, originY: imageOriginY, scale: imageScale };
    }
  }
  return {
    cardDetection,
    wallContext,
    footContour,
    footOutsideGuide,
    heelHidden,
    noWall,
    wallCue,
    cardTracked: !!tracked && cardDetection.measurementReady,
    cardFollow,
  };
}

/**
 * True when the outline's wall end is cut by the foot search area rather than
 * ending on its own: the foot runs on out of the box toward the wall (wall
 * line placed below the guide), which is not a heel hidden under the leg.
 */
function heelEndClippedBySearchArea(
  points: Point[],
  wallLine: [Point, Point],
  roi: FootROI,
  margin: number
): boolean {
  const [a, b] = wallLine;
  const length = Math.hypot(b.x - a.x, b.y - a.y);
  if (!(length > 0) || points.length === 0) return false;
  const distance = (p: Point) => Math.abs((b.x - a.x) * (a.y - p.y) - (a.x - p.x) * (b.y - a.y)) / length;
  let nearest = points[0];
  for (const point of points) if (distance(point) < distance(nearest)) nearest = point;
  return (
    nearest.x <= roi.x + margin ||
    nearest.y <= roi.y + margin ||
    nearest.x >= roi.x + roi.width - margin ||
    nearest.y >= roi.y + roi.height - margin
  );
}

/**
 * Per-frame calibration for the foot tracker. Each foot sample is measured on
 * this frame's own card plane, so a briefly re-locking card tracker must not
 * discard the foot track. The PPM preview still needs a stable card; saving
 * still requires cardStable through canCaptureMeasurement.
 */
export function buildFrameCalibration(
  cardDetection: CardDetectionResult,
  cardTracking: CardTrackingStatus,
  lowLight: boolean,
  footOutsideGuide: boolean
): FootFrameCalibration | null {
  const homographyReady = cardDetection.measurementReady && !!cardDetection.homography;
  const ppmUsable =
    cardDetection.detected &&
    cardDetection.confidence >= CARD_CONFIDENCE_THRESHOLD &&
    isValidPPM(cardDetection.ppm) &&
    (cardTracking.isStable || homographyReady);
  if (!ppmUsable || lowLight || footOutsideGuide) return null;

  const confidence = Math.min(
    cardDetection.confidence,
    cardDetection.edgeConsistency,
    cardDetection.perspectiveScore,
    cardTracking.isStable ? cardTracking.consistency : 1
  );
  if (homographyReady && cardDetection.homography) {
    return {
      mode: 'homography',
      ppm: cardDetection.ppm,
      confidence,
      homography: cardDetection.homography,
      fallbackReference: null,
    };
  }
  const fallbackReference = cardTracking.isStable
    ? cardTrackingReference(cardDetection.corners)
    : null;
  return fallbackReference
    ? {
        mode: 'ppm-fallback',
        ppm: cardDetection.ppm,
        confidence: Math.min(0.45, confidence),
        homography: null,
        fallbackReference,
      }
    : null;
}
