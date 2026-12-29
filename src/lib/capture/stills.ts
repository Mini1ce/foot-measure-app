/* eslint-disable @typescript-eslint/no-explicit-any -- OpenCV.js exposes an untyped global runtime. */
/**
 * Photo mode: measure each still of a burst on its own, keep the answer most
 * of them agree on, and re-measure one still when the user moves a corner of
 * the card or the toe point. The per-frame measurement is the same one live
 * scanning uses (analyzeFrame); only the way frames are combined differs.
 */
import type { CardDetectionResult, FootContourResult, HomographyTransform, Point } from '@/types';
import {
  CAPTURE_AGREE_RANGE_MM,
  CAPTURE_HEEL_INTO_WALL_MM,
  CAPTURE_HEEL_MAX_AHEAD_MM,
  CAPTURE_HEEL_MIN_SEEN_MM,
  CAPTURE_HEEL_ROOM_MM,
  CAPTURE_HEEL_SEARCH_MM,
  CAPTURE_MANUAL_CARD_MAX_RMS_PX,
  CAPTURE_MIN_AGREEING,
  CAPTURE_RIVAL_MM,
  FOOT_SEGMENTER_THRESHOLD,
} from '@/constants';
import {
  createCardHomography,
  distanceOnPlaneMm,
  refineCardHomographyWithCamera,
  type CameraFitReport,
  type CameraTiltPrior,
} from '@/lib/calculations/homography';
import {
  estimateCameraCenter,
  heelImagePoint,
  heelPositionMm,
  markedLengthMm,
  markedWidthMm,
  outlineToePoint,
  visibleHeel,
  wallReferenceFromCard,
} from '@/lib/calculations/footGeometry';
import { detectFootContourFromModelMask } from '@/lib/opencv/footContour';
import { median } from '@/lib/math';
import {
  analyzeFrame,
  buildFrameCalibration,
  LEVEL_TILT_PRIOR,
  nominalFocalPx,
  type CardSource,
  type FrameRois,
  type FrameSegmentation,
} from '@/lib/pipeline/analyzeFrame';

export type StillIssue =
  | 'card'
  | 'foot-not-found'
  | 'foot-outside-guide'
  | 'heel-hidden'
  | 'not-a-foot'
  | 'error';

export interface StillInput {
  src: any;
  frameWidth: number;
  frameHeight: number;
  rois: FrameRois;
  segmentation: FrameSegmentation | null;
  cardSource: CardSource | null;
  tiltPrior?: CameraTiltPrior;
}

export interface StillResult {
  issue: StillIssue | null;
  card: CardDetectionResult;
  foot: FootContourResult | null;
  /** The visible toe edge the length was measured to. */
  toeEdge: Point | null;
  /** From the card's wall-side edge to the toe. heelLineMm() says where the heel is. */
  lengthMm: number;
  widthMm: number;
  confidence: number;
  /** Where the visible heel ends, mm from the card's edge (negative: past it). Null when hidden. */
  heelMm: number | null;
  /** Open floor behind the card: nothing holds the heel at the card's edge. */
  heelUnsure: boolean;
}

/** Same limits the live tracker uses to refuse a hand or a floor patch. */
function plausibleFoot(lengthMm: number, widthMm: number): boolean {
  const ratio = widthMm / lengthMm;
  return lengthMm >= 120 && lengthMm <= 400 && widthMm >= 35 && widthMm <= 190 && ratio >= 0.3 && ratio <= 0.56;
}

export function analyzeStill(input: StillInput): StillResult {
  const { cardDetection: card, footContour: foot, wallContext, footOutsideGuide, heelHidden, noWall } = analyzeFrame({
    ...input,
    tiltPrior: input.tiltPrior,
    useOpenCvFallback: !input.segmentation,
    wholeCard: true,
    heelRoomMm: CAPTURE_HEEL_ROOM_MM,
  });
  const result: StillResult = {
    issue: null, card, foot, toeEdge: null, lengthMm: 0, widthMm: 0, confidence: 0, heelMm: null, heelUnsure: noWall,
  };
  if (!card.measurementReady || !card.homography) return { ...result, issue: 'card' };
  if (!foot?.detected || !foot.heelPoint || !foot.toePoint || !foot.widestPoints) {
    return { ...result, issue: 'foot-not-found' };
  }
  let heelSeen = false;
  if (wallContext) {
    const { wall, camera } = wallContext;
    result.toeEdge = outlineToePoint(foot.contourPoints, card.homography, wall);
    const heel = visibleHeel(foot.contourPoints, card.homography, wall, camera);
    result.heelMm = heel?.endMm ?? null;
    heelSeen = heel !== null && heel.seenMm >= CAPTURE_HEEL_MIN_SEEN_MM &&
      heel.endMm <= CAPTURE_HEEL_MAX_AHEAD_MM && heel.endMm >= -CAPTURE_HEEL_SEARCH_MM;
  }
  result.lengthMm = distanceOnPlaneMm(card.homography, foot.heelPoint, foot.toePoint) ?? 0;
  result.widthMm = distanceOnPlaneMm(card.homography, foot.widestPoints[0], foot.widestPoints[1]) ?? 0;
  if (footOutsideGuide) return { ...result, issue: 'foot-outside-guide' };
  // Nothing holds the heel at the card's edge here, so an unseen heel leaves
  // the length unknown: the outline ends at the ankle, centimetres short.
  if (heelHidden || (noWall && !heelSeen)) return { ...result, issue: 'heel-hidden' };
  if (!plausibleFoot(result.lengthMm, result.widthMm)) return { ...result, issue: 'not-a-foot' };
  const calibration = buildFrameCalibration(
    card,
    { sampleCount: 1, targetSamples: 1, isStable: false, consistency: 1, issue: null, resetRequired: false },
    false,
    false
  );
  if (!calibration || calibration.mode !== 'homography') return { ...result, issue: 'card' };
  result.confidence = Math.min(calibration.confidence, foot.geometryConfidence);
  return result;
}

/**
 * Where the foot starts, mm from the card's wall-side edge: 0 with the heel at
 * the same wall as the card, negative when the stills see it end past the card.
 */
export function heelLineMm(results: StillResult[]): number {
  const seen = results.flatMap(({ heelMm }) => (heelMm === null ? [] : [heelMm]));
  if (seen.length === 0 || seen.length * 2 < results.length) return 0;
  const heel = median(seen);
  const noWall = results.filter(({ heelUnsure }) => heelUnsure).length * 2 > results.length;
  if (noWall) return Math.abs(heel) <= CAPTURE_HEEL_SEARCH_MM ? heel : 0;
  const [least, most] = CAPTURE_HEEL_INTO_WALL_MM;
  return heel <= -least && heel >= -most ? heel : 0;
}

export interface Agreement {
  /** Indices of the stills that agree. */
  members: number[];
  /** Index of the still closest to the agreed size: the one shown. */
  best: number;
  /** From the heel line to the toe. */
  lengthMm: number;
  widthMm: number;
  lengthRangeMm: number;
  confidence: number;
  /** The heel line, mm from the card's wall-side edge (see heelLineMm). */
  heelMm: number;
  heelUnsure: boolean;
}

/**
 * The size most stills agree on. A still whose card outline jumped to another
 * edge gives a different length, so it falls outside the group. Null when no
 * majority of at least CAPTURE_MIN_AGREEING agrees, or when any still is far
 * off: the majority is then too often the wrong outline.
 */
export function agreeingStills(results: StillResult[]): Agreement | null {
  const usable = results
    .map((result, index) => ({ result, index }))
    .filter(({ result }) => result.issue === null)
    .sort((a, b) => a.result.lengthMm - b.result.lengthMm);
  let group: typeof usable = [];
  let groupRange = Infinity;
  for (let start = 0; start < usable.length; start++) {
    let end = start;
    while (
      end + 1 < usable.length &&
      usable[end + 1].result.lengthMm - usable[start].result.lengthMm <= CAPTURE_AGREE_RANGE_MM
    ) end++;
    const range = usable[end].result.lengthMm - usable[start].result.lengthMm;
    const size = end - start + 1;
    if (size > group.length || (size === group.length && range < groupRange)) {
      group = usable.slice(start, end + 1);
      groupRange = range;
    }
  }
  if (group.length < CAPTURE_MIN_AGREEING || group.length * 2 <= usable.length) return null;
  const lengthMm = median(group.map(({ result }) => result.lengthMm));
  if (usable.some(({ result }) => Math.abs(result.lengthMm - lengthMm) > CAPTURE_RIVAL_MM)) return null;
  const widthMm = median(group.map(({ result }) => result.widthMm));
  const off = ({ result }: (typeof group)[number]) =>
    Math.abs(result.lengthMm - lengthMm) + Math.abs(result.widthMm - widthMm) / 2;
  const best = group.reduce((a, b) => (off(b) < off(a) ? b : a));
  const heelMm = heelLineMm(group.map(({ result }) => result));
  return {
    members: group.map(({ index }) => index),
    best: best.index,
    lengthMm: lengthMm - heelMm,
    widthMm,
    lengthRangeMm: groupRange,
    confidence: median(group.map(({ result }) => result.confidence)),
    heelMm,
    heelUnsure: heelMm !== 0 || group.filter(({ result }) => result.heelUnsure).length * 2 > group.length,
  };
}

/** What the user can place by hand on the still, in analysis-frame pixels. */
export interface Marks {
  cardCorners: Point[];
  toe: Point | null;
  /** The end of the heel as seen in the picture. */
  heel: Point | null;
  /** Both sides of the ball of the foot; only used when no outline was found. */
  sides: [Point, Point] | null;
}

export interface MarkedMeasurement {
  homography: HomographyTransform;
  foot: FootContourResult | null;
  toeEdge: Point | null;
  lengthMm: number;
  /** Null until the user marked both sides (no outline). */
  widthMm: number | null;
}

/** Measure a still with the marks as placed. Null when the corners are not a card seen by a camera. */
export function measureMarks(
  input: Pick<StillInput, 'src' | 'frameWidth' | 'frameHeight' | 'segmentation' | 'tiltPrior'>,
  marks: Marks,
  /** The toe was moved by hand: use it instead of the outline's tip. */
  toeMoved: boolean,
  useOutline: boolean,
  /** Measure from marks.heel; otherwise the heel is at the card's wall-side edge. */
  useHeel: boolean
): MarkedMeasurement | null {
  const { frameWidth, frameHeight, segmentation } = input;
  const free = createCardHomography(marks.cardCorners);
  if (!free) return null;
  const focalPx = nominalFocalPx(frameWidth, frameHeight);
  const maxRms = CAPTURE_MANUAL_CARD_MAX_RMS_PX * Math.max(1, frameWidth / 720);
  const fit: CameraFitReport = {};
  // The corners the user did not touch are still exact, so the pose trusts
  // corners and tilt just as the automatic measurement does.
  const tiltPrior = input.tiltPrior ?? LEVEL_TILT_PRIOR;
  const homography = refineCardHomographyWithCamera(
    free, marks.cardCorners, frameWidth, frameHeight, focalPx, maxRms, tiltPrior, fit
  );
  if (!((fit.rmsPx ?? Infinity) <= maxRms)) return null;
  const wall = wallReferenceFromCard(marks.cardCorners, homography);
  if (!wall) return null;
  const camera = estimateCameraCenter(homography, frameWidth, frameHeight, focalPx);
  const outline = useOutline && segmentation
    ? detectFootContourFromModelMask(
        segmentation.mask, segmentation.roi, segmentation.placement, frameWidth, frameHeight,
        FOOT_SEGMENTER_THRESHOLD, marks.cardCorners, homography, { wall, camera, edgeSource: input.src, heelRoomMm: CAPTURE_HEEL_ROOM_MM }
      )
    : null;
  const foot = outline?.detected ? outline : null;
  const toeEdge = toeMoved || !foot ? marks.toe : outlineToePoint(foot.contourPoints, homography, wall);
  const heelMm = useHeel && marks.heel ? heelPositionMm(marks.heel, homography, wall, camera) : 0;
  if (heelMm === null) return null;
  const outlineMm = foot?.heelPoint && foot.toePoint
    ? distanceOnPlaneMm(homography, foot.heelPoint, foot.toePoint)
    : null;
  const lengthMm = toeMoved || !foot
    ? (marks.toe ? markedLengthMm(marks.toe, homography, wall, camera, heelMm) : null)
    : outlineMm && outlineMm - heelMm;
  if (!lengthMm) return null;
  const widthMm = foot?.widestPoints
    ? distanceOnPlaneMm(homography, foot.widestPoints[0], foot.widestPoints[1])
    : marks.sides ? markedWidthMm(marks.sides, homography, wall, camera) : null;
  if (widthMm !== null && !plausibleFoot(lengthMm, widthMm)) return null;
  if (lengthMm < 120 || lengthMm > 400) return null;
  return { homography, foot, toeEdge, lengthMm, widthMm };
}

/** The picture point where a heel `heelMm` from the card's edge shows its end. */
export function heelMark(
  card: CardDetectionResult,
  foot: FootContourResult | null,
  heelMm: number,
  frameWidth: number,
  frameHeight: number,
  fallback: Point
): Point | null {
  const wall = wallReferenceFromCard(card.corners, card.homography);
  if (!wall || !card.homography) return null;
  const camera = estimateCameraCenter(card.homography, frameWidth, frameHeight, nominalFocalPx(frameWidth, frameHeight));
  return heelImagePoint(heelMm, foot?.heelPoint ?? fallback, card.homography, wall, camera);
}
