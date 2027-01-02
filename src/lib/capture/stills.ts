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
  CAPTURE_HEEL_GOOD_TURN_DEG,
  CAPTURE_HEEL_MAX_AHEAD_MM,
  CAPTURE_HEEL_MIN_SEEN_MM,
  CAPTURE_HEEL_PAST_WALL_MM,
  CAPTURE_HEEL_ROOM_MM,
  CAPTURE_HEEL_SEARCH_MM,
  CAPTURE_HEEL_WALL_MAX_MM,
  CAPTURE_HEEL_WALL_SHARE,
  CAPTURE_MANUAL_CARD_MAX_RMS_PX,
  CAPTURE_MIN_AGREEING,
  CAPTURE_RIVAL_MM,
  CAPTURE_WALL_EXTRA_MM,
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
  besideToe,
  estimateCameraCenter,
  footLine,
  heelImagePoint,
  heelPositionMm,
  lengthAlongFoot,
  markedWidthMm,
  toePositionMm,
  visibleHeel,
  wallReferenceFromCard,
  type FootLine,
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
  /** From the card's wall-side edge to the toe, square to that edge; only compares stills. */
  lengthMm: number;
  /** Both ends of the foot and the way it points; see footLengthMm(). */
  line: FootLine | null;
  widthMm: number;
  confidence: number;
  /** Where the visible heel ends, mm from the card's edge (negative: past it). Null when hidden. */
  heelMm: number | null;
  /** Open floor behind the card: nothing holds the heel at the card's edge. */
  heelUnsure: boolean;
  /** Without a wall: the leg covers enough of the heel to make its end a guess. */
  heelPartly: boolean;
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
    issue: null, card, foot, toeEdge: null, lengthMm: 0, line: null, widthMm: 0, confidence: 0, heelMm: null, heelUnsure: noWall, heelPartly: false,
  };
  if (!card.measurementReady || !card.homography) return { ...result, issue: 'card' };
  if (!foot?.detected || !foot.heelPoint || !foot.toePoint || !foot.widestPoints) {
    return { ...result, issue: 'foot-not-found' };
  }
  let heelSeen = false;
  if (wallContext) {
    const { wall, camera } = wallContext;
    const heel = visibleHeel(foot.contourPoints, card.homography, wall, camera);
    const line = footLine(foot.contourPoints, card.homography, wall, camera, heel?.minorMm ?? null);
    result.line = line;
    result.toeEdge = line?.toeImage ?? null;
    result.heelMm = heel?.endMm ?? null;
    heelSeen = heel !== null && heel.seenMm >= CAPTURE_HEEL_MIN_SEEN_MM &&
      heel.endMm <= CAPTURE_HEEL_MAX_AHEAD_MM && heel.endMm >= -CAPTURE_HEEL_SEARCH_MM;
    // This far past the card even a short piece of the curve rules out a wall,
    // and it is the heel: an outline cut at the ankle ends in front of it.
    if (heel !== null && heel.endMm <= -CAPTURE_HEEL_PAST_WALL_MM) {
      result.heelUnsure = true;
      heelSeen = heel.endMm >= -CAPTURE_HEEL_SEARCH_MM;
    }
    result.heelPartly = result.heelUnsure && heel !== null && heel.turnedDeg < CAPTURE_HEEL_GOOD_TURN_DEG;
  }
  result.lengthMm = distanceOnPlaneMm(card.homography, foot.heelPoint, foot.toePoint) ?? 0;
  result.widthMm = distanceOnPlaneMm(card.homography, foot.widestPoints[0], foot.widestPoints[1]) ?? 0;
  if (footOutsideGuide) return { ...result, issue: 'foot-outside-guide' };
  // An unseen heel leaves the length unknown: the outline ends at the ankle,
  // centimetres short. What looks like a wall does not help, because glare on
  // a floor looks like one too (5 of 10 scans of one foot, 10-26 mm short).
  if (heelHidden || !heelSeen) return { ...result, issue: 'heel-hidden' };
  if (!result.line || !plausibleFoot(result.lengthMm, result.widthMm)) return { ...result, issue: 'not-a-foot' };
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

/** Most of these stills show open floor behind the card. */
function mostlyNoWall(results: StillResult[]): boolean {
  return results.filter(({ heelUnsure }) => heelUnsure).length * 2 > results.length;
}

/**
 * Where the stills see the heel end, mm from the card's wall-side edge
 * (negative: past it). Exactly 0, the card's edge, when they do not show it.
 */
export function heelLineMm(results: StillResult[]): number {
  const seen = results.flatMap(({ heelMm }) => (heelMm === null ? [] : [heelMm]));
  if (seen.length === 0 || seen.length * 2 < results.length) return 0;
  const heel = median(seen);
  if (mostlyNoWall(results)) return Math.abs(heel) <= CAPTURE_HEEL_SEARCH_MM ? heel : 0;
  return Math.max(-CAPTURE_HEEL_WALL_MAX_MM, Math.min(CAPTURE_HEEL_WALL_MAX_MM, heel));
}

/**
 * Foot length along the foot's own line. Without a wall the foot starts where
 * the heel is seen; with one, between that and the card's edge, which touches
 * the same wall.
 */
export function footLengthMm(line: FootLine, heelMm: number, noWall: boolean): number {
  return noWall
    ? lengthAlongFoot(line, heelMm)
    : lengthAlongFoot(line, heelMm * CAPTURE_HEEL_WALL_SHARE) - CAPTURE_WALL_EXTRA_MM;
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
  /** Open floor behind the card. */
  noWall: boolean;
  /** Nothing holds the heel: open floor, or a heel well past the card. */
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
  const members = group.map(({ result }) => result);
  const heelMm = heelLineMm(members);
  const noWall = mostlyNoWall(members);
  return {
    members: group.map(({ index }) => index),
    best: best.index,
    lengthMm: median(members.flatMap(({ line }) => (line ? [footLengthMm(line, heelMm, noWall)] : []))),
    widthMm,
    lengthRangeMm: groupRange,
    confidence: median(group.map(({ result }) => result.confidence)),
    heelMm,
    noWall,
    heelUnsure: noWall || heelMm <= -CAPTURE_HEEL_INTO_WALL_MM,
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
  /** How far the foot is turned from square to the card's edge; 0 without an outline. */
  turnRad: number;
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
  /** The stills showed the heel, at marks.heel; otherwise it is at the card's wall-side edge. */
  useHeel: boolean,
  noWall: boolean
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
  const line = foot
    ? footLine(
        foot.contourPoints, homography, wall, camera,
        visibleHeel(foot.contourPoints, homography, wall, camera)?.minorMm ?? null
      )
    : null;
  const byMark = toeMoved || !line;
  const toeEdge = byMark ? marks.toe : line.toeImage;
  const heelMm = useHeel && marks.heel ? heelPositionMm(marks.heel, homography, wall, camera) : 0;
  if (heelMm === null) return null;
  const toe = byMark ? marks.toe && toePositionMm(marks.toe, homography, wall, camera) : line.toe;
  if (!toe) return null;
  // Without an outline nothing tells how the foot is turned: square to the card.
  const turnRad = line?.turnRad ?? 0;
  const lengthMm = footLengthMm(
    { turnRad, heelMinor: line?.heelMinor ?? toe.minor, toe }, heelMm, noWall
  );
  const widthMm = foot?.widestPoints
    ? distanceOnPlaneMm(homography, foot.widestPoints[0], foot.widestPoints[1])
    : marks.sides ? markedWidthMm(marks.sides, homography, wall, camera) : null;
  if (widthMm !== null && !plausibleFoot(lengthMm, widthMm)) return null;
  if (lengthMm < 120 || lengthMm > 400) return null;
  return { homography, foot, toeEdge, turnRad, lengthMm, widthMm };
}

/** A second picture point on the toe line, which runs square to the foot and not to the card. */
export function toeLineMark(
  toe: Point,
  cardCorners: Point[],
  homography: HomographyTransform | null,
  turnRad: number
): Point | null {
  const wall = wallReferenceFromCard(cardCorners, homography);
  return wall && homography ? besideToe(toe, homography, wall, turnRad) : null;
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
