/* eslint-disable @typescript-eslint/no-explicit-any -- OpenCV.js exposes an untyped global runtime. */
import type { MeasurementResult, Point } from '@/types';
import type { ReviewStill } from '@/hooks/usePhotoCapture';
import type { PhotoCaptureInfo, ValidationCapture } from '@/lib/validation/store';
import { captureFromCanvas } from '@/lib/validation/capture';
import { buildMeasurementResultFromMillimeters, combineLengthUncertainty } from '@/lib/calculations/dimensions';
import { CAPTURE_FREE_HEEL_SIGMA_MM, CAPTURE_SETUP_SIGMA_MM } from '@/constants';
import { withCardCorners } from '@/lib/opencv/cardDetector';
import { measureMarks, type Agreement, type MarkedMeasurement, type Marks, type StillResult } from './stills';

declare const cv: any;

export type MovedMark = 'card' | 'toe' | 'sides';

/**
 * 1-sigma length error added by a hand-placed mark, mm. On real frames all
 * four corners placed 0.7 px off read 1.3 mm wrong on average, 1.5 px off 3 mm.
 */
const MOVED_CARD_SIGMA_MM = 3;
const MOVED_TOE_SIGMA_MM = 1.5;
/** 1-sigma tilt error of the automatic outline, as a prior for hand-moved corners. */
const FITTED_TILT_SIGMA_RAD = (1.5 * Math.PI) / 180;

/** Measure the still again with the marks where the user left them. */
export function remeasureStill(
  still: ReviewStill,
  marks: Marks,
  moved: MovedMark[],
  /** The stills showed where the heel ends (marks.heel). */
  heelSeen: boolean,
  noWall: boolean
): MarkedMeasurement | null {
  const { frameWidth, frameHeight } = still;
  const down = still.result.card.down;
  const canvas = document.createElement('canvas');
  canvas.width = frameWidth;
  canvas.height = frameHeight;
  const context = canvas.getContext('2d', { willReadFrequently: true });
  if (!context) return null;
  let src: any = null;
  try {
    context.drawImage(still.canvas, 0, 0, frameWidth, frameHeight);
    src = cv.imread(canvas);
    return measureMarks(
      {
        src, frameWidth, frameHeight, segmentation: still.segmentation,
        // The tilt the automatic fit found, so marks the user left alone
        // measure exactly as before.
        tiltPrior: down ? { down, sigmaRad: FITTED_TILT_SIGMA_RAD } : still.tiltPrior,
      },
      marks,
      moved.includes('toe'),
      still.result.foot !== null && !moved.includes('sides'),
      heelSeen,
      noWall
    );
  } catch (error) {
    console.warn('[Photo] re-measure failed:', error);
    return null;
  } finally {
    src?.delete();
    canvas.width = 0;
    canvas.height = 0;
  }
}

/** The result screen's measurement: the stills' agreement, or the hand-corrected still. */
export function photoResult(
  still: ReviewStill,
  agreement: Agreement | null,
  marked: MarkedMeasurement | null,
  moved: MovedMark[],
  /** Nothing showed that the heel is where the heel line is. */
  heelUnsure: boolean
): MeasurementResult | null {
  const byHand = moved.length > 0;
  const lengthMm = byHand ? marked?.lengthMm : agreement?.lengthMm;
  const widthMm = byHand ? marked?.widthMm : agreement?.widthMm;
  if (!lengthMm || !widthMm) return null;
  const confidence = byHand
    ? Math.min(0.75, still.result.confidence || 0.75)
    : agreement?.confidence ?? 0;
  // Range of n values is about 2.3 sigma for the 4-6 stills that usually agree.
  const spread = agreement
    ? combineLengthUncertainty(agreement.lengthRangeMm / 2.3, agreement.members.length)
    : combineLengthUncertainty(3, 1);
  return buildMeasurementResultFromMillimeters(lengthMm, widthMm, still.result.card.ppm, {
    confidence,
    quality: confidence >= 0.82 ? 'high' : confidence >= 0.62 ? 'medium' : 'low',
    calibrationMode: 'homography',
    homographyValid: true,
    lengthUncertaintyMm: Math.hypot(
      spread,
      CAPTURE_SETUP_SIGMA_MM,
      moved.includes('card') ? MOVED_CARD_SIGMA_MM : 0,
      moved.includes('toe') ? MOVED_TOE_SIGMA_MM : 0,
      heelUnsure ? CAPTURE_FREE_HEEL_SIGMA_MM : 0
    ),
    warnings: [
      ...(byHand ? ['ระบุจุดเอง ผลเป็นค่าประมาณ'] : []),
      ...(heelUnsure ? ['ส้นเท้าไม่ได้ชิดผนัง ผลอาจคลาดได้ราว 1 ซม.'] : []),
    ],
  });
}

/** The measured still itself plus the app's own answer, for the accuracy test record. */
export function photoCaptureRecord(
  still: ReviewStill,
  stills: StillResult[],
  trigger: 'auto' | 'manual',
  marks: Marks,
  marked: MarkedMeasurement | null,
  moved: MovedMark[]
): ValidationCapture | null {
  const scale = still.canvas.width / still.frameWidth;
  const full = (point: Point): Point => ({ x: (point.x + 0.5) * scale - 0.5, y: (point.y + 0.5) * scale - 0.5 });
  const { result } = still;
  const byHand = moved.length > 0 && marked !== null;
  const card = byHand
    ? { ...withCardCorners(result.card, marks.cardCorners), homography: marked.homography }
    : result.card;
  const capture = captureFromCanvas(still.canvas, byHand ? marked.foot : result.foot, card, still.rois);
  if (!capture) return null;
  const toe = byHand ? marked.toeEdge : result.toeEdge;
  const { heel } = marks;
  const down = still.tiltPrior?.down;
  const photo: PhotoCaptureInfo = {
    trigger,
    stills: stills.map((item) => ({
      lengthMm: item.lengthMm || null,
      widthMm: item.widthMm || null,
      issue: item.issue,
      heelMm: item.heelMm,
      heelUnsure: item.heelUnsure,
    })),
    moved,
    autoCardCorners: result.card.corners?.map(full) ?? null,
    autoToe: result.toeEdge ? full(result.toeEdge) : null,
    autoLengthMm: result.lengthMm || null,
    autoWidthMm: result.widthMm || null,
    toe: toe ? full(toe) : null,
    heel: heel ? full(heel) : null,
    heelAtWall: still.heelAtWall ?? null,
    tiltDown: down ? [down[0], down[1], down[2]] : null,
  };
  return { ...capture, photo };
}
