import {
  CalibrationMode,
  MeasurementResult,
  QualityStatus,
  ShoeSizeOption,
  ShoeSizeRecommendation,
} from '@/types';
import {
  CARD_WIDTH_MM,
  LENGTH_SYSTEMATIC_SIGMA_MM,
  SHOE_SIZE_LENGTH_GRACE_MM,
  SHOE_SIZE_TABLE,
  ShoeSizeEntry,
} from '@/constants';

/**
 * Calculate pixels-per-millimeter ratio from detected card width in pixels.
 * PPM = detectedCardWidthPx / CARD_WIDTH_MM
 */
export function calculatePPM(detectedCardWidthPx: number): number {
  if (detectedCardWidthPx <= 0) return 0;
  return detectedCardWidthPx / CARD_WIDTH_MM;
}

/**
 * Convert pixel distance to centimeters using PPM ratio.
 * cm = (px / PPM) / 10
 */
export function pixelsToCm(px: number, ppm: number): number {
  if (ppm <= 0 || px <= 0) return 0;
  return (px / ppm) / 10;
}

/**
 * Euclidean distance between two points.
 */
export function euclideanDistance(
  p1: { x: number; y: number },
  p2: { x: number; y: number }
): number {
  const dx = p2.x - p1.x;
  const dy = p2.y - p1.y;
  return Math.sqrt(dx * dx + dy * dy);
}

/**
 * Shoe size for a foot length in mm: the smallest size whose listed foot
 * length covers the foot (allowing SHOE_SIZE_LENGTH_GRACE_MM). Picking the
 * closest size instead would hand a 254 mm foot a 250 mm shoe, which is the
 * wrong direction to err in.
 */
export function findShoeSizeEntry(footLengthMm: number): ShoeSizeEntry | null {
  if (!Number.isFinite(footLengthMm) || footLengthMm <= 0 || SHOE_SIZE_TABLE.length === 0) return null;
  const first = SHOE_SIZE_TABLE[0];
  const step = SHOE_SIZE_TABLE.length > 1 ? SHOE_SIZE_TABLE[1].lengthMm - first.lengthMm : 5;
  // Below the table by more than one size step: a child's size we do not list.
  if (footLengthMm < first.lengthMm - step) return null;
  for (const entry of SHOE_SIZE_TABLE) {
    if (entry.lengthMm + SHOE_SIZE_LENGTH_GRACE_MM >= footLengthMm) return entry;
  }
  return null;
}

function sizeOption(entry: ShoeSizeEntry): ShoeSizeOption {
  return {
    eu: entry.eu,
    usMen: entry.usMen,
    usWomen: entry.usWomen,
    uk: entry.uk,
    lengthMm: entry.lengthMm,
  };
}

/**
 * Size recommendation that is honest about measurement uncertainty: when
 * footLength +/- uncertainty spans two sizes, report both instead of guessing.
 * The primary size is always the one for the measured length.
 */
export function recommendShoeSize(
  footLengthMm: number,
  lengthUncertaintyMm: number = LENGTH_SYSTEMATIC_SIGMA_MM
): ShoeSizeRecommendation | null {
  const primary = findShoeSizeEntry(footLengthMm);
  if (!primary) return null;
  const margin = Number.isFinite(lengthUncertaintyMm) ? Math.max(0, lengthUncertaintyMm) : 0;
  const larger = findShoeSizeEntry(footLengthMm + margin);
  const smaller = findShoeSizeEntry(footLengthMm - margin);
  const alternative =
    larger && larger.lengthMm !== primary.lengthMm
      ? larger
      : smaller && smaller.lengthMm !== primary.lengthMm
        ? smaller
        : null;
  return {
    ...sizeOption(primary),
    fit: alternative ? 'between-sizes' : 'exact',
    alternative: alternative ? sizeOption(alternative) : null,
  };
}

/**
 * Combined 1-sigma length uncertainty: the systematic budget plus the
 * standard error of the window median from the frame-to-frame spread.
 */
export function combineLengthUncertainty(frameSigmaMm: number, sampleCount: number): number {
  const randomPart =
    Number.isFinite(frameSigmaMm) && sampleCount > 0
      ? (1.2533 * Math.max(0, frameSigmaMm)) / Math.sqrt(sampleCount)
      : 0;
  return Math.hypot(LENGTH_SYSTEMATIC_SIGMA_MM, randomPart);
}

/**
 * Build a full MeasurementResult from pixel dimensions and PPM.
 */
export function buildMeasurementResult(
  lengthPx: number,
  widthPx: number,
  ppm: number
): MeasurementResult | null {
  if (ppm <= 0 || lengthPx <= 0 || widthPx <= 0) return null;

  return buildMeasurementResultFromMillimeters(lengthPx / ppm, widthPx / ppm, ppm, {
    confidence: 0.4,
    quality: 'low',
    calibrationMode: 'ppm-fallback',
    homographyValid: false,
    warnings: ['ใช้สเกล PPM สำรอง จึงยังบันทึกผลหรือแนะนำไซซ์รองเท้าไม่ได้'],
  });
}

export interface MeasurementQualityInput {
  confidence: number;
  quality: QualityStatus;
  calibrationMode: CalibrationMode;
  homographyValid: boolean;
  warnings?: string[];
  /** 1-sigma length uncertainty; defaults to the systematic budget alone. */
  lengthUncertaintyMm?: number;
}

/** Build a result from temporally aggregated, already-calibrated dimensions. */
export function buildMeasurementResultFromMillimeters(
  footLengthMm: number,
  footWidthMm: number,
  ppm: number,
  qualityInput: MeasurementQualityInput = {
    confidence: 0.4,
    quality: 'low',
    calibrationMode: 'ppm-fallback',
    homographyValid: false,
    warnings: ['ยังไม่มี homography ที่ผ่านเกณฑ์'],
  }
): MeasurementResult | null {
  if (ppm <= 0 || footLengthMm <= 0 || footWidthMm <= 0) return null;

  const footLengthCm = footLengthMm / 10;
  const footWidthCm = footWidthMm / 10;

  const lengthUncertaintyMm = qualityInput.lengthUncertaintyMm ?? LENGTH_SYSTEMATIC_SIGMA_MM;
  const recommendation = recommendShoeSize(footLengthMm, lengthUncertaintyMm);
  const shoeSize: ShoeSizeRecommendation | null =
    qualityInput.quality === 'low' || !qualityInput.homographyValid ? null : recommendation;

  return {
    footLengthCm: Math.round(footLengthCm * 10) / 10,
    footWidthCm: Math.round(footWidthCm * 10) / 10,
    footLengthMm,
    footWidthMm,
    lengthUncertaintyMm,
    ppm,
    timestamp: Date.now(),
    confidence: Math.max(0, Math.min(1, qualityInput.confidence)),
    quality: qualityInput.quality,
    calibrationMode: qualityInput.calibrationMode,
    homographyValid: qualityInput.homographyValid,
    warnings: [
      ...(qualityInput.warnings ?? []),
      ...(!recommendation ? ['ความยาวอยู่นอกช่วงตารางไซซ์รองเท้าที่รองรับ'] : []),
    ],
    shoeSize,
  };
}

/**
 * Validate that a PPM value is within a realistic range.
 * At typical phone camera distances (30–60 cm), a credit card width of 85.6 mm
 * should produce between 3 and 50 pixels/mm.
 */
export function isValidPPM(ppm: number): boolean {
  return ppm >= 1.0 && ppm <= 80;
}

/**
 * Round a number to N decimal places.
 */
export function round(value: number, decimals = 1): number {
  const factor = Math.pow(10, decimals);
  return Math.round(value * factor) / factor;
}
