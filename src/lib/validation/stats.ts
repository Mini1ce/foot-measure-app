/**
 * Accuracy statistics for real-world validation sessions: the app's measured
 * length/width against a reference measurement taken by hand (ruler or
 * Brannock device, heel against a wall). Pure functions, no browser APIs.
 */
import { findShoeSizeEntry } from '@/lib/calculations/dimensions';

/** A shoe size step is 5 mm; half of it decides whether the size is right. */
export const LENGTH_TOLERANCE_MM = 2.5;
export const ACCURACY_TARGET = 0.95;

export interface ValidationSample {
  measuredLengthMm: number;
  measuredWidthMm: number;
  trueLengthMm: number;
  trueWidthMm: number | null;
}

export interface ValidationStats {
  count: number;
  lengthBiasMm: number;
  lengthMaeMm: number;
  lengthP95AbsMm: number;
  lengthMaxAbsMm: number;
  /** Fraction with |length error| <= LENGTH_TOLERANCE_MM. */
  withinToleranceRate: number;
  /** Fraction whose recommended EU size equals the one from the true length. */
  sizeMatchRate: number;
  widthCount: number;
  widthBiasMm: number;
  widthMaeMm: number;
  /** Lower 95% Wilson bound of withinToleranceRate: what the data can promise. */
  withinToleranceLowerBound: number;
  meetsTarget: boolean;
}

function mean(values: number[]): number {
  return values.length === 0 ? 0 : values.reduce((sum, value) => sum + value, 0) / values.length;
}

function quantile(values: number[], amount: number): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const position = Math.min(sorted.length - 1, Math.max(0, amount * (sorted.length - 1)));
  const lower = Math.floor(position);
  const upper = Math.ceil(position);
  return sorted[lower] + (sorted[upper] - sorted[lower]) * (position - lower);
}

/** Lower bound of the 95% Wilson score interval for a binomial proportion. */
export function wilsonLowerBound(successes: number, total: number, z = 1.96): number {
  if (total <= 0) return 0;
  const rate = successes / total;
  const denominator = 1 + (z * z) / total;
  const center = rate + (z * z) / (2 * total);
  const margin = z * Math.sqrt((rate * (1 - rate)) / total + (z * z) / (4 * total * total));
  return Math.max(0, (center - margin) / denominator);
}

export function isValidSample(sample: ValidationSample): boolean {
  return (
    Number.isFinite(sample.measuredLengthMm) &&
    Number.isFinite(sample.trueLengthMm) &&
    sample.trueLengthMm >= 100 &&
    sample.trueLengthMm <= 400 &&
    sample.measuredLengthMm > 0
  );
}

export function computeValidationStats(samples: ValidationSample[]): ValidationStats {
  const valid = samples.filter(isValidSample);
  const lengthErrors = valid.map((sample) => sample.measuredLengthMm - sample.trueLengthMm);
  const absoluteLength = lengthErrors.map(Math.abs);
  const within = absoluteLength.filter((value) => value <= LENGTH_TOLERANCE_MM).length;
  const sizeMatches = valid.filter((sample) => {
    const measured = findShoeSizeEntry(sample.measuredLengthMm);
    const truth = findShoeSizeEntry(sample.trueLengthMm);
    return !!measured && !!truth && measured.lengthMm === truth.lengthMm;
  }).length;
  const withWidth = valid.filter(
    (sample) => sample.trueWidthMm !== null && Number.isFinite(sample.trueWidthMm) && sample.trueWidthMm > 0
  );
  const widthErrors = withWidth.map((sample) => sample.measuredWidthMm - (sample.trueWidthMm ?? 0));
  const lowerBound = wilsonLowerBound(within, valid.length);
  return {
    count: valid.length,
    lengthBiasMm: mean(lengthErrors),
    lengthMaeMm: mean(absoluteLength),
    lengthP95AbsMm: quantile(absoluteLength, 0.95),
    lengthMaxAbsMm: absoluteLength.length > 0 ? Math.max(...absoluteLength) : 0,
    withinToleranceRate: valid.length > 0 ? within / valid.length : 0,
    sizeMatchRate: valid.length > 0 ? sizeMatches / valid.length : 0,
    widthCount: withWidth.length,
    widthBiasMm: mean(widthErrors),
    widthMaeMm: mean(widthErrors.map(Math.abs)),
    withinToleranceLowerBound: lowerBound,
    meetsTarget: lowerBound >= ACCURACY_TARGET,
  };
}
