import type { Point } from '@/types';

/** Small numeric helpers shared by the measurement pipeline. */

export function clamp(value: number, minimum: number, maximum: number): number {
  return Math.max(minimum, Math.min(maximum, value));
}

export function clamp01(value: number): number {
  return Math.max(0, Math.min(1, value));
}

export function distance(first: Point, second: Point): number {
  return Math.hypot(second.x - first.x, second.y - first.y);
}

/** Median; the mean of the two middle values for an even count, 0 when empty. */
export function median(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0
    ? (sorted[middle - 1] + sorted[middle]) / 2
    : sorted[middle];
}

/** The upper of the two middle values for an even count, 0 when empty. */
export function upperMedian(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.floor(sorted.length / 2)];
}

/** An axis angle (a line has no direction) brought into [-pi/2, pi/2). */
export function normalizeHalfTurn(angle: number): number {
  let normalized = angle;
  while (normalized >= Math.PI / 2) normalized -= Math.PI;
  while (normalized < -Math.PI / 2) normalized += Math.PI;
  return normalized;
}

/** Smallest angle between two axis directions, 0 to pi/2. */
export function axisAngleDistance(first: number, second: number): number {
  return Math.abs(normalizeHalfTurn(first - second));
}
