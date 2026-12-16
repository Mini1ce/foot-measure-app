/* eslint-disable @typescript-eslint/no-explicit-any -- OpenCV.js exposes an untyped CDN runtime. */
/**
 * Is there a wall behind the card?
 *
 * Length is measured from the card's wall-side edge, on the assumption that
 * the heel touches the same wall. From above, the shin hides the back of the
 * heel, so without a wall the heel's end cannot be seen at all, and the foot
 * outline cut at the card edge reads 4-17 mm short (phone test 2026-12-16,
 * card placed on open floor).
 *
 * A wall changes what lies just past the card's wall-side edge: the dark
 * line where floor meets wall, then the wall itself. On open floor the same
 * floor continues. So the strip just past that edge is compared with the
 * floor strip past the opposite edge, both spanning the card's length.
 */

import type { Point } from '@/types';
import { CARD_HEIGHT_MM } from '@/constants';

declare const cv: any;

export interface WallCue {
  /** Colour distance (RGB medians) between the two strips. */
  colorDiff: number;
  /** Floor brightness (median) minus the darkest tenth past the wall edge. */
  darkBand: number;
}

/**
 * Open floor behind the card. Replays: no-wall frames 34-40 colour / 24-27
 * dark band; every frame with a wall (hard walls and sofas) >= 62 / >= 45.
 * Both must be low, so a pale wall without a shadow line still passes on
 * colour alone or the other way round.
 */
const NO_WALL_MAX_COLOR_DIFF = 50;
const NO_WALL_MAX_DARK_BAND = 35;

function median(values: number[]): number {
  const sorted = [...values].sort((first, second) => first - second);
  return sorted[Math.floor(sorted.length / 2)] ?? 0;
}

function percentile(values: number[], amount: number): number {
  const sorted = [...values].sort((first, second) => first - second);
  return sorted[Math.min(sorted.length - 1, Math.max(0, Math.round((sorted.length - 1) * amount)))] ?? 0;
}

function sampleStrip(
  src: any,
  start: Point,
  end: Point,
  normal: Point,
  pxPerMm: number
): { r: number[]; g: number[]; b: number[]; gray: number[]; total: number } {
  const data: Uint8Array = src.data;
  const channels: number = src.channels();
  const cols: number = src.cols;
  const rows: number = src.rows;
  const r: number[] = [];
  const g: number[] = [];
  const b: number[] = [];
  const gray: number[] = [];
  let total = 0;
  for (let step = 0; step < 48; step++) {
    const along = 0.08 + (0.84 * step) / 47;
    const baseX = start.x + (end.x - start.x) * along;
    const baseY = start.y + (end.y - start.y) * along;
    for (let mm = 3; mm < 15; mm += 0.75) {
      total++;
      const x = Math.round(baseX + normal.x * mm * pxPerMm);
      const y = Math.round(baseY + normal.y * mm * pxPerMm);
      if (x < 0 || y < 0 || x >= cols || y >= rows) continue;
      const index = (y * cols + x) * channels;
      const red = data[index];
      const green = channels >= 3 ? data[index + 1] : red;
      const blue = channels >= 3 ? data[index + 2] : red;
      r.push(red);
      g.push(green);
      b.push(blue);
      gray.push((red + green + blue) / 3);
    }
  }
  return { r, g, b, gray, total };
}

/**
 * Compare the strips; null when the card is too close to the frame edge to
 * tell (then nothing is refused).
 */
export function wallCueBehindCard(src: any, corners: Point[], wallLine: [Point, Point]): WallCue | null {
  if (!src || typeof cv === 'undefined' || corners.length !== 4) return null;
  const [wallA] = wallLine;
  const startIndex = corners.findIndex((point) => Math.hypot(point.x - wallA.x, point.y - wallA.y) < 0.5);
  if (startIndex < 0) return null;
  const a = corners[startIndex];
  const b = corners[(startIndex + 1) % 4];
  const farB = corners[(startIndex + 2) % 4];
  const farA = corners[(startIndex + 3) % 4];
  const edgeLength = Math.hypot(b.x - a.x, b.y - a.y);
  if (!(edgeLength > 4)) return null;
  const along = { x: (b.x - a.x) / edgeLength, y: (b.y - a.y) / edgeLength };
  let normal = { x: -along.y, y: along.x };
  const centre = corners.reduce((sum, point) => ({ x: sum.x + point.x / 4, y: sum.y + point.y / 4 }), { x: 0, y: 0 });
  // Point away from the card, toward the wall.
  if ((centre.x - a.x) * normal.x + (centre.y - a.y) * normal.y > 0) normal = { x: -normal.x, y: -normal.y };
  const shortEdges = (Math.hypot(farB.x - b.x, farB.y - b.y) + Math.hypot(farA.x - a.x, farA.y - a.y)) / 2;
  const pxPerMm = shortEdges / CARD_HEIGHT_MM;
  if (!(pxPerMm > 0.3)) return null;

  const beyond = sampleStrip(src, a, b, normal, pxPerMm);
  const floor = sampleStrip(src, farA, farB, { x: -normal.x, y: -normal.y }, pxPerMm);
  if (beyond.gray.length < beyond.total * 0.6 || floor.gray.length < floor.total * 0.6) return null;
  const colorDiff = Math.hypot(
    median(beyond.r) - median(floor.r),
    median(beyond.g) - median(floor.g),
    median(beyond.b) - median(floor.b)
  );
  const darkBand = percentile(floor.gray, 0.5) - percentile(beyond.gray, 0.1);
  return { colorDiff, darkBand };
}

export function isOpenFloorBehindCard(cue: WallCue | null): boolean {
  return !!cue && cue.colorDiff < NO_WALL_MAX_COLOR_DIFF && cue.darkBand < NO_WALL_MAX_DARK_BAND;
}
