/* eslint-disable @typescript-eslint/no-explicit-any -- OpenCV.js exposes an untyped global runtime. */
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
 *
 * On a tiled floor that comparison fails: a grout line just past the card
 * looks like the floor-wall corner (phone test 2026-12-16, tiles, no wall:
 * +12 mm). There the floor's own straight lines settle it: a grout line (or
 * the card's short edge lying on one) that runs straight on past the wall
 * edge is still floor. At a real wall, floor lines stop at the corner.
 */

import type { Point } from '@/types';
import { CARD_HEIGHT_MM } from '@/constants';
import { upperMedian } from '@/lib/math';

declare const cv: any;

export interface WallCue {
  /** Colour distance (RGB medians) between the two strips. */
  colorDiff: number;
  /** Floor brightness (median) minus the darkest tenth past the wall edge. */
  darkBand: number;
  /**
   * Best share (0-1) of a straight floor line's continuation, 4-30 mm past
   * the wall edge, that still lies on an image edge. 0 when no floor line
   * reaches the wall edge.
   */
  floorLineSupport: number;
}

/**
 * Open floor behind the card. Replays: no-wall frames 34-40 colour / 24-27
 * dark band; every frame with a wall (hard walls and sofas) >= 62 / >= 45.
 * Both must be low, so a pale wall without a shadow line still passes on
 * colour alone or the other way round.
 */
const NO_WALL_MAX_COLOR_DIFF = 50;
const NO_WALL_MAX_DARK_BAND = 35;
/**
 * Photo mode still measures without a wall, so its limits sit midway between
 * the two groups (70 photos, 2026-12-25: open floor up to 54 / 40, a wall
 * from 72 / 53) instead of close to open floor.
 */
const PHOTO_NO_WALL_MAX_COLOR_DIFF = 60;
const PHOTO_NO_WALL_MAX_DARK_BAND = 45;
/**
 * A floor line continuing this straight past the wall edge means open floor.
 * Replays: tiled floor without a wall 1.00; every frame with a wall <= 0.67
 * (most below 0.3, the rest from the shin's edge).
 */
const NO_WALL_MIN_LINE_SUPPORT = 0.85;
const LINE_SAMPLE_FROM_MM = 4;
const LINE_SAMPLE_TO_MM = 30;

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
 * Straight floor lines (grout, the card's short edges) that reach the wall
 * edge: how far does the best one keep going past it? The heel's span is
 * skipped, since the shin also crosses the wall edge when there is a wall.
 */
function floorLineSupport(
  src: any,
  a: Point,
  along: Point,
  normal: Point,
  edgeLengthMm: number,
  pxPerMm: number,
  footPoints: Point[]
): number {
  const toMm = (point: Point) => ({
    t: ((point.x - a.x) * along.x + (point.y - a.y) * along.y) / pxPerMm,
    d: ((point.x - a.x) * normal.x + (point.y - a.y) * normal.y) / pxPerMm,
  });
  const fromMm = (t: number, d: number): Point => ({
    x: a.x + (along.x * t + normal.x * d) * pxPerMm,
    y: a.y + (along.y * t + normal.y * d) * pxPerMm,
  });
  let heelFrom = Infinity;
  let heelTo = -Infinity;
  for (const point of footPoints) {
    const { t, d } = toMm(point);
    if (d < -30 || d > 2) continue;
    heelFrom = Math.min(heelFrom, t - 15);
    heelTo = Math.max(heelTo, t + 15);
  }

  const box = [fromMm(-60, -60), fromMm(edgeLengthMm + 60, -60), fromMm(-60, 35), fromMm(edgeLengthMm + 60, 35)];
  const x0 = Math.max(0, Math.floor(Math.min(...box.map((point) => point.x))));
  const y0 = Math.max(0, Math.floor(Math.min(...box.map((point) => point.y))));
  const x1 = Math.min(src.cols, Math.ceil(Math.max(...box.map((point) => point.x))));
  const y1 = Math.min(src.rows, Math.ceil(Math.max(...box.map((point) => point.y))));
  if (x1 - x0 < 16 || y1 - y0 < 16) return 0;

  const gray = new cv.Mat();
  const edges = new cv.Mat();
  const lines = new cv.Mat();
  let crop: any = null;
  try {
    crop = src.roi(new cv.Rect(x0, y0, x1 - x0, y1 - y0));
    cv.cvtColor(crop, gray, src.channels() === 4 ? cv.COLOR_RGBA2GRAY : cv.COLOR_RGB2GRAY);
    cv.GaussianBlur(gray, gray, new cv.Size(3, 3), 0);
    cv.Canny(gray, edges, 40, 120);
    cv.HoughLinesP(edges, lines, 1, Math.PI / 180, 20, Math.max(10, 15 * pxPerMm), 3);
    const cols: number = edges.cols;
    const rows: number = edges.rows;
    const edgeData: Uint8Array = edges.data;
    const isEdge = (x: number, y: number) => {
      const ix = Math.round(x - x0);
      const iy = Math.round(y - y0);
      return ix >= 0 && iy >= 0 && ix < cols && iy < rows && edgeData[iy * cols + ix] > 0;
    };
    const inCrop = (point: Point) => point.x >= x0 && point.y >= y0 && point.x < x1 && point.y < y1;

    let best = 0;
    const segments: Int32Array = lines.data32S;
    for (let index = 0; index + 3 < segments.length; index += 4) {
      const p1 = { x: segments[index] + x0, y: segments[index + 1] + y0 };
      const p2 = { x: segments[index + 2] + x0, y: segments[index + 3] + y0 };
      const m1 = toMm(p1);
      const m2 = toMm(p2);
      // On the floor side, ending near the wall edge.
      if (Math.max(m1.d, m2.d) > 2 || Math.max(m1.d, m2.d) < -15) continue;
      const near = m1.d > m2.d ? p1 : p2;
      const far = m1.d > m2.d ? p2 : p1;
      const length = Math.hypot(near.x - far.x, near.y - far.y);
      if (!(length > 0)) continue;
      const direction = { x: (near.x - far.x) / length, y: (near.y - far.y) / length };
      const towardWall = direction.x * normal.x + direction.y * normal.y;
      if (towardWall < 0.57) continue; // within 55 degrees of square to the wall
      const nearMm = toMm(near);
      const stepPx = (mm: number) => ((mm - nearMm.d) * pxPerMm) / towardWall;
      const crossing = toMm({ x: near.x + direction.x * stepPx(0), y: near.y + direction.y * stepPx(0) });
      if (crossing.t < -60 || crossing.t > edgeLengthMm + 60) continue;
      if (crossing.t >= heelFrom && crossing.t <= heelTo) continue;

      const side = { x: -direction.y, y: direction.x };
      let inside = 0;
      let hits = 0;
      let total = 0;
      for (let mm = LINE_SAMPLE_FROM_MM; mm <= LINE_SAMPLE_TO_MM; mm++) {
        total++;
        const point = { x: near.x + direction.x * stepPx(mm), y: near.y + direction.y * stepPx(mm) };
        if (!inCrop(point)) continue;
        inside++;
        for (let offset = -2; offset <= 2; offset++) {
          if (isEdge(point.x + side.x * offset, point.y + side.y * offset)) {
            hits++;
            break;
          }
        }
      }
      if (inside < total * 0.8) continue;
      best = Math.max(best, hits / inside);
    }
    return best;
  } finally {
    crop?.delete();
    gray.delete();
    edges.delete();
    lines.delete();
  }
}

/**
 * Compare the strips; null when the card is too close to the frame edge to
 * tell (then nothing is refused).
 */
export function wallCueBehindCard(
  src: any,
  corners: Point[],
  wallLine: [Point, Point],
  footPoints: Point[] = []
): WallCue | null {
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
    upperMedian(beyond.r) - upperMedian(floor.r),
    upperMedian(beyond.g) - upperMedian(floor.g),
    upperMedian(beyond.b) - upperMedian(floor.b)
  );
  const darkBand = percentile(floor.gray, 0.5) - percentile(beyond.gray, 0.1);
  const lineSupport = floorLineSupport(src, a, along, normal, edgeLength / pxPerMm, pxPerMm, footPoints);
  return { colorDiff, darkBand, floorLineSupport: lineSupport };
}

export function isOpenFloorBehindCard(cue: WallCue | null, photo = false): boolean {
  if (!cue) return false;
  if (cue.floorLineSupport >= NO_WALL_MIN_LINE_SUPPORT) return true;
  return (
    cue.colorDiff < (photo ? PHOTO_NO_WALL_MAX_COLOR_DIFF : NO_WALL_MAX_COLOR_DIFF) &&
    cue.darkBand < (photo ? PHOTO_NO_WALL_MAX_DARK_BAND : NO_WALL_MAX_DARK_BAND)
  );
}
