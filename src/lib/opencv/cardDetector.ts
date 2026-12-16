/* eslint-disable @typescript-eslint/no-explicit-any -- OpenCV.js exposes an untyped CDN runtime. */
import { CardDetectionResult, CardIssue, FootROI, Point, QualityStatus } from '@/types';
import {
  CARD_ASPECT_RATIO,
  CARD_CONFIDENCE_THRESHOLD,
  CARD_HEIGHT_MM,
  CARD_MAX_MEASUREMENT_AREA_RATIO,
  CARD_MAX_AREA_RATIO,
  CARD_MIN_EDGE_CONSISTENCY,
  CARD_MIN_AREA_RATIO,
  CARD_MIN_MEASUREMENT_AREA_RATIO,
  CARD_MIN_PERSPECTIVE_SCORE,
  CARD_WIDTH_MM,
} from '@/constants';
import { createCardHomography } from '@/lib/calculations/homography';

declare const cv: any;

interface CardCandidate {
  confidence: number;
  widthPx: number;
  heightPx: number;
  corners: Point[];
  ppm: number;
  homography: CardDetectionResult['homography'];
  measurementReady: boolean;
  quality: QualityStatus;
  issue: CardIssue;
  edgeConsistency: number;
  perspectiveScore: number;
  areaRatio: number;
  /** Corners already sit on the colour boundary; do not re-snap to gradients. */
  colourRefined?: boolean;
}

export interface CardDetectionOptions {
  guideRect?: FootROI | null;
  /**
   * Live video: costly fallbacks skip frames. After the colour search finds
   * nothing it rests for two frames (while it keeps finding the card it runs
   * every frame, so tracking is not interrupted), and the whole-frame
   * "card outside the guide" search runs on every third frame.
   */
  throttleColourSearch?: boolean;
  /**
   * Area of the whole camera frame in this image's pixels, when the image is
   * only a crop of it (a full-resolution crop around the card guide). Card
   * size gates are fractions of the whole frame.
   */
  frameArea?: number;
  /**
   * The card lies with its long edge along the wall, i.e. across the image.
   * An upright card-shaped outline is then part of the card (a two-tone
   * design's colour boundary, a QR block or photo box, which have about ID-1
   * proportions turned upright), never the card, and is not accepted.
   */
  longEdgeAcross?: boolean;
}

const COLOUR_SEARCH_SKIP_AFTER_MISS = 2;
let colourSearchSkips = 0;
const WIDE_SEARCH_SKIP = 2;
let wideSearchSkips = 0;
/** detectCard's longEdgeAcross for the call in progress (detection is synchronous). */
let longEdgeAcross = false;

/** Forget the live search throttling, so a warm-up run leaves no trace. */
export function resetCardSearchThrottle(): void {
  colourSearchSkips = 0;
  wideSearchSkips = 0;
}

/** An outline whose long edges run more down the image than across it. */
function isUpright(corners: Point[]): boolean {
  const { width, height } = edgeLengths(orderCorners(corners));
  return height > width;
}
const EMPTY_RESULT: CardDetectionResult = {
  detected: false,
  confidence: 0,
  widthPx: 0,
  heightPx: 0,
  corners: null,
  ppm: 0,
  homography: null,
  measurementReady: false,
  quality: 'low',
  issue: 'not-found',
  edgeConsistency: 0,
  perspectiveScore: 0,
  areaRatio: 0,
};

function clamp01(value: number): number {
  return Math.max(0, Math.min(1, value));
}

/**
 * Order a convex quad clockwise as [top-left, top-right, bottom-right,
 * bottom-left]. Sorting around the centroid remains stable when the card is
 * rotated; splitting points into "top" and "bottom" does not.
 */
function orderCorners(points: Point[]): Point[] {
  const center = points.reduce(
    (sum, point) => ({ x: sum.x + point.x / points.length, y: sum.y + point.y / points.length }),
    { x: 0, y: 0 }
  );

  const clockwise = [...points].sort(
    (a, b) =>
      Math.atan2(a.y - center.y, a.x - center.x) -
      Math.atan2(b.y - center.y, b.x - center.x)
  );
  const topLeftIndex = clockwise.reduce(
    (best, point, index) =>
      point.x + point.y < clockwise[best].x + clockwise[best].y ? index : best,
    0
  );
  const ordered = [
    ...clockwise.slice(topLeftIndex),
    ...clockwise.slice(0, topLeftIndex),
  ];

  // In image coordinates a TL → TR → BR → BL polygon has positive area.
  if (signedPolygonArea(ordered) < 0) {
    return [ordered[0], ordered[3], ordered[2], ordered[1]];
  }
  return ordered;
}

function signedPolygonArea(points: Point[]): number {
  let twiceArea = 0;
  for (let i = 0; i < points.length; i++) {
    const next = points[(i + 1) % points.length];
    twiceArea += points[i].x * next.y - next.x * points[i].y;
  }
  return twiceArea / 2;
}

function isConvexQuad(points: Point[]): boolean {
  let direction = 0;
  for (let i = 0; i < points.length; i++) {
    const a = points[i];
    const b = points[(i + 1) % points.length];
    const c = points[(i + 2) % points.length];
    const cross = (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x);
    if (Math.abs(cross) < 1e-6) return false;
    const currentDirection = Math.sign(cross);
    if (direction !== 0 && currentDirection !== direction) return false;
    direction = currentDirection;
  }
  return true;
}

function edgeLengths(corners: Point[]): {
  top: number;
  right: number;
  bottom: number;
  left: number;
  width: number;
  height: number;
} {
  const top = Math.hypot(corners[1].x - corners[0].x, corners[1].y - corners[0].y);
  const right = Math.hypot(corners[2].x - corners[1].x, corners[2].y - corners[1].y);
  const bottom = Math.hypot(corners[2].x - corners[3].x, corners[2].y - corners[3].y);
  const left = Math.hypot(corners[3].x - corners[0].x, corners[3].y - corners[0].y);
  return { top, right, bottom, left, width: (top + bottom) / 2, height: (left + right) / 2 };
}

/** Score how close the quad's corners are to right angles. */
function rightAngleScore(corners: Point[]): { score: number; maxCosine: number } {
  let cosineSum = 0;
  let maxCosine = 0;

  for (let i = 0; i < corners.length; i++) {
    const previous = corners[(i + corners.length - 1) % corners.length];
    const current = corners[i];
    const next = corners[(i + 1) % corners.length];
    const ax = previous.x - current.x;
    const ay = previous.y - current.y;
    const bx = next.x - current.x;
    const by = next.y - current.y;
    const denominator = Math.hypot(ax, ay) * Math.hypot(bx, by);
    if (denominator === 0) return { score: 0, maxCosine: 1 };
    const cosine = Math.abs((ax * bx + ay * by) / denominator);
    cosineSum += cosine;
    maxCosine = Math.max(maxCosine, cosine);
  }

  return {
    score: clamp01(1 - cosineSum / corners.length / 0.55),
    maxCosine,
  };
}

/**
 * Use both physical card axes when calculating scale. This works for landscape
 * and portrait cards and is less sensitive to perspective on one edge.
 */
function calculateCardPPM(widthPx: number, heightPx: number): number {
  const longEdgePx = Math.max(widthPx, heightPx);
  const shortEdgePx = Math.min(widthPx, heightPx);
  return (longEdgePx / CARD_WIDTH_MM + shortEdgePx / CARD_HEIGHT_MM) / 2;
}

function diagonalConsistency(corners: Point[]): number {
  const first = Math.hypot(corners[2].x - corners[0].x, corners[2].y - corners[0].y);
  const second = Math.hypot(corners[3].x - corners[1].x, corners[3].y - corners[1].y);
  return Math.min(first, second) / Math.max(first, second);
}

/** Require each physical edge to be continuously supported by Canny evidence. */
function edgeSupportScore(edgeEvidence: any, corners: Point[]): number {
  const perEdge: number[] = [];
  const data = edgeEvidence.data as Uint8Array;
  for (let edge = 0; edge < 4; edge++) {
    const start = corners[edge];
    const end = corners[(edge + 1) % 4];
    const length = Math.hypot(end.x - start.x, end.y - start.y);
    const samples = Math.max(12, Math.ceil(length / 4));
    let supported = 0;
    for (let sample = 0; sample <= samples; sample++) {
      const amount = sample / samples;
      const x = Math.round(start.x + (end.x - start.x) * amount);
      const y = Math.round(start.y + (end.y - start.y) * amount);
      let found = false;
      for (let offsetY = -3; offsetY <= 3 && !found; offsetY++) {
        for (let offsetX = -3; offsetX <= 3; offsetX++) {
          const sampleX = x + offsetX;
          const sampleY = y + offsetY;
          if (
            sampleX >= 0 &&
            sampleX < edgeEvidence.cols &&
            sampleY >= 0 &&
            sampleY < edgeEvidence.rows &&
            data[sampleY * edgeEvidence.cols + sampleX] > 0
          ) {
            found = true;
            break;
          }
        }
      }
      if (found) supported++;
    }
    perEdge.push(supported / (samples + 1));
  }
  return Math.min(...perEdge);
}

interface Line {
  point: Point;
  direction: Point;
}

/** Bilinear sample of a single-channel 8-bit Mat; null outside the image. */
/**
 * A single-channel image's pixels and size, read from OpenCV once. Reading
 * `mat.data`, `cols` or `rows` crosses into WebAssembly every time, which cost
 * more than the sampling itself when done per sample.
 */
interface GrayPixels {
  mat: any;
  data: Uint8Array;
  cols: number;
  rows: number;
}

function grayPixels(mat: any): GrayPixels {
  return { mat, data: mat.data as Uint8Array, cols: mat.cols, rows: mat.rows };
}

function sampleGray(gray: GrayPixels, x: number, y: number): number | null {
  const { cols, rows } = gray;
  if (x < 0 || y < 0 || x > cols - 1 || y > rows - 1) return null;
  // Growing WebAssembly memory detaches old views; read the pixels again then.
  if (gray.data.byteLength === 0) gray.data = gray.mat.data as Uint8Array;
  const data = gray.data;
  const x0 = Math.floor(x);
  const y0 = Math.floor(y);
  const x1 = Math.min(cols - 1, x0 + 1);
  const y1 = Math.min(rows - 1, y0 + 1);
  const fx = x - x0;
  const fy = y - y0;
  const top = data[y0 * cols + x0] * (1 - fx) + data[y0 * cols + x1] * fx;
  const bottom = data[y1 * cols + x0] * (1 - fx) + data[y1 * cols + x1] * fx;
  return top * (1 - fy) + bottom * fy;
}

/** Total-least-squares line through points, with one residual-based rejection pass. */
function fitLine(points: Point[]): Line | null {
  const fit = (subset: Point[]): Line | null => {
    if (subset.length < 6) return null;
    const center = subset.reduce(
      (sum, point) => ({ x: sum.x + point.x / subset.length, y: sum.y + point.y / subset.length }),
      { x: 0, y: 0 }
    );
    let xx = 0;
    let yy = 0;
    let xy = 0;
    for (const point of subset) {
      const dx = point.x - center.x;
      const dy = point.y - center.y;
      xx += dx * dx;
      yy += dy * dy;
      xy += dx * dy;
    }
    const angle = 0.5 * Math.atan2(2 * xy, xx - yy);
    return { point: center, direction: { x: Math.cos(angle), y: Math.sin(angle) } };
  };
  const residual = (line: Line, point: Point) =>
    Math.abs((point.x - line.point.x) * line.direction.y - (point.y - line.point.y) * line.direction.x);

  const first = fit(points);
  if (!first) return null;
  const residuals = points.map((point) => residual(first, point));
  const sorted = [...residuals].sort((a, b) => a - b);
  const mad = sorted[Math.floor(sorted.length / 2)];
  const limit = Math.max(0.75, 3 * mad);
  const inliers = points.filter((_, index) => residuals[index] <= limit);
  if (inliers.length < points.length * 0.6) return null;
  return fit(inliers);
}

function intersectLines(first: Line, second: Line): Point | null {
  const cross = first.direction.x * second.direction.y - first.direction.y * second.direction.x;
  if (Math.abs(cross) < 1e-6) return null;
  const dx = second.point.x - first.point.x;
  const dy = second.point.y - first.point.y;
  const amount = (dx * second.direction.y - dy * second.direction.x) / cross;
  return {
    x: first.point.x + first.direction.x * amount,
    y: first.point.y + first.direction.y * amount,
  };
}

/**
 * Move each card edge onto the physical card boundary with sub-pixel accuracy.
 *
 * Contours from the dilated edge map sit a few pixels outside or inside the
 * real boundary, and which side wins varies between frames. That biases the
 * card scale by 1-3% and therefore every foot measurement. For each edge we
 * sample intensity profiles along the outward normal, take the outermost
 * strong gradient peak (the card outline, not a printed border inside it),
 * refine it with a parabola, fit a straight line while skipping the rounded
 * corners, and intersect adjacent lines. Returns null when the evidence is too
 * weak so callers keep the unrefined corners.
 */
export function refineCardCorners(gray: any, corners: Point[], radiusPx?: number): Point[] | null {
  if (!gray || corners.length !== 4) return null;
  const center = corners.reduce(
    (sum, point) => ({ x: sum.x + point.x / 4, y: sum.y + point.y / 4 }),
    { x: 0, y: 0 }
  );
  const { width, height } = edgeLengths(corners);
  const searchRadius = radiusPx ?? Math.max(6, Math.min(12, Math.min(width, height) * 0.06));
  const step = 0.5;
  const lines: Line[] = [];

  for (let edge = 0; edge < 4; edge++) {
    const start = corners[edge];
    const end = corners[(edge + 1) % 4];
    const length = Math.hypot(end.x - start.x, end.y - start.y);
    if (length < 10) return null;
    const along = { x: (end.x - start.x) / length, y: (end.y - start.y) / length };
    let normal = { x: -along.y, y: along.x };
    const middle = { x: (start.x + end.x) / 2, y: (start.y + end.y) / 2 };
    if ((middle.x - center.x) * normal.x + (middle.y - center.y) * normal.y < 0) {
      normal = { x: -normal.x, y: -normal.y };
    }

    const sampleCount = Math.max(12, Math.round(length / 3));
    const edgePoints: Point[] = [];
    const grayPx = grayPixels(gray);
    for (let sample = 0; sample <= sampleCount; sample++) {
      // Skip the rounded ID-1 corners (radius about 3.2 mm of 85.6 mm).
      const amount = 0.12 + (0.76 * sample) / sampleCount;
      const base = { x: start.x + (end.x - start.x) * amount, y: start.y + (end.y - start.y) * amount };
      const positions: number[] = [];
      const values: number[] = [];
      let complete = true;
      // Outside (+radius) to inside (-radius).
      for (let offset = searchRadius + step; offset >= -searchRadius - step; offset -= step) {
        const value = sampleGray(grayPx, base.x + normal.x * offset, base.y + normal.y * offset);
        if (value === null) {
          complete = false;
          break;
        }
        positions.push(offset);
        values.push(value);
      }
      if (!complete) continue;

      // Central difference over one pixel (two half-pixel steps).
      const gradients: number[] = new Array(values.length).fill(0);
      for (let index = 2; index < values.length - 2; index++) {
        gradients[index] = Math.abs(values[index - 2] - values[index + 2]) / 2;
      }
      const strongest = Math.max(...gradients);
      if (strongest < 6) continue;
      const threshold = strongest * 0.5;
      // The outermost strong peak: the first run of gradients above the
      // threshold. Take that run's true maximum; stopping at the first local
      // maximum would let sensor noise on the peak's outer shoulder pull the
      // edge outward by up to half a pixel, which scales every measurement.
      let runStart = -1;
      for (let index = 3; index < gradients.length - 3; index++) {
        if (gradients[index] >= threshold) {
          runStart = index;
          break;
        }
      }
      if (runStart < 0) continue;
      let peak = runStart;
      for (let index = runStart; index < gradients.length - 3 && gradients[index] >= threshold; index++) {
        if (gradients[index] > gradients[peak]) peak = index;
      }
      // Locate the edge at the half-way intensity between the two sides of
      // this peak. The gradient of bilinear samples is piecewise constant per
      // pixel, so a gradient-peak position is biased by the sub-pixel phase
      // (about +/-0.25 px), and on a slightly tilted edge that bias tilts the
      // fitted line. The half-level crossing has no such phase bias.
      const levelReach = Math.round(2.5 / step);
      const outsideIndex = peak - levelReach;
      const insideIndex = peak + levelReach;
      if (outsideIndex < 0 || insideIndex >= values.length) continue;
      const level = (values[outsideIndex] + values[insideIndex]) / 2;
      let offset: number | null = null;
      let nearest = Number.POSITIVE_INFINITY;
      for (let index = outsideIndex; index < insideIndex; index++) {
        const first = values[index] - level;
        const second = values[index + 1] - level;
        if (first === second || first * second > 0) continue;
        const amount = first / (first - second);
        const crossing = index + amount;
        if (Math.abs(crossing - peak) < nearest) {
          nearest = Math.abs(crossing - peak);
          offset = positions[index] - amount * step;
        }
      }
      if (offset === null) continue;
      edgePoints.push({ x: base.x + normal.x * offset, y: base.y + normal.y * offset });
    }
    if (edgePoints.length < Math.max(6, sampleCount * 0.4)) return null;
    const line = fitLine(edgePoints);
    if (!line) return null;
    lines.push(line);
  }

  const refined: Point[] = [];
  for (let index = 0; index < 4; index++) {
    const corner = intersectLines(lines[(index + 3) % 4], lines[index]);
    if (!corner || !Number.isFinite(corner.x) || !Number.isFinite(corner.y)) return null;
    // Refinement must stay a small correction, never a different quad.
    const moved = Math.hypot(corner.x - corners[index].x, corner.y - corners[index].y);
    if (moved > searchRadius * 1.5 + 2) return null;
    refined.push(corner);
  }
  return isConvexQuad(refined) ? refined : null;
}

/**
 * The card guide is where to look, not a precise target: a phone tilted a few
 * degrees or held a little off-centre shifts the card by 50-100 px. Accept
 * any card within the guided search area (guide +/- 45%); a rectangle
 * elsewhere in the frame is still rejected.
 */
function isInsideGuide(corners: Point[], guideRect?: FootROI | null): boolean {
  if (!guideRect) return true;
  const marginX = guideRect.width * 0.45;
  const marginY = guideRect.height * 0.45;
  return corners.every((point) => (
    point.x >= guideRect.x - marginX &&
    point.x <= guideRect.x + guideRect.width + marginX &&
    point.y >= guideRect.y - marginY &&
    point.y <= guideRect.y + guideRect.height + marginY
  ));
}

function candidateFromQuad(
  rawPoints: Point[],
  contourArea: number,
  frameArea: number,
  edgeEvidence: any,
  gray: any,
  guideRect?: FootROI | null,
  refine = true
): CardCandidate | null {
  const coarseCorners = orderCorners(rawPoints);
  if (!isConvexQuad(coarseCorners)) return null;
  if (longEdgeAcross && isUpright(coarseCorners)) return null;
  const corners = (refine ? refineCardCorners(gray, coarseCorners) : null) ?? coarseCorners;

  const quadArea = Math.abs(signedPolygonArea(corners));
  if (quadArea <= 0) return null;

  const { top, right, bottom, left, width, height } = edgeLengths(corners);
  const shortEdge = Math.min(width, height);
  if (shortEdge <= 0) return null;

  const measuredAspect = Math.max(width, height) / shortEdge;
  const aspectError = Math.abs(measuredAspect - CARD_ASPECT_RATIO) / CARD_ASPECT_RATIO;
  // A top-down capture may have mild perspective, but a square or long strip is
  // not an ID-1 card.
  if (aspectError > 0.32) return null;

  const angles = rightAngleScore(corners);
  if (angles.maxCosine > 0.7) return null;

  const areaAgreement = Math.min(contourArea, quadArea) / Math.max(contourArea, quadArea);
  if (areaAgreement < 0.58) return null;

  const oppositeEdgeConsistency =
    (Math.min(top, bottom) / Math.max(top, bottom) +
      Math.min(left, right) / Math.max(left, right)) /
    2;
  if (oppositeEdgeConsistency < 0.5) return null;

  const edgeConsistency = edgeSupportScore(edgeEvidence, corners);
  const diagonalScore = diagonalConsistency(corners);
  const perspectiveScore = clamp01(
    oppositeEdgeConsistency * 0.5 + angles.score * 0.3 + diagonalScore * 0.2
  );

  const aspectScore = clamp01(1 - aspectError / 0.28);
  // Size gates use the refined outline, not the (possibly inner) contour.
  const areaRatio = quadArea / frameArea;
  const areaScore =
    clamp01(areaRatio / 0.035) * (areaRatio > 0.22 ? clamp01(1 - (areaRatio - 0.22) / 0.3) : 1);
  const guideOk = isInsideGuide(corners, guideRect);
  const confidence = clamp01(
    aspectScore * 0.3 +
      angles.score * 0.14 +
      areaAgreement * 0.12 +
      oppositeEdgeConsistency * 0.12 +
      edgeConsistency * 0.22 +
      areaScore * 0.06 +
      (guideOk ? 1 : 0.25) * 0.04
  );
  const homography = createCardHomography(corners);
  let issue: CardIssue = null;
  if (!guideOk) issue = 'outside-guide';
  else if (areaRatio < CARD_MIN_MEASUREMENT_AREA_RATIO) issue = 'too-small';
  else if (areaRatio > CARD_MAX_MEASUREMENT_AREA_RATIO) issue = 'too-large';
  else if (edgeConsistency < CARD_MIN_EDGE_CONSISTENCY) issue = 'partially-occluded';
  else if (aspectError > 0.1) issue = 'wrong-shape';
  else if (
    angles.maxCosine > 0.45 ||
    oppositeEdgeConsistency < 0.67 ||
    perspectiveScore < CARD_MIN_PERSPECTIVE_SCORE
  ) issue = 'too-tilted';
  else if (!homography) issue = 'homography-failed';
  else if (confidence < CARD_CONFIDENCE_THRESHOLD) issue = 'wrong-shape';
  const measurementReady = issue === null;
  const quality: QualityStatus = measurementReady
    ? confidence >= 0.8 && perspectiveScore >= 0.78 && edgeConsistency >= 0.8
      ? 'high'
      : 'medium'
    : 'low';

  return {
    confidence,
    widthPx: width,
    heightPx: height,
    corners,
    ppm: calculateCardPPM(width, height),
    homography,
    measurementReady,
    quality,
    issue,
    edgeConsistency,
    perspectiveScore,
    areaRatio,
  };
}

/**
 * Prefer a candidate that can calibrate, then one inside the card guide, then
 * the more confident one. Without this a low-confidence, frame-sized
 * rectangle (tile grout, screen edge) can outrank a faint real card.
 */
function candidateRank(candidate: CardCandidate): number {
  return (candidate.measurementReady ? 2 : 0) + (candidate.issue !== 'outside-guide' ? 1 : 0);
}

function isBetterCandidate(candidate: CardCandidate, current: CardCandidate | null): boolean {
  if (!current) return true;
  const rankDifference = candidateRank(candidate) - candidateRank(current);
  if (rankDifference !== 0) return rankDifference > 0;
  return candidate.confidence > current.confidence;
}

/** Search one binary image for the strongest rectangular card candidate. */
function findBestCandidate(
  binary: any,
  edgeEvidence: any,
  frameArea: number,
  retrievalMode: number,
  gray: any,
  guideRect?: FootROI | null
): CardCandidate | null {
  let contours: any = null;
  let hierarchy: any = null;
  let best: CardCandidate | null = null;

  try {
    contours = new cv.MatVector();
    hierarchy = new cv.Mat();
    cv.findContours(binary, contours, hierarchy, retrievalMode, cv.CHAIN_APPROX_SIMPLE);

    for (let i = 0; i < contours.size(); i++) {
      const contour = contours.get(i);
      try {
        const area = Math.abs(cv.contourArea(contour));
        if (
          area < frameArea * CARD_MIN_AREA_RATIO ||
          area > frameArea * CARD_MAX_AREA_RATIO
        ) {
          continue;
        }

        const perimeter = cv.arcLength(contour, true);
        if (perimeter <= 0) continue;

        let quad: any = null;
        for (const epsilon of [0.015, 0.025, 0.04, 0.06]) {
          const approximation = new cv.Mat();
          let selected = false;
          try {
            cv.approxPolyDP(contour, approximation, epsilon * perimeter, true);
            if (approximation.rows === 4) {
              quad = approximation;
              selected = true;
              break;
            }
          } finally {
            if (!selected) approximation.delete();
          }
        }

        if (!quad) continue;
        try {
          const points: Point[] = [];
          for (let pointIndex = 0; pointIndex < 4; pointIndex++) {
            points.push({
              x: quad.data32S[pointIndex * 2],
              y: quad.data32S[pointIndex * 2 + 1],
            });
          }

          const candidate = candidateFromQuad(points, area, frameArea, edgeEvidence, gray, guideRect);
          if (candidate && isBetterCandidate(candidate, best)) {
            best = candidate;
          }
        } finally {
          quad.delete();
        }
      } finally {
        contour.delete();
      }
    }
  } finally {
    contours?.delete();
    hierarchy?.delete();
  }

  return best;
}

/**
 * Run the Canny and adaptive-threshold searches on one blurred grey image.
 * Coordinates, areas, and the guide are all in that image's pixel space.
 */
function searchGrayImage(
  blurred: any,
  frameArea: number,
  guideRect: FootROI | null | undefined,
  cannyThresholds: Array<[number, number]>
): CardCandidate | null {
  let best: CardCandidate | null = null;
  let edgeKernel: any = null;
  let firstClosedEdges: any = null;
  try {
    edgeKernel = cv.Mat.ones(5, 5, cv.CV_8U);
    for (const [low, high] of cannyThresholds) {
      let edges: any = null;
      let closedEdges: any = null;
      try {
        edges = new cv.Mat();
        closedEdges = new cv.Mat();
        cv.Canny(blurred, edges, low, high);
        cv.morphologyEx(edges, closedEdges, cv.MORPH_CLOSE, edgeKernel);
        cv.dilate(closedEdges, closedEdges, edgeKernel, new cv.Point(-1, -1), 1);
        const candidate = findBestCandidate(
          closedEdges,
          closedEdges,
          frameArea,
          cv.RETR_LIST,
          blurred,
          guideRect
        );
        if (candidate && isBetterCandidate(candidate, best)) best = candidate;
        if (!firstClosedEdges) {
          firstClosedEdges = closedEdges;
          closedEdges = null;
        }
      } finally {
        edges?.delete();
        closedEdges?.delete();
      }
    }

    let adaptive: any = null;
    let adaptiveClosed: any = null;
    try {
      adaptive = new cv.Mat();
      adaptiveClosed = new cv.Mat();
      cv.adaptiveThreshold(
        blurred,
        adaptive,
        255,
        cv.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv.THRESH_BINARY_INV,
        31,
        7
      );
      cv.morphologyEx(adaptive, adaptiveClosed, cv.MORPH_CLOSE, edgeKernel);
      const adaptiveBest = findBestCandidate(
        adaptiveClosed,
        firstClosedEdges,
        frameArea,
        cv.RETR_LIST,
        blurred,
        guideRect
      );
      if (adaptiveBest && isBetterCandidate(adaptiveBest, best)) best = adaptiveBest;
    } finally {
      adaptive?.delete();
      adaptiveClosed?.delete();
    }
    return best;
  } finally {
    edgeKernel?.delete();
    firstClosedEdges?.delete();
  }
}

interface LineGroup {
  angle: number; // normal direction in [0, PI)
  offset: number; // x cos(angle) + y sin(angle)
  length: number;
}

function normalizeLine(x1: number, y1: number, x2: number, y2: number): LineGroup | null {
  const length = Math.hypot(x2 - x1, y2 - y1);
  if (length <= 0) return null;
  let angle = Math.atan2(x2 - x1, -(y2 - y1)); // normal of the segment
  let offset = x1 * Math.cos(angle) + y1 * Math.sin(angle);
  if (angle < 0) {
    angle += Math.PI;
    offset = -offset;
  }
  if (angle >= Math.PI) {
    angle -= Math.PI;
    offset = -offset;
  }
  return { angle, offset, length };
}

function angleGap(first: number, second: number): number {
  const difference = Math.abs(first - second) % Math.PI;
  return Math.min(difference, Math.PI - difference);
}

function intersectNormalLines(first: LineGroup, second: LineGroup): Point | null {
  const a1 = Math.cos(first.angle);
  const b1 = Math.sin(first.angle);
  const a2 = Math.cos(second.angle);
  const b2 = Math.sin(second.angle);
  const determinant = a1 * b2 - a2 * b1;
  if (Math.abs(determinant) < 1e-6) return null;
  return {
    x: (first.offset * b2 - second.offset * b1) / determinant,
    y: (a1 * second.offset - a2 * first.offset) / determinant,
  };
}

/**
 * Find the card as four straight edges instead of one closed contour. Tile
 * grout touching the card merges its outline with the floor pattern, and the
 * magnetic stripe on a card back splits its interior, so a closed card-shaped
 * contour may never exist even though all four edges are clearly visible.
 */
function searchCardLines(
  blurred: any,
  frameArea: number,
  guideRect: FootROI,
  fixedHighThreshold?: number
): CardCandidate | null {
  let gradientX: any = null;
  let gradientY: any = null;
  let edges: any = null;
  let closedEdges: any = null;
  let edgeKernel: any = null;
  let lines: any = null;
  try {
    // Edge thresholds from this crop's own gradient distribution, so a faint
    // white-on-white card is found without hand-tuned constants.
    gradientX = new cv.Mat();
    gradientY = new cv.Mat();
    cv.Sobel(blurred, gradientX, cv.CV_32F, 1, 0);
    cv.Sobel(blurred, gradientY, cv.CV_32F, 0, 1);
    const magnitudes: number[] = [];
    const xs = gradientX.data32F as Float32Array;
    const ys = gradientY.data32F as Float32Array;
    const stride = Math.max(1, Math.floor(xs.length / 20000));
    for (let index = 0; index < xs.length; index += stride) {
      magnitudes.push(Math.abs(xs[index]) + Math.abs(ys[index]));
    }
    magnitudes.sort((a, b) => a - b);
    const high = fixedHighThreshold ??
      Math.max(18, Math.min(125, magnitudes[Math.floor(magnitudes.length * 0.92)] ?? 0));

    edges = new cv.Mat();
    cv.Canny(blurred, edges, high / 2.5, high);
    closedEdges = new cv.Mat();
    edgeKernel = cv.Mat.ones(5, 5, cv.CV_8U);
    cv.dilate(edges, closedEdges, edgeKernel, new cv.Point(-1, -1), 1);

    const guideSize = Math.max(guideRect.width, guideRect.height);
    lines = new cv.Mat();
    cv.HoughLinesP(edges, lines, 1, Math.PI / 180, 24, guideSize * 0.18, 6);
    const groups: LineGroup[] = [];
    const lineData = lines.data32S as Int32Array;
    const lineCount = lines.rows as number;
    for (let index = 0; index < lineCount; index++) {
      const values = lineData.slice(index * 4, index * 4 + 4);
      const line = normalizeLine(values[0], values[1], values[2], values[3]);
      if (!line) continue;
      const existing = groups.find(
        (group) => angleGap(group.angle, line.angle) < (3 * Math.PI) / 180 &&
          Math.abs(group.offset - line.offset) < 4
      );
      if (existing) existing.length += line.length;
      else groups.push(line);
    }
    groups.sort((a, b) => b.length - a.length);
    const strongest = groups.slice(0, 24);

    const pairs: Array<[LineGroup, LineGroup, number]> = [];
    for (let first = 0; first < strongest.length; first++) {
      for (let second = first + 1; second < strongest.length; second++) {
        const a = strongest[first];
        const b = strongest[second];
        if (angleGap(a.angle, b.angle) > (8 * Math.PI) / 180) continue;
        const separation = Math.abs(
          a.offset - b.offset * Math.cos(a.angle - b.angle)
        );
        if (separation < guideSize * 0.2 || separation > guideSize * 1.4) continue;
        pairs.push([a, b, separation]);
      }
    }

    const shortlist: Array<{ points: Point[]; quadArea: number; score: number }> = [];
    for (let first = 0; first < pairs.length; first++) {
      for (let second = first + 1; second < pairs.length; second++) {
        const [a, b, firstSeparation] = pairs[first];
        const [c, d, secondSeparation] = pairs[second];
        if (Math.abs(angleGap(a.angle, c.angle) - Math.PI / 2) > (14 * Math.PI) / 180) continue;
        const aspect = Math.max(firstSeparation, secondSeparation) /
          Math.min(firstSeparation, secondSeparation);
        if (Math.abs(aspect - CARD_ASPECT_RATIO) / CARD_ASPECT_RATIO > 0.3) continue;
        const corners = [
          intersectNormalLines(a, c),
          intersectNormalLines(c, b),
          intersectNormalLines(b, d),
          intersectNormalLines(d, a),
        ];
        if (corners.some((corner) => !corner)) continue;
        const points = corners as Point[];
        const quadArea = Math.abs(signedPolygonArea(orderCorners(points)));
        if (quadArea < frameArea * CARD_MIN_AREA_RATIO || quadArea > frameArea * CARD_MAX_AREA_RATIO) {
          continue;
        }
        // Cheap pre-score: card aspect, and how much of the rectangle the
        // detected line segments already cover. Only the best few go through
        // the full (refinement + edge support) evaluation below.
        // Lines a/b run along the second separation and c/d along the first.
        const coverage = (
          Math.min(1, a.length / secondSeparation) +
          Math.min(1, b.length / secondSeparation) +
          Math.min(1, c.length / firstSeparation) +
          Math.min(1, d.length / firstSeparation)
        ) / 4;
        const aspectFit = 1 - Math.abs(aspect - CARD_ASPECT_RATIO) / CARD_ASPECT_RATIO;
        if (longEdgeAcross && isUpright(points)) continue;
        const insideGuide = isInsideGuide(points, guideRect) ? 1 : 0;
        shortlist.push({ points, quadArea, score: insideGuide * 2 + coverage + aspectFit });
      }
    }
    shortlist.sort((first, second) => second.score - first.score);

    let best: CardCandidate | null = null;
    for (const { points, quadArea } of shortlist.slice(0, 8)) {
      const candidate = candidateFromQuad(points, quadArea, frameArea, closedEdges, blurred, guideRect);
      if (candidate && isBetterCandidate(candidate, best)) best = candidate;
    }
    return best;
  } finally {
    gradientX?.delete();
    gradientY?.delete();
    edges?.delete();
    closedEdges?.delete();
    edgeKernel?.delete();
    lines?.delete();
  }
}

/**
 * A colour outline can swallow a lit patch or a shadow next to the card and
 * still look like a plausible quad, so the colour path only calibrates a
 * near-ideal ID-1 rectangle: the app asks for a straight-down shot, where
 * the card's aspect and opposite edges barely change.
 */
function tightenColourCandidate(candidate: CardCandidate): CardCandidate {
  if (!candidate.measurementReady) return candidate;
  const { top, right, bottom, left, width, height } = edgeLengths(candidate.corners);
  const aspect = Math.max(width, height) / Math.min(width, height);
  const aspectError = Math.abs(aspect - CARD_ASPECT_RATIO) / CARD_ASPECT_RATIO;
  const opposite = Math.min(
    Math.min(top, bottom) / Math.max(top, bottom),
    Math.min(left, right) / Math.max(left, right)
  );
  if (aspectError <= 0.07 && opposite >= 0.9) return candidate;
  return {
    ...candidate,
    measurementReady: false,
    quality: 'low',
    issue: aspectError > 0.07 ? 'wrong-shape' : 'too-tilted',
  };
}

/** Median floor-difference inside a contour: the card body's level. */
function cardLevel(difference: any, contour: any): number {
  const rect = cv.boundingRect(contour);
  const data = difference.data as Uint8Array;
  const values: number[] = [];
  const stepX = Math.max(1, Math.floor(rect.width / 40));
  const stepY = Math.max(1, Math.floor(rect.height / 40));
  for (let y = rect.y; y < rect.y + rect.height; y += stepY) {
    for (let x = rect.x; x < rect.x + rect.width; x += stepX) {
      if (cv.pointPolygonTest(contour, new cv.Point(x, y), false) > 0) {
        values.push(data[y * difference.cols + x]);
      }
    }
  }
  if (values.length === 0) return 0;
  values.sort((a, b) => a - b);
  return values[Math.floor(values.length / 2)];
}

/**
 * Place each card edge where the colour difference from the floor first
 * reaches half the card body's level, coming from outside. Unlike the
 * gradient refinement this cannot jump to a printed border inside the card,
 * which on a card back is often far stronger than the faint outline. Grout or
 * a lit patch touching an edge only moves a few samples, which the line fit's
 * residual rejection drops.
 */
function refineCornersOnColour(difference: any, corners: Point[], bodyLevel: number): Point[] | null {
  const center = corners.reduce(
    (sum, point) => ({ x: sum.x + point.x / 4, y: sum.y + point.y / 4 }),
    { x: 0, y: 0 }
  );
  const { width, height } = edgeLengths(corners);
  const reach = Math.max(8, Math.min(width, height) * 0.14);
  const step = 0.5;
  const lines: Line[] = [];
  for (let edge = 0; edge < 4; edge++) {
    const start = corners[edge];
    const end = corners[(edge + 1) % 4];
    const length = Math.hypot(end.x - start.x, end.y - start.y);
    if (length < 10) return null;
    const along = { x: (end.x - start.x) / length, y: (end.y - start.y) / length };
    let normal = { x: -along.y, y: along.x };
    const middle = { x: (start.x + end.x) / 2, y: (start.y + end.y) / 2 };
    if ((middle.x - center.x) * normal.x + (middle.y - center.y) * normal.y < 0) {
      normal = { x: -normal.x, y: -normal.y };
    }
    const sampleCount = Math.max(12, Math.round(length / 3));
    const edgePoints: Point[] = [];
    const differencePx = grayPixels(difference);
    for (let sample = 0; sample <= sampleCount; sample++) {
      const amount = 0.12 + (0.76 * sample) / sampleCount;
      const base = { x: start.x + (end.x - start.x) * amount, y: start.y + (end.y - start.y) * amount };
      const values: number[] = [];
      const offsets: number[] = [];
      for (let offset = reach; offset >= -reach; offset -= step) {
        const value = sampleGray(differencePx, base.x + normal.x * offset, base.y + normal.y * offset);
        if (value === null) break;
        values.push(value);
        offsets.push(offset);
      }
      if (values.length < 8) continue;
      const outsideCount = Math.max(3, Math.floor(values.length * 0.15));
      const outside = [...values.slice(0, outsideCount)].sort((a, b) => a - b)[Math.floor(outsideCount / 2)];
      if (bodyLevel - outside < 8) continue;
      const level = (outside + bodyLevel) / 2;
      for (let index = 0; index < values.length - 1; index++) {
        const first = values[index] - level;
        const second = values[index + 1] - level;
        if (first < 0 && second >= 0) {
          const fraction = first / (first - second);
          const offset = offsets[index] - fraction * step;
          edgePoints.push({ x: base.x + normal.x * offset, y: base.y + normal.y * offset });
          break;
        }
      }
    }
    if (edgePoints.length < Math.max(6, sampleCount * 0.5)) return null;
    const line = fitLine(edgePoints);
    if (!line) return null;
    lines.push(line);
  }
  const refined: Point[] = [];
  for (let index = 0; index < 4; index++) {
    const corner = intersectLines(lines[(index + 3) % 4], lines[index]);
    if (!corner || !Number.isFinite(corner.x) || !Number.isFinite(corner.y)) return null;
    if (Math.hypot(corner.x - corners[index].x, corner.y - corners[index].y) > reach * 1.5 + 2) return null;
    refined.push(corner);
  }
  return isConvexQuad(refined) ? refined : null;
}

/**
 * Two views of "differs from the floor" (median colour of the image): Lab
 * colour with lightness half weighted, and colour alone (lightness only for
 * near-black print such as the stripe). The second ignores a lamp's glare on
 * glossy tile, which is brighter than the card but still the tile's colour.
 * The caller deletes both.
 */
function floorDifferenceViews(rgba: any): [any, any] {
  let rgb: any = null;
  let lab: any = null;
  try {
    rgb = new cv.Mat();
    cv.cvtColor(rgba, rgb, cv.COLOR_RGBA2RGB);
    lab = new cv.Mat();
    cv.cvtColor(rgb, lab, cv.COLOR_RGB2Lab);
    const data = lab.data as Uint8Array;
    const pixelCount = lab.rows * lab.cols;
    const floor = [0, 1, 2].map((channel) => {
      const histogram = new Array<number>(256).fill(0);
      for (let index = channel; index < data.length; index += 3) histogram[data[index]]++;
      let seen = 0;
      for (let level = 0; level < 256; level++) {
        seen += histogram[level];
        if (seen >= pixelCount / 2) return level;
      }
      return 128;
    });
    const differences = [0.5, 0].map((lightnessWeight) => {
      const view = new cv.Mat(lab.rows, lab.cols, cv.CV_8UC1);
      const out = view.data as Uint8Array;
      for (let pixel = 0, index = 0; pixel < pixelCount; pixel++, index += 3) {
        const lightness = data[index] - floor[0];
        const dL = lightness * lightnessWeight;
        const da = data[index + 1] - floor[1];
        const db = data[index + 2] - floor[2];
        const value = lightnessWeight === 0 && lightness < -90
          ? 255
          : Math.sqrt(dL * dL + da * da + db * db);
        out[pixel] = Math.min(255, Math.round(value));
      }
      cv.GaussianBlur(view, view, new cv.Size(5, 5), 0);
      return view;
    });
    return [differences[0], differences[1]];
  } finally {
    rgb?.delete();
    lab?.delete();
  }
}

/** Median of a view sampled on a grid inside a convex quad. */
function quadLevel(view: any, corners: Point[]): number {
  const data = view.data as Uint8Array;
  const values: number[] = [];
  for (let i = 1; i < 20; i++) {
    for (let j = 1; j < 12; j++) {
      const u = i / 20;
      const v = j / 12;
      const x = (1 - v) * ((1 - u) * corners[0].x + u * corners[1].x) + v * ((1 - u) * corners[3].x + u * corners[2].x);
      const y = (1 - v) * ((1 - u) * corners[0].y + u * corners[1].y) + v * ((1 - u) * corners[3].y + u * corners[2].y);
      const px = Math.round(x);
      const py = Math.round(y);
      if (px >= 0 && py >= 0 && px < view.cols && py < view.rows) values.push(data[py * view.cols + px]);
    }
  }
  if (values.length === 0) return 0;
  values.sort((a, b) => a - b);
  return values[Math.floor(values.length / 2)];
}

/**
 * Alternative outlines for an edge-found card, placed on its colour boundary
 * against the floor. Edge searches can take a grout line or the magnetic
 * stripe for a card edge when the real outline is faint (white card on cream
 * tile); the colour boundary is the outline itself. The caller decides which
 * outline a real camera explains better.
 */
export function colourOutlineAlternatives(src: any, corners: Point[]): Point[][] {
  if (corners.length !== 4) return [];
  const xs = corners.map((point) => point.x);
  const ys = corners.map((point) => point.y);
  const { width, height } = edgeLengths(corners);
  // Wide margin so the floor, not the card, dominates the median colour.
  const margin = Math.max(40, Math.max(width, height) * 0.8);
  const x0 = Math.max(0, Math.floor(Math.min(...xs) - margin));
  const y0 = Math.max(0, Math.floor(Math.min(...ys) - margin));
  const x1 = Math.min(src.cols, Math.ceil(Math.max(...xs) + margin));
  const y1 = Math.min(src.rows, Math.ceil(Math.max(...ys) + margin));
  if (x1 - x0 < 16 || y1 - y0 < 16) return [];
  const local = corners.map((point) => ({ x: point.x - x0, y: point.y - y0 }));
  let crop: any = null;
  let gray: any = null;
  let views: any[] = [];
  try {
    crop = src.roi(new cv.Rect(x0, y0, x1 - x0, y1 - y0));
    gray = new cv.Mat();
    cv.cvtColor(crop, gray, cv.COLOR_RGBA2GRAY);
    cv.GaussianBlur(gray, gray, new cv.Size(5, 5), 0);
    views = floorDifferenceViews(crop);
    const alternatives: Point[][] = [];
    for (const view of views) {
      const onColour = refineCornersOnColour(view, local, quadLevel(view, local));
      if (!onColour) continue;
      const snapped = refineCardCorners(gray, onColour, 3);
      const refined = snapped && snapped.every(
        (point, corner) => Math.hypot(point.x - onColour[corner].x, point.y - onColour[corner].y) < 2.5
      ) ? snapped : onColour;
      alternatives.push(refined.map((point) => ({ x: point.x + x0, y: point.y + y0 })));
    }
    return alternatives;
  } finally {
    crop?.delete();
    gray?.delete();
    for (const view of views) view?.delete();
  }
}

/**
 * Parallel edges outward of the edge start→end (normal points outward), as
 * {offset, value} nearest first: local maxima of the mean absolute gradient
 * across the edge line as it is shifted outward, at least a fifth of the
 * edge's own strength.
 */
function outwardEdgePeaks(
  gray: any,
  start: Point,
  end: Point,
  normal: Point,
  reach: number
): Array<{ offset: number; value: number }> {
  const step = 0.5;
  const offsets: number[] = [];
  const strength: number[] = [];
  const grayPx = grayPixels(gray);
  for (let offset = -1; offset <= reach; offset += step) {
    let sum = 0;
    let count = 0;
    for (let sample = 0; sample <= 24; sample++) {
      const amount = 0.15 + (0.7 * sample) / 24;
      const bx = start.x + (end.x - start.x) * amount + normal.x * offset;
      const by = start.y + (end.y - start.y) * amount + normal.y * offset;
      const outer = sampleGray(grayPx, bx + normal.x * 0.75, by + normal.y * 0.75);
      const inner = sampleGray(grayPx, bx - normal.x * 0.75, by - normal.y * 0.75);
      if (outer === null || inner === null) continue;
      sum += Math.abs(inner - outer);
      count++;
    }
    offsets.push(offset);
    strength.push(count >= 12 ? sum / count : 0);
  }
  const atEdge = Math.max(...strength.slice(0, Math.round(2 / step) + 1));
  const peaks: Array<{ offset: number; value: number }> = [];
  for (let index = 1; index < strength.length - 1; index++) {
    if (offsets[index] < 2) continue;
    const value = strength[index];
    if (value < strength[index - 1] || value < strength[index + 1]) continue;
    if (value < Math.max(3, atEdge * 0.2)) continue;
    // Parabolic sub-sample peak.
    const denominator = strength[index - 1] - 2 * value + strength[index + 1];
    const shift = denominator < 0 ? (0.5 * (strength[index - 1] - strength[index + 1])) / denominator : 0;
    peaks.push({ offset: offsets[index] + shift * step, value });
  }
  return peaks;
}

/**
 * Alternative outlines with one edge replaced by a straight line parallel to
 * the opposite edge that is supported along most of its length. Where the
 * card's own edge is faint along part of its length (the white end of a
 * two-tone card on a light floor), each sample's edge search can jump to a
 * stronger line nearby (the shadow where floor meets wall), and the fitted
 * edge tilts between the two. A card held about level has nearly parallel
 * opposite edges, so the real edge is a parallel line with support at both
 * ends. The caller keeps an alternative only if a real camera explains it
 * better.
 */
/** Edges closer to parallel with the opposite edge than this are left alone (degrees). */
const PARALLEL_EDGE_MIN_DEG = 1.5;
/**
 * An edge with a gradient peak under it at this share of samples or more is
 * a real line and is kept. Replays: 0.00-0.13 where the edge was fitted
 * between two lines (wrong), 0.29-0.55 on edges that were right.
 */
const PARALLEL_EDGE_MAX_ORIGINAL_SUPPORT = 0.25;

export function parallelEdgeAlternatives(src: any, corners: Point[]): Point[][] {
  if (corners.length !== 4 || !isConvexQuad(corners)) return [];
  const ordered = orderCorners(corners);
  const { width, height } = edgeLengths(ordered);
  const reach = Math.max(6, Math.min(width, height) * 0.15);
  const xs = ordered.map((point) => point.x);
  const ys = ordered.map((point) => point.y);
  const margin = reach + 8;
  const x0 = Math.max(0, Math.floor(Math.min(...xs) - margin));
  const y0 = Math.max(0, Math.floor(Math.min(...ys) - margin));
  const x1 = Math.min(src.cols, Math.ceil(Math.max(...xs) + margin));
  const y1 = Math.min(src.rows, Math.ceil(Math.max(...ys) + margin));
  if (x1 - x0 < 16 || y1 - y0 < 16) return [];
  const local = ordered.map((point) => ({ x: point.x - x0, y: point.y - y0 }));
  let crop: any = null;
  let gray: any = null;
  try {
    crop = src.roi(new cv.Rect(x0, y0, x1 - x0, y1 - y0));
    gray = new cv.Mat();
    cv.cvtColor(crop, gray, cv.COLOR_RGBA2GRAY);
    cv.GaussianBlur(gray, gray, new cv.Size(3, 3), 0);
    const lines: Line[] = [];
    for (let edge = 0; edge < 4; edge++) {
      const start = local[edge];
      const end = local[(edge + 1) % 4];
      const length = Math.hypot(end.x - start.x, end.y - start.y);
      if (length < 10) return [];
      lines.push({ point: start, direction: { x: (end.x - start.x) / length, y: (end.y - start.y) / length } });
    }
    const alternatives: Point[][] = [];
    const step = 0.5;
    for (let edge = 0; edge < 4; edge++) {
      const start = local[edge];
      const end = local[(edge + 1) % 4];
      const length = Math.hypot(end.x - start.x, end.y - start.y);
      const opposite = lines[(edge + 2) % 4].direction;
      // Same orientation as this edge.
      const dot = opposite.x * lines[edge].direction.x + opposite.y * lines[edge].direction.y;
      const along = dot < 0 ? { x: -opposite.x, y: -opposite.y } : opposite;
      // Already about parallel: nothing to correct.
      if (Math.abs(dot) > Math.cos((PARALLEL_EDGE_MIN_DEG * Math.PI) / 180)) continue;
      const normal = { x: -along.y, y: along.x };
      const middle = { x: (start.x + end.x) / 2, y: (start.y + end.y) / 2 };
      // Gradient peaks across the edge at samples along its length.
      const samples = 31;
      const peaksPerSample: number[][] = [];
      const grayPx = grayPixels(gray);
      for (let sample = 0; sample < samples; sample++) {
        const amount = -0.38 + (0.76 * sample) / (samples - 1);
        const base = { x: middle.x + along.x * length * amount, y: middle.y + along.y * length * amount };
        const values: number[] = [];
        for (let offset = -reach - 1.5; offset <= reach + 1.5; offset += step) {
          values.push(sampleGray(grayPx, base.x + normal.x * offset, base.y + normal.y * offset) ?? NaN);
        }
        const gradient = values.map((_, index) => (index < 2 || index >= values.length - 2
          ? 0
          : Math.abs(values[index + 2] - values[index - 2]) / 2));
        const peaks: number[] = [];
        for (let index = 3; index < gradient.length - 3; index++) {
          const value = gradient[index];
          if (!(value >= 4) || value < gradient[index - 1] || value < gradient[index + 1]) continue;
          peaks.push(-reach - 1.5 + index * step);
        }
        peaksPerSample.push(peaks);
      }
      // Support of each parallel line: share of samples with a peak within
      // 1 px of it, and at least a quarter of the support in each half.
      const supportAt = (offset: number): { all: number; first: number; second: number; mean: number } => {
        let all = 0;
        let first = 0;
        let second = 0;
        let sum = 0;
        peaksPerSample.forEach((peaks, sample) => {
          let nearest: number | null = null;
          for (const peak of peaks) {
            if (Math.abs(peak - offset) <= 1 && (nearest === null || Math.abs(peak - offset) < Math.abs(nearest - offset))) nearest = peak;
          }
          if (nearest === null) return;
          all++;
          sum += nearest;
          if (sample < samples / 2) first++;
          else second++;
        });
        return { all: all / samples, first: first / samples, second: second / samples, mean: all ? sum / all : offset };
      };
      // An original edge that is itself a line with support along its length
      // is a real edge (perspective makes the short edges converge, and the
      // long ones slightly): keep it. Only an edge with almost nothing under
      // it was fitted between two different lines.
      const direction = lines[edge].direction;
      const alongDot = direction.x * along.x + direction.y * along.y;
      const normalDot = direction.x * normal.x + direction.y * normal.y;
      let originalSupport = 0;
      peaksPerSample.forEach((peaks, sample) => {
        const amount = -0.38 + (0.76 * sample) / (samples - 1);
        const offset = ((length * amount) / alongDot) * normalDot;
        if (peaks.some((peak) => Math.abs(peak - offset) <= 1)) originalSupport++;
      });
      if (originalSupport / samples >= PARALLEL_EDGE_MAX_ORIGINAL_SUPPORT) continue;
      const scores: Array<{ offset: number; support: ReturnType<typeof supportAt> }> = [];
      for (let offset = -reach; offset <= reach; offset += step) scores.push({ offset, support: supportAt(offset) });
      for (let index = 1; index < scores.length - 1; index++) {
        const { support } = scores[index];
        if (support.all < 0.7 || support.first < 0.3 || support.second < 0.3) continue;
        if (support.all < scores[index - 1].support.all || support.all < scores[index + 1].support.all) continue;
        const shifted = lines.map((line, lineIndex) => (lineIndex === edge
          ? { point: { x: middle.x + normal.x * support.mean, y: middle.y + normal.y * support.mean }, direction: along }
          : line));
        const quad: Point[] = [];
        for (let corner = 0; corner < 4; corner++) {
          const point = intersectLines(shifted[(corner + 3) % 4], shifted[corner]);
          if (!point) break;
          quad.push({ x: point.x + x0, y: point.y + y0 });
        }
        if (quad.length === 4 && isConvexQuad(quad)) alternatives.push(quad);
      }
    }
    return alternatives;
  } finally {
    crop?.delete();
    gray?.delete();
  }
}

/**
 * Alternative outlines with one edge moved outward onto a fainter parallel
 * edge. On a white card back the magnetic stripe's edge is much stronger
 * than the card's own edge a few pixels beyond it (thin white margin against
 * light tile), and every gradient search prefers the stripe. The caller keeps
 * an alternative only if a real camera explains it better.
 */
export function outwardEdgeAlternatives(src: any, corners: Point[]): Point[][] {
  if (corners.length !== 4 || !isConvexQuad(corners)) return [];
  const { width, height } = edgeLengths(corners);
  const shortSide = Math.min(width, height);
  const reach = Math.max(6, shortSide * 0.14);
  const xs = corners.map((point) => point.x);
  const ys = corners.map((point) => point.y);
  const margin = reach + 6;
  const x0 = Math.max(0, Math.floor(Math.min(...xs) - margin));
  const y0 = Math.max(0, Math.floor(Math.min(...ys) - margin));
  const x1 = Math.min(src.cols, Math.ceil(Math.max(...xs) + margin));
  const y1 = Math.min(src.rows, Math.ceil(Math.max(...ys) + margin));
  if (x1 - x0 < 16 || y1 - y0 < 16) return [];
  const local = corners.map((point) => ({ x: point.x - x0, y: point.y - y0 }));
  const center = local.reduce((sum, point) => ({ x: sum.x + point.x / 4, y: sum.y + point.y / 4 }), { x: 0, y: 0 });
  let crop: any = null;
  let gray: any = null;
  try {
    crop = src.roi(new cv.Rect(x0, y0, x1 - x0, y1 - y0));
    gray = new cv.Mat();
    cv.cvtColor(crop, gray, cv.COLOR_RGBA2GRAY);
    cv.GaussianBlur(gray, gray, new cv.Size(3, 3), 0);
    const lines: Array<{ line: Line; normal: Point }> = [];
    for (let edge = 0; edge < 4; edge++) {
      const start = local[edge];
      const end = local[(edge + 1) % 4];
      const length = Math.hypot(end.x - start.x, end.y - start.y);
      if (length < 10) return [];
      const along = { x: (end.x - start.x) / length, y: (end.y - start.y) / length };
      let normal = { x: -along.y, y: along.x };
      const middle = { x: (start.x + end.x) / 2, y: (start.y + end.y) / 2 };
      if ((middle.x - center.x) * normal.x + (middle.y - center.y) * normal.y < 0) normal = { x: -normal.x, y: -normal.y };
      lines.push({ line: { point: start, direction: along }, normal });
    }
    const alternatives: Point[][] = [];
    for (let edge = 0; edge < 4; edge++) {
      const start = local[edge];
      const end = local[(edge + 1) % 4];
      const { normal } = lines[edge];
      const peaks = outwardEdgePeaks(gray, start, end, normal, reach);
      // The two nearest outward edges: the card's own edge is usually first;
      // a grout line beyond it is the second chance the camera test rejects.
      for (const peak of peaks.slice(0, 2)) {
        const shifted = lines.map((entry, index) => (index === edge
          ? { point: { x: entry.line.point.x + normal.x * peak.offset, y: entry.line.point.y + normal.y * peak.offset }, direction: entry.line.direction }
          : entry.line));
        const quad: Point[] = [];
        for (let index = 0; index < 4; index++) {
          const corner = intersectLines(shifted[(index + 3) % 4], shifted[index]);
          if (!corner) break;
          quad.push({ x: corner.x + x0, y: corner.y + y0 });
        }
        if (quad.length === 4 && isConvexQuad(quad)) alternatives.push(quad);
      }
    }
    return alternatives;
  } finally {
    crop?.delete();
    gray?.delete();
  }
}

/** Mean brightness step across the edge start→end shifted by offset (px). */
function edgeStepStrength(gray: any, start: Point, end: Point, normal: Point, offset: number): number {
  let sum = 0;
  let count = 0;
  const grayPx = grayPixels(gray);
  for (let sample = 0; sample <= 24; sample++) {
    const amount = 0.15 + (0.7 * sample) / 24;
    const bx = start.x + (end.x - start.x) * amount + normal.x * offset;
    const by = start.y + (end.y - start.y) * amount + normal.y * offset;
    const outer = sampleGray(grayPx, bx + normal.x * 0.75, by + normal.y * 0.75);
    const inner = sampleGray(grayPx, bx - normal.x * 0.75, by - normal.y * 0.75);
    if (outer === null || inner === null) continue;
    sum += Math.abs(inner - outer);
    count++;
  }
  return count >= 12 ? sum / count : 0;
}

/**
 * Card outlines that enclose a card-shaped box found inside the card (the
 * printed frame on an ID card's front, a bank card's artwork): every edge is
 * moved outward, parallel to itself, onto one of the stronger brightness
 * steps beyond it (or left in place), and only combinations of card shape
 * are kept. Strongest weakest-edge first; the caller keeps one only if a
 * real camera explains it.
 */
export interface EnclosingCardOutline {
  corners: Point[];
  /** Brightness step of the weakest of the four edges. */
  edgeScore: number;
  /**
   * Share of samples 3-8 px outside the outline that look like the floor,
   * over its three most floor-like edges (the wall-side edge has the wall
   * outside it).
   */
  floorShare: number;
}

export function enclosingCardAlternatives(src: any, corners: Point[]): EnclosingCardOutline[] {
  if (corners.length !== 4 || !isConvexQuad(corners)) return [];
  const { width, height } = edgeLengths(corners);
  const shortSide = Math.min(width, height);
  // A printed box can sit against one end of the card, leaving up to about
  // its own short side and a half to the far edge.
  const reach = Math.max(10, shortSide * 1.6);
  const xs = corners.map((point) => point.x);
  const ys = corners.map((point) => point.y);
  const margin = reach + 12;
  const x0 = Math.max(0, Math.floor(Math.min(...xs) - margin));
  const y0 = Math.max(0, Math.floor(Math.min(...ys) - margin));
  const x1 = Math.min(src.cols, Math.ceil(Math.max(...xs) + margin));
  const y1 = Math.min(src.rows, Math.ceil(Math.max(...ys) + margin));
  if (x1 - x0 < 16 || y1 - y0 < 16) return [];
  const local = corners.map((point) => ({ x: point.x - x0, y: point.y - y0 }));
  const center = local.reduce((sum, point) => ({ x: sum.x + point.x / 4, y: sum.y + point.y / 4 }), { x: 0, y: 0 });
  const innerArea = width * height;
  let crop: any = null;
  let gray: any = null;
  let views: any[] = [];
  try {
    crop = src.roi(new cv.Rect(x0, y0, x1 - x0, y1 - y0));
    gray = new cv.Mat();
    cv.cvtColor(crop, gray, src.channels() === 4 ? cv.COLOR_RGBA2GRAY : cv.COLOR_RGB2GRAY);
    cv.GaussianBlur(gray, gray, new cv.Size(3, 3), 0);
    views = floorDifferenceViews(crop);
    const difference = views[0];
    const differenceData = difference.data as Uint8Array;
    // Floor-like: within the spread of the crop's own floor around its median.
    const floorLimit = 18;
    const floorShare = (quad: Point[]): number => {
      const quadCenter = quad.reduce((sum, point) => ({ x: sum.x + point.x / 4, y: sum.y + point.y / 4 }), { x: 0, y: 0 });
      const shares: number[] = [];
      for (let edge = 0; edge < 4; edge++) {
        let floorLike = 0;
        let samples = 0;
        const start = quad[edge];
        const end = quad[(edge + 1) % 4];
        const length = Math.hypot(end.x - start.x, end.y - start.y);
        let normal = { x: -(end.y - start.y) / length, y: (end.x - start.x) / length };
        const middle = { x: (start.x + end.x) / 2, y: (start.y + end.y) / 2 };
        if ((middle.x - quadCenter.x) * normal.x + (middle.y - quadCenter.y) * normal.y < 0) normal = { x: -normal.x, y: -normal.y };
        for (let sample = 0; sample <= 20; sample++) {
          const amount = 0.1 + (0.8 * sample) / 20;
          for (let offset = 3; offset <= 8; offset++) {
            const x = Math.round(start.x + (end.x - start.x) * amount + normal.x * offset);
            const y = Math.round(start.y + (end.y - start.y) * amount + normal.y * offset);
            if (x < 0 || y < 0 || x >= difference.cols || y >= difference.rows) continue;
            samples++;
            if (differenceData[y * difference.cols + x] < floorLimit) floorLike++;
          }
        }
        shares.push(samples > 0 ? floorLike / samples : 0);
      }
      shares.sort((first, second) => second - first);
      return (shares[0] + shares[1] + shares[2]) / 3;
    };
    const lines: Line[] = [];
    const options: Array<Array<{ offset: number; value: number }>> = [];
    for (let edge = 0; edge < 4; edge++) {
      const start = local[edge];
      const end = local[(edge + 1) % 4];
      const length = Math.hypot(end.x - start.x, end.y - start.y);
      if (length < 10) return [];
      const along = { x: (end.x - start.x) / length, y: (end.y - start.y) / length };
      let normal = { x: -along.y, y: along.x };
      const middle = { x: (start.x + end.x) / 2, y: (start.y + end.y) / 2 };
      if ((middle.x - center.x) * normal.x + (middle.y - center.y) * normal.y < 0) normal = { x: -normal.x, y: -normal.y };
      lines.push({ point: start, direction: along });
      const peaks = outwardEdgePeaks(gray, start, end, normal, reach)
        .sort((first, second) => second.value - first.value)
        .slice(0, 5);
      options.push([
        { offset: 0, value: edgeStepStrength(gray, start, end, normal, 0) },
        ...peaks,
      ].map((option) => ({ ...option, normal } as { offset: number; value: number; normal: Point })));
    }
    const found: Array<{ quad: Point[]; score: number }> = [];
    const pick = [0, 0, 0, 0];
    const total = options.reduce((product, list) => product * list.length, 1);
    for (let combination = 0; combination < total; combination++) {
      let rest = combination;
      for (let edge = 0; edge < 4; edge++) {
        pick[edge] = rest % options[edge].length;
        rest = Math.floor(rest / options[edge].length);
      }
      const chosen = pick.map((index, edge) => options[edge][index] as { offset: number; value: number; normal: Point });
      if (chosen.every((option) => option.offset === 0)) continue;
      const shifted = lines.map((line, edge) => ({
        point: {
          x: line.point.x + chosen[edge].normal.x * chosen[edge].offset,
          y: line.point.y + chosen[edge].normal.y * chosen[edge].offset,
        },
        direction: line.direction,
      }));
      const quad: Point[] = [];
      for (let index = 0; index < 4; index++) {
        const corner = intersectLines(shifted[(index + 3) % 4], shifted[index]);
        if (!corner) break;
        quad.push(corner);
      }
      if (quad.length !== 4 || !isConvexQuad(quad)) continue;
      const size = edgeLengths(quad);
      const aspect = Math.max(size.width, size.height) / Math.min(size.width, size.height);
      if (Math.abs(aspect - CARD_ASPECT_RATIO) / CARD_ASPECT_RATIO > 0.05) continue;
      if (size.width * size.height < innerArea * 1.25) continue;
      found.push({ quad, score: Math.min(...chosen.map((option) => option.value)) });
    }
    return found
      .sort((first, second) => second.score - first.score)
      .slice(0, 12)
      .map((entry) => ({
        corners: entry.quad.map((point) => ({ x: point.x + x0, y: point.y + y0 })),
        edgeScore: entry.score,
        floorShare: floorShare(entry.quad),
      }));
  } finally {
    crop?.delete();
    gray?.delete();
    for (const view of views) view?.delete();
  }
}

/**
 * Among straight lines supported by enough edge points (within 1 px), the
 * one furthest outward. Where part of an edge found the card boundary and
 * part found the stripe just inside it, the boundary is the outer line.
 */
function outermostSupportedLine(points: Point[], outward: Point, minSupport: number): Line | null {
  let best: { line: Line; outwardness: number } | null = null;
  for (let first = 0; first < points.length; first++) {
    for (let second = first + 1; second < points.length; second++) {
      const a = points[first];
      const b = points[second];
      const length = Math.hypot(b.x - a.x, b.y - a.y);
      if (length < 8) continue;
      const direction = { x: (b.x - a.x) / length, y: (b.y - a.y) / length };
      const inliers = points.filter((point) =>
        Math.abs((point.x - a.x) * direction.y - (point.y - a.y) * direction.x) <= 1
      );
      if (inliers.length < minSupport) continue;
      const line = fitLine(inliers);
      if (!line) continue;
      const outwardness = inliers.reduce((sum, point) => sum + point.x * outward.x + point.y * outward.y, 0) / inliers.length;
      // Prefer outer lines; among lines at the same place, more support.
      const score = outwardness + inliers.length * 1e-3;
      if (!best || score > best.outwardness) best = { line, outwardness: score };
    }
  }
  return best?.line ?? null;
}

/**
 * Place every edge at the first clear brightness step met coming from
 * outside the card: the card's own boundary, before the magnetic stripe or
 * print inside it, even when that boundary is the fainter step (white card
 * on light tile). The step must stand out from the floor's own texture just
 * outside. Returns null when an edge has too little support.
 */
export function outsideInCardCorners(src: any, corners: Point[]): Point[] | null {
  if (corners.length !== 4 || !isConvexQuad(corners)) return null;
  const { width, height } = edgeLengths(corners);
  const shortSide = Math.min(width, height);
  const reachOut = Math.max(6, shortSide * 0.1);
  const reachIn = Math.max(3, shortSide * 0.05);
  const xs = corners.map((point) => point.x);
  const ys = corners.map((point) => point.y);
  const margin = reachOut + 4;
  const x0 = Math.max(0, Math.floor(Math.min(...xs) - margin));
  const y0 = Math.max(0, Math.floor(Math.min(...ys) - margin));
  const x1 = Math.min(src.cols, Math.ceil(Math.max(...xs) + margin));
  const y1 = Math.min(src.rows, Math.ceil(Math.max(...ys) + margin));
  if (x1 - x0 < 16 || y1 - y0 < 16) return null;
  const local = corners.map((point) => ({ x: point.x - x0, y: point.y - y0 }));
  const center = local.reduce((sum, point) => ({ x: sum.x + point.x / 4, y: sum.y + point.y / 4 }), { x: 0, y: 0 });
  let crop: any = null;
  let gray: any = null;
  try {
    crop = src.roi(new cv.Rect(x0, y0, x1 - x0, y1 - y0));
    gray = new cv.Mat();
    cv.cvtColor(crop, gray, cv.COLOR_RGBA2GRAY);
    cv.GaussianBlur(gray, gray, new cv.Size(3, 3), 0);
    const step = 0.5;
    const lines: Line[] = [];
    for (let edge = 0; edge < 4; edge++) {
      const start = local[edge];
      const end = local[(edge + 1) % 4];
      const length = Math.hypot(end.x - start.x, end.y - start.y);
      if (length < 10) return null;
      const along = { x: (end.x - start.x) / length, y: (end.y - start.y) / length };
      let normal = { x: -along.y, y: along.x };
      const middle = { x: (start.x + end.x) / 2, y: (start.y + end.y) / 2 };
      if ((middle.x - center.x) * normal.x + (middle.y - center.y) * normal.y < 0) normal = { x: -normal.x, y: -normal.y };
      const sampleCount = Math.max(12, Math.round(length / 3));
      const points: Point[] = [];
      const grayPx = grayPixels(gray);
      for (let sample = 0; sample <= sampleCount; sample++) {
        // Skip the rounded corners.
        const amount = 0.12 + (0.76 * sample) / sampleCount;
        const base = { x: start.x + (end.x - start.x) * amount, y: start.y + (end.y - start.y) * amount };
        const offsets: number[] = [];
        const values: number[] = [];
        for (let offset = reachOut; offset >= -reachIn; offset -= step) {
          const value = sampleGray(grayPx, base.x + normal.x * offset, base.y + normal.y * offset);
          if (value === null) break;
          offsets.push(offset);
          values.push(value);
        }
        if (values.length < 10) continue;
        // Gradient over 1 px, from outside inward.
        const gradient: number[] = [];
        for (let index = 1; index < values.length - 1; index++) gradient.push(Math.abs(values[index + 1] - values[index - 1]));
        const outerCount = Math.max(4, Math.floor(gradient.length * 0.25));
        const outer = [...gradient.slice(0, outerCount)].sort((a, b) => a - b);
        const floorTexture = outer[Math.floor(outer.length / 2)];
        const threshold = Math.max(4, floorTexture * 3 + 2);
        for (let index = outerCount; index < gradient.length - 1; index++) {
          const value = gradient[index];
          if (value < threshold || value < gradient[index - 1] || value < gradient[index + 1]) continue;
          const denominator = gradient[index - 1] - 2 * value + gradient[index + 1];
          const shift = denominator < 0 ? (0.5 * (gradient[index - 1] - gradient[index + 1])) / denominator : 0;
          const offset = offsets[index + 1] - shift * step;
          points.push({ x: base.x + normal.x * offset, y: base.y + normal.y * offset });
          break;
        }
      }
      if (points.length < Math.max(6, sampleCount * 0.5)) return null;
      const line = outermostSupportedLine(points, normal, Math.max(6, sampleCount * 0.35));
      if (!line) return null;
      lines.push(line);
    }
    const refined: Point[] = [];
    for (let index = 0; index < 4; index++) {
      const corner = intersectLines(lines[(index + 3) % 4], lines[index]);
      if (!corner || !Number.isFinite(corner.x) || !Number.isFinite(corner.y)) return null;
      if (Math.hypot(corner.x - local[index].x, corner.y - local[index].y) > reachOut + 3) return null;
      refined.push({ x: corner.x + x0, y: corner.y + y0 });
    }
    return isConvexQuad(refined) ? refined : null;
  } finally {
    crop?.delete();
    gray?.delete();
  }
}

/** Same detection with another outline: sizes, scale and homography follow. */
/**
 * A card found on an earlier live frame, for following it on the next one:
 * a half-resolution grey patch of the image around it, at (x, y) in the
 * image it was cut from (full image pixels).
 */
export interface CardPatch {
  patch: any;
  /** The same area at full resolution, for the sub-pixel pass. */
  full: any;
  x: number;
  y: number;
}

/** Free a CardPatch's OpenCV memory. */
export function deleteCardPatch(patch: CardPatch | null | undefined): void {
  patch?.patch.delete();
  patch?.full.delete();
}

/** Cut the follow patch around `corners` (image pixels). Caller deletes `patch`. */
export function cardPatchAround(image: any, corners: Point[]): CardPatch | null {
  const xs = corners.map((point) => point.x);
  const ys = corners.map((point) => point.y);
  const x0 = Math.max(0, Math.floor(Math.min(...xs)) - 4) & ~1;
  const y0 = Math.max(0, Math.floor(Math.min(...ys)) - 4) & ~1;
  const x1 = Math.min(image.cols, Math.ceil(Math.max(...xs)) + 4);
  const y1 = Math.min(image.rows, Math.ceil(Math.max(...ys)) + 4);
  if (x1 - x0 < 24 || y1 - y0 < 24) return null;
  const full = grayOf(image, x0, y0, (x1 - x0) & ~1, (y1 - y0) & ~1, false);
  const patch = full ? grayOf(image, x0, y0, (x1 - x0) & ~1, (y1 - y0) & ~1, true) : null;
  if (!full || !patch) {
    full?.delete();
    return null;
  }
  return { patch, full, x: x0, y: y0 };
}

/** Grey copy of an image area, optionally at half resolution. */
function grayOf(image: any, x: number, y: number, width: number, height: number, half: boolean): any | null {
  let view: any = null;
  let gray: any = null;
  try {
    view = image.roi(new cv.Rect(x, y, width, height));
    gray = new cv.Mat();
    cv.cvtColor(view, gray, cv.COLOR_RGBA2GRAY);
    if (!half) {
      const copy = gray;
      gray = null;
      return copy;
    }
    const small = new cv.Mat();
    cv.resize(gray, small, new cv.Size(Math.floor(width / 2), Math.floor(height / 2)), 0, 0, cv.INTER_AREA);
    return small;
  } catch {
    return null;
  } finally {
    view?.delete();
    gray?.delete();
  }
}

/** Best match of `template` in `window`: integer position, sub-pixel offset and score. */
function bestMatch(window: any, template: any): { x: number; y: number; score: number } | null {
  let result: any = null;
  try {
    result = new cv.Mat();
    cv.matchTemplate(window, template, result, cv.TM_CCOEFF_NORMED);
    const best = cv.minMaxLoc(result);
    const { x, y } = best.maxLoc;
    if (x <= 0 || y <= 0 || x >= result.cols - 1 || y >= result.rows - 1) return null;
    const at = (column: number, row: number) => result.floatAt(row, column);
    const subpixel = (minus: number, centre: number, plus: number) => {
      const denominator = minus - 2 * centre + plus;
      return denominator < 0 ? (0.5 * (minus - plus)) / denominator : 0;
    };
    return {
      x: x + subpixel(at(x - 1, y), at(x, y), at(x + 1, y)),
      y: y + subpixel(at(x, y - 1), at(x, y), at(x, y + 1)),
      score: best.maxVal,
    };
  } finally {
    result?.delete();
  }
}

/**
 * How far (image pixels) the card patch moved since it was cut, or null if
 * it cannot be found confidently within `maxShift` pixels. A phone held
 * still moves the card by a pixel or two between frames; translating the
 * accepted outline keeps it from jumping between nearby edges (card edge,
 * stripe edge, printed frame) and skips the full search, which costs most
 * of a phone's frame time. A pure shift leaves the card's size in pixels,
 * and so the scale, unchanged.
 */
export function followCardPatch(image: any, previous: CardPatch, maxShift = 16): Point | null {
  // Coarse: half resolution over the whole reach.
  // The window is clipped at the image border: the card often lies near the
  // frame edge (right foot: card at the left edge), and a window that had
  // to fit whole meant the card was never followed there, so every frame
  // ran the full search. The match must still be an interior peak.
  const reach = Math.ceil(maxShift / 2);
  const x0 = Math.max(0, previous.x - reach * 2) & ~1;
  const y0 = Math.max(0, previous.y - reach * 2) & ~1;
  const width = (Math.min(image.cols, previous.x + previous.full.cols + reach * 2) - x0) & ~1;
  const height = (Math.min(image.rows, previous.y + previous.full.rows + reach * 2) - y0) & ~1;
  if (width < previous.full.cols + 4 || height < previous.full.rows + 4) return null;
  let coarseWindow: any = null;
  let fineWindow: any = null;
  try {
    coarseWindow = grayOf(image, x0, y0, width, height, true);
    if (!coarseWindow) return null;
    const coarse = bestMatch(coarseWindow, previous.patch);
    if (!coarse || coarse.score < 0.9) return null;
    // Fine: full resolution within 3 px of the coarse shift, so the
    // sub-pixel estimate (parabola through the peak) is biased by at most a
    // fraction of a full-resolution pixel.
    const guessX = Math.round(x0 + coarse.x * 2 - previous.x);
    const guessY = Math.round(y0 + coarse.y * 2 - previous.y);
    const fx = Math.max(0, previous.x + guessX - 3);
    const fy = Math.max(0, previous.y + guessY - 3);
    const fineWidth = Math.min(previous.x + guessX + previous.full.cols + 3, image.cols) - fx;
    const fineHeight = Math.min(previous.y + guessY + previous.full.rows + 3, image.rows) - fy;
    if (fineWidth < previous.full.cols + 2 || fineHeight < previous.full.rows + 2) return null;
    fineWindow = grayOf(image, fx, fy, fineWidth, fineHeight, false);
    if (!fineWindow) return null;
    const fine = bestMatch(fineWindow, previous.full);
    if (!fine || fine.score < 0.9) return null;
    return { x: fx + fine.x - previous.x, y: fy + fine.y - previous.y };
  } finally {
    coarseWindow?.delete();
    fineWindow?.delete();
  }
}

export function withCardCorners(result: CardDetectionResult, corners: Point[]): CardDetectionResult {
  const { width, height } = edgeLengths(corners);
  const homography = createCardHomography(corners);
  return {
    ...result,
    corners,
    widthPx: width,
    heightPx: height,
    ppm: calculateCardPPM(width, height),
    homography,
    measurementReady: result.measurementReady && !!homography,
  };
}

/**
 * Morphological opening with a disk of the given radius, in place, via two
 * distance transforms. A kernel-based opening costs O(pixels x kernel area);
 * with the 100+ px disks needed to cut a card loose from grout and glare
 * that took tens of seconds per frame on a phone. This is O(pixels).
 */
function openWithDisk(mask: any, radius: number): void {
  const distance = new cv.Mat();
  const eroded = new cv.Mat();
  try {
    cv.distanceTransform(mask, distance, cv.DIST_L2, 5);
    cv.threshold(distance, eroded, radius, 255, cv.THRESH_BINARY);
    eroded.convertTo(eroded, cv.CV_8U);
    cv.bitwise_not(eroded, eroded);
    cv.distanceTransform(eroded, distance, cv.DIST_L2, 5);
    cv.threshold(distance, mask, radius, 255, cv.THRESH_BINARY_INV);
    mask.convertTo(mask, cv.CV_8U);
  } finally {
    distance.delete();
    eroded.delete();
  }
}

/**
 * Find the card as the region whose colour differs from the floor, instead
 * of by its edges. The back of many ID cards (magnetic stripe, printed boxes,
 * QR code) has stronger internal edges than its faint outline on a cream
 * floor, so edge contours merge the outline with the print and with tile
 * grout. A white card under the same light as a cream tile is about as
 * bright, but bluer, so the difference is measured in Lab with lightness
 * down-weighted (lighting gradients and grout change mostly lightness).
 * The near-black stripe is far from the floor too and joins the card body.
 * Several thresholds are tried; candidateFromQuad refines and gates every
 * outline exactly like the edge-based candidates.
 */
function searchCardBlob(
  rgba: any,
  blurred: any,
  frameArea: number,
  guideRect: FootROI
): CardCandidate | null {
  let difference: any = null;
  let chroma: any = null;
  let mask: any = null;
  let edgeKernel: any = null;
  let edges: any = null;
  let smallViews: any[] = [];
  let smallKernel: any = null;
  try {
    [difference, chroma] = floorDifferenceViews(rgba);

    const guideMin = Math.min(guideRect.width, guideRect.height);
    edgeKernel = cv.Mat.ones(5, 5, cv.CV_8U);
    // Edge support counts both brightness edges and colour-boundary edges:
    // a white card on cream tile may have almost no brightness step.
    edges = new cv.Mat();
    cv.Canny(blurred, edges, 15, 45);
    const colourEdges = new cv.Mat();
    try {
      for (const view of [difference, chroma]) {
        cv.Canny(view, colourEdges, 6, 16);
        cv.bitwise_or(edges, colourEdges, edges);
      }
    } finally {
      colourEdges.delete();
    }
    cv.dilate(edges, edges, edgeKernel, new cv.Point(-1, -1), 1);

    mask = new cv.Mat();
    let best: CardCandidate | null = null;
    // Find card-shaped regions on views shrunk to about 160 px across the
    // guide (the crop arrives upscaled for sub-pixel work); only the final
    // outline is placed on the full-resolution view. Same answer, a fraction
    // of the per-frame cost on a phone.
    const shrink = Math.min(1, 160 / guideMin);
    const small = [difference, chroma].map((view) => {
      const out = new cv.Mat();
      cv.resize(view, out, new cv.Size(Math.max(1, Math.round(view.cols * shrink)), Math.max(1, Math.round(view.rows * shrink))), 0, 0, cv.INTER_AREA);
      return out;
    });
    smallViews = small;
    const smallGuideMin = guideMin * shrink;
    // A wider opening cuts the card loose from grout lines, a lit floor
    // patch or the foot that touch it through narrow necks; a small one
    // keeps a card that is small in the frame.
    const attempts: Array<[number, number, number]> = [];
    for (const viewIndex of [0, 1]) {
      for (const threshold of [15, 10, 22, 32]) {
        for (const openFraction of [0.45, 0.14, 0.05]) attempts.push([viewIndex, threshold, openFraction]);
      }
    }
    const closeKernel = cv.Mat.ones(3, 3, cv.CV_8U);
    smallKernel = closeKernel;
    for (const [viewIndex, threshold, openFraction] of attempts) {
      const view = viewIndex === 0 ? difference : chroma;
      let contours: any = null;
      let hierarchy: any = null;
      try {
        cv.threshold(small[viewIndex], mask, threshold, 255, cv.THRESH_BINARY);
        cv.morphologyEx(mask, mask, cv.MORPH_CLOSE, closeKernel);
        openWithDisk(mask, Math.max(1, (smallGuideMin * openFraction) / 2));
        contours = new cv.MatVector();
        hierarchy = new cv.Mat();
        cv.findContours(mask, contours, hierarchy, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);
        for (let index = 0; index < contours.size(); index++) {
          const contour = contours.get(index);
          try {
            const area = Math.abs(cv.contourArea(contour)) / (shrink * shrink);
            if (area < frameArea * CARD_MIN_AREA_RATIO || area > frameArea * CARD_MAX_AREA_RATIO) continue;
            const box = cv.minAreaRect(contour);
            // Pixel-centre-aligned mapping back to the full-resolution view.
            const points = orderCorners(
              (cv.RotatedRect.points(box) as Point[]).map((point) => ({
                x: (point.x + 0.5) / shrink - 0.5,
                y: (point.y + 0.5) / shrink - 0.5,
              }))
            );
            const onColour = refineCornersOnColour(view, points, cardLevel(small[viewIndex], contour));
            if (!onColour) continue;
            // The colour boundary finds the outline; a short-range gradient
            // pass then snaps it to the sub-pixel brightness edge. The range
            // is kept below the gap to a printed border inside the card.
            const snapped = refineCardCorners(blurred, onColour, 3);
            const refined = snapped && snapped.every(
              (point, corner) => Math.hypot(point.x - onColour[corner].x, point.y - onColour[corner].y) < 2.5
            ) ? snapped : onColour;
            const candidate = candidateFromQuad(refined, area, frameArea, edges, blurred, guideRect, false);
            if (candidate && isBetterCandidate(candidate, best)) {
              best = { ...tightenColourCandidate(candidate), colourRefined: true };
            }
          } finally {
            contour.delete();
          }
        }
      } finally {
        contours?.delete();
        hierarchy?.delete();
      }
      if (best?.measurementReady) break;
    }
    return best;
  } finally {
    difference?.delete();
    chroma?.delete();
    mask?.delete();
    edgeKernel?.delete();
    edges?.delete();
    for (const view of smallViews) view.delete();
    smallKernel?.delete();
  }
}

/** Card guide expanded by half its size on every side, clamped to the frame. */
function guideSearchRegion(
  guideRect: FootROI,
  frameWidth: number,
  frameHeight: number
): FootROI | null {
  const padX = guideRect.width * 0.5;
  const padY = guideRect.height * 0.5;
  const x = Math.max(0, Math.floor(guideRect.x - padX));
  const y = Math.max(0, Math.floor(guideRect.y - padY));
  const right = Math.min(frameWidth, Math.ceil(guideRect.x + guideRect.width + padX));
  const bottom = Math.min(frameHeight, Math.ceil(guideRect.y + guideRect.height + padY));
  if (right - x < 16 || bottom - y < 16) return null;
  return { x, y, width: right - x, height: bottom - y };
}

/**
 * The first, full-resolution pass, but only over the card guide's search
 * region: a card is accepted only near the guide (isInsideGuide), and the
 * rest of a 720x1280 frame cost most of the time on a phone.
 */
function searchGrayAroundGuide(
  blurred: any,
  frameArea: number,
  guideRect: FootROI,
  frameWidth: number,
  frameHeight: number
): CardCandidate | null {
  const region = guideSearchRegion(guideRect, frameWidth, frameHeight);
  if (!region) return null;
  let view: any = null;
  let crop: any = null;
  try {
    // The ROI header shares (and pins) the whole frame's buffer: delete it
    // too, or every live frame leaks a full-size grey image.
    view = blurred.roi(new cv.Rect(region.x, region.y, region.width, region.height));
    crop = view.clone();
    const local = searchGrayImage(
      crop,
      frameArea,
      { x: guideRect.x - region.x, y: guideRect.y - region.y, width: guideRect.width, height: guideRect.height },
      [[35, 125]]
    );
    if (!local) return null;
    const corners = local.corners.map((point) => ({ x: point.x + region.x, y: point.y + region.y }));
    const homography = createCardHomography(corners);
    const homographyLost = local.measurementReady && !homography;
    return {
      ...local,
      corners,
      homography,
      measurementReady: local.measurementReady && !!homography,
      issue: homographyLost ? 'homography-failed' : local.issue,
      quality: homographyLost ? 'low' : local.quality,
    };
  } finally {
    view?.delete();
    crop?.delete();
  }
}

/**
 * Find a card by its magnetic stripe. On a card back the stripe and the
 * printed panels are far stronger than the card's own outline (a thin white
 * margin against a bright floor), and every edge search locks onto them. The
 * stripe itself is unmistakable: a dark band that runs the card's full
 * length, so its ends are the card's short edges. The long edges are the
 * pair of parallel edges, one beyond the stripe and one on its other side,
 * whose spacing gives ID-1 proportions with the stripe's length.
 */
function searchStripeCard(blurred: any, frameArea: number, guideRect: FootROI): CardCandidate | null {
  const guideSize = Math.max(guideRect.width, guideRect.height);
  const x0 = Math.max(0, Math.floor(guideRect.x - guideRect.width * 0.45));
  const y0 = Math.max(0, Math.floor(guideRect.y - guideRect.height * 0.45));
  const x1 = Math.min(blurred.cols, Math.ceil(guideRect.x + guideRect.width * 1.45));
  const y1 = Math.min(blurred.rows, Math.ceil(guideRect.y + guideRect.height * 1.45));
  if (x1 - x0 < 32 || y1 - y0 < 32) return null;
  let view: any = null;
  let dark: any = null;
  let kernel: any = null;
  let contours: any = null;
  let hierarchy: any = null;
  let edges: any = null;
  let edgeKernel: any = null;
  try {
    view = blurred.roi(new cv.Rect(x0, y0, x1 - x0, y1 - y0));
    const level = Math.min(90, cv.mean(view)[0] * 0.45);
    dark = new cv.Mat();
    cv.threshold(view, dark, level, 255, cv.THRESH_BINARY_INV);
    kernel = cv.Mat.ones(5, 5, cv.CV_8U);
    cv.morphologyEx(dark, dark, cv.MORPH_OPEN, kernel);
    contours = new cv.MatVector();
    hierarchy = new cv.Mat();
    cv.findContours(dark, contours, hierarchy, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);
    let stripe: { center: Point; along: Point; halfLength: number; halfThickness: number } | null = null;
    for (let index = 0; index < contours.size(); index++) {
      const contour = contours.get(index);
      try {
        const rect = cv.minAreaRect(contour);
        const long = Math.max(rect.size.width, rect.size.height);
        const short = Math.min(rect.size.width, rect.size.height);
        if (short <= 0 || long < guideSize * 0.45 || long > guideSize * 1.7) continue;
        const elongation = long / short;
        if (elongation < 4 || elongation > 14) continue;
        if (Math.abs(cv.contourArea(contour)) < rect.size.width * rect.size.height * 0.75) continue;
        const radians = (rect.angle * Math.PI) / 180;
        let along = rect.size.width >= rect.size.height
          ? { x: Math.cos(radians), y: Math.sin(radians) }
          : { x: -Math.sin(radians), y: Math.cos(radians) };
        if (along.x < 0) along = { x: -along.x, y: -along.y };
        if (Math.abs(along.y) > Math.sin((25 * Math.PI) / 180)) continue;
        if (!stripe || long / 2 > stripe.halfLength) {
          stripe = {
            center: { x: rect.center.x + x0, y: rect.center.y + y0 },
            along,
            halfLength: long / 2,
            halfThickness: short / 2,
          };
        }
      } finally {
        contour.delete();
      }
    }
    if (!stripe) return null;

    // Mean gradient across lines parallel to the stripe, by signed offset
    // (positive: down the image), over the middle of the stripe's length.
    const { center, along, halfLength, halfThickness } = stripe;
    const normal = { x: -along.y, y: along.x };
    const expectedHeight = (2 * halfLength) / CARD_ASPECT_RATIO;
    // A magnetic stripe is 10-13 mm of the card's 54 mm. A thinner dark
    // band is a printed border on a card front, usually shorter than the
    // card, so its ends are not the card's edges.
    const thicknessRatio = (2 * halfThickness) / expectedHeight;
    if (thicknessRatio < 0.16 || thicknessRatio > 0.32) return null;
    const step = 0.5;
    const reach = expectedHeight * 1.15;
    const offsets: number[] = [];
    const strength: number[] = [];
    const blurredPx = grayPixels(blurred);
    for (let offset = -reach; offset <= reach; offset += step) {
      let sum = 0;
      let count = 0;
      for (let sample = 0; sample <= 30; sample++) {
        const amount = -0.8 + (1.6 * sample) / 30;
        const bx = center.x + along.x * halfLength * amount + normal.x * offset;
        const by = center.y + along.y * halfLength * amount + normal.y * offset;
        const after = sampleGray(blurredPx, bx + normal.x * 0.75, by + normal.y * 0.75);
        const before = sampleGray(blurredPx, bx - normal.x * 0.75, by - normal.y * 0.75);
        if (after === null || before === null) continue;
        sum += Math.abs(after - before);
        count++;
      }
      offsets.push(offset);
      strength.push(count >= 20 ? sum / count : 0);
    }
    const peaks: Array<{ offset: number; value: number }> = [];
    for (let index = 1; index < strength.length - 1; index++) {
      const value = strength[index];
      if (value < 3 || value < strength[index - 1] || value < strength[index + 1]) continue;
      if (Math.abs(offsets[index]) < halfThickness - 2) continue;
      peaks.push({ offset: offsets[index], value });
    }
    // One edge on the stripe's side of the card (the stripe's own edge, or a
    // margin beyond it), the other across the card from it.
    let best: { first: number; second: number; error: number } | null = null;
    for (const side of [-1, 1]) {
      for (const outer of peaks) {
        const distance = outer.offset * side;
        // The stripe sits within a few millimetres of the card's edge.
        if (distance < halfThickness - 2 || distance > halfThickness + expectedHeight * 0.15) continue;
        for (const inner of peaks) {
          if (inner.offset * side >= -halfThickness) continue;
          const span = Math.abs(outer.offset - inner.offset);
          const error = Math.abs(span / expectedHeight - 1);
          if (error > 0.08) continue;
          if (!best || error < best.error) best = { first: outer.offset, second: inner.offset, error };
        }
      }
    }
    if (!best) return null;

    const lineAt = (offset: number): Line => ({
      point: { x: center.x + normal.x * offset, y: center.y + normal.y * offset },
      direction: along,
    });
    const endAt = (sign: number): Line => ({
      point: { x: center.x + along.x * halfLength * sign, y: center.y + along.y * halfLength * sign },
      direction: normal,
    });
    const top = lineAt(Math.min(best.first, best.second));
    const bottom = lineAt(Math.max(best.first, best.second));
    const left = endAt(-1);
    const right = endAt(1);
    const corners = [
      intersectLines(top, left),
      intersectLines(top, right),
      intersectLines(bottom, right),
      intersectLines(bottom, left),
    ];
    if (corners.some((corner) => !corner)) return null;
    const points = corners as Point[];
    const quadArea = Math.abs(signedPolygonArea(points));
    if (quadArea < frameArea * CARD_MIN_AREA_RATIO || quadArea > frameArea * CARD_MAX_AREA_RATIO) return null;

    // A white card's outline on a bright floor is faint: sensitive edges.
    edges = new cv.Mat();
    cv.Canny(blurred, edges, 8, 24);
    edgeKernel = cv.Mat.ones(5, 5, cv.CV_8U);
    cv.dilate(edges, edges, edgeKernel, new cv.Point(-1, -1), 1);
    return candidateFromQuad(points, quadArea, frameArea, edges, blurred, guideRect);
  } finally {
    view?.delete();
    dark?.delete();
    kernel?.delete();
    contours?.delete();
    hierarchy?.delete();
    edges?.delete();
    edgeKernel?.delete();
  }
}

/**
 * Search only around the card guide, enlarged and with progressively more
 * sensitive edge thresholds. This finds a white card on a white floor (or the
 * plain back of a card) whose edges are too faint for the whole-frame pass,
 * and keeps tile grout elsewhere in the frame from competing.
 */
function searchCardGuide(
  gray: any,
  rgba: any,
  frameWidth: number,
  frameHeight: number,
  guideRect: FootROI,
  throttleColour = false,
  frameArea = frameWidth * frameHeight
): CardCandidate | null {
  const region = guideSearchRegion(guideRect, frameWidth, frameHeight);
  if (!region) return null;
  const scale = Math.min(3, Math.max(1, 420 / Math.min(region.width, region.height)));
  let view: any = null;
  let resized: any = null;
  let blurred: any = null;
  let colourView: any = null;
  let colourResized: any = null;
  try {
    view = gray.roi(new cv.Rect(region.x, region.y, region.width, region.height));
    resized = new cv.Mat();
    cv.resize(
      view,
      resized,
      new cv.Size(Math.round(region.width * scale), Math.round(region.height * scale)),
      0,
      0,
      cv.INTER_LINEAR
    );
    blurred = new cv.Mat();
    cv.GaussianBlur(resized, blurred, new cv.Size(5, 5), 0);
    const localGuide: FootROI = {
      x: (guideRect.x - region.x) * scale,
      y: (guideRect.y - region.y) * scale,
      width: guideRect.width * scale,
      height: guideRect.height * scale,
    };
    const localArea = frameArea * scale * scale;
    let local = searchGrayImage(blurred, localArea, localGuide, [[35, 125], [15, 45]]);
    // Line search with thresholds from the crop's own gradients, then a
    // fixed sensitive one: a printed card back (magnetic stripe, QR code)
    // raises the adaptive threshold above its faint white-on-cream outline.
    for (const fixedHigh of [undefined, 45]) {
      if (local?.measurementReady) break;
      const fromLines = searchCardLines(blurred, localArea, localGuide, fixedHigh);
      if (fromLines && isBetterCandidate(fromLines, local)) local = fromLines;
    }
    if (!local?.measurementReady) {
      const fromStripe = searchStripeCard(blurred, localArea, localGuide);
      if (fromStripe && isBetterCandidate(fromStripe, local)) local = fromStripe;
    }
    const skipColour = throttleColour && colourSearchSkips > 0;
    if (skipColour) colourSearchSkips--;
    if (!local?.measurementReady && rgba && !skipColour) {
      colourView = rgba.roi(new cv.Rect(region.x, region.y, region.width, region.height));
      colourResized = new cv.Mat();
      cv.resize(colourView, colourResized, new cv.Size(resized.cols, resized.rows), 0, 0, cv.INTER_LINEAR);
      const fromColour = searchCardBlob(colourResized, blurred, localArea, localGuide);
      if (fromColour && isBetterCandidate(fromColour, local)) local = fromColour;
      if (throttleColour) colourSearchSkips = fromColour?.measurementReady ? 0 : COLOUR_SEARCH_SKIP_AFTER_MISS;
    }
    if (!local) return null;

    // Undo the crop and the pixel-centre-aligned resize exactly.
    const corners = local.corners.map((point) => ({
      x: (point.x + 0.5) / scale - 0.5 + region.x,
      y: (point.y + 0.5) / scale - 0.5 + region.y,
    }));
    const homography = createCardHomography(corners);
    const homographyLost = local.measurementReady && !homography;
    return {
      ...local,
      corners,
      widthPx: local.widthPx / scale,
      heightPx: local.heightPx / scale,
      ppm: local.ppm / scale,
      homography,
      measurementReady: local.measurementReady && !!homography,
      issue: homographyLost ? 'homography-failed' : local.issue,
      quality: homographyLost ? 'low' : local.quality,
    };
  } finally {
    view?.delete();
    resized?.delete();
    blurred?.delete();
    colourView?.delete();
    colourResized?.delete();
  }
}

/**
 * Detect a standard ID-1 card from a single RGBA OpenCV frame.
 *
 * The primary pass follows closed Canny edges plus an adaptive-threshold pass
 * over the whole frame. When that does not yield a measurement-ready card and
 * a card guide is known, a second, more sensitive search runs on an enlarged
 * crop around the guide. RETR_LIST is intentional: a card can be nested
 * inside the outline of a foot/shadow and therefore may not be external.
 */
export function detectCard(
  src: any,
  frameWidth: number,
  frameHeight: number,
  options: CardDetectionOptions = {}
): CardDetectionResult {
  const frameArea = options.frameArea ?? frameWidth * frameHeight;
  let gray: any = null;
  let blurred: any = null;
  longEdgeAcross = options.longEdgeAcross === true;

  try {
    gray = new cv.Mat();
    blurred = new cv.Mat();
    cv.cvtColor(src, gray, cv.COLOR_RGBA2GRAY);
    cv.GaussianBlur(gray, blurred, new cv.Size(5, 5), 0);

    let best = options.guideRect
      ? searchGrayAroundGuide(blurred, frameArea, options.guideRect, frameWidth, frameHeight)
      : searchGrayImage(blurred, frameArea, options.guideRect, [[35, 125]]);
    if (options.guideRect && !best?.measurementReady) {
      const guided = searchCardGuide(
        gray,
        src,
        frameWidth,
        frameHeight,
        options.guideRect,
        options.throttleColourSearch === true,
        frameArea
      );
      if (guided && isBetterCandidate(guided, best)) best = guided;
    }
    // Nothing near the guide: look at the whole frame only to say "move the
    // card into the guide". It cannot measure there, so live video runs it
    // on every third frame.
    if (options.guideRect && !best) {
      const skipWide = options.throttleColourSearch === true && wideSearchSkips > 0;
      if (skipWide) wideSearchSkips--;
      else {
        best = searchGrayImage(blurred, frameArea, options.guideRect, [[35, 125]]);
        if (options.throttleColourSearch === true) wideSearchSkips = WIDE_SEARCH_SKIP;
      }
    }

    if (!best) return { ...EMPTY_RESULT };

    // Final sub-pixel pass at full resolution. Candidates from the guide
    // search were refined on an upscaled crop; mapping back loses a little
    // accuracy, and a second pass from an already-close outline is stable.
    if (best.measurementReady && !best.colourRefined) {
      const refined = refineCardCorners(blurred, best.corners);
      const refinedHomography = refined ? createCardHomography(refined) : null;
      if (refined && refinedHomography) {
        best = { ...best, corners: refined, homography: refinedHomography };
      }
    }
    return {
      detected: true,
      confidence: best.confidence,
      widthPx: best.widthPx,
      heightPx: best.heightPx,
      corners: best.corners,
      ppm: best.ppm,
      homography: best.homography,
      measurementReady: best.measurementReady,
      quality: best.quality,
      issue: best.issue,
      edgeConsistency: best.edgeConsistency,
      perspectiveScore: best.perspectiveScore,
      areaRatio: best.areaRatio,
    };
  } finally {
    gray?.delete();
    blurred?.delete();
    longEdgeAcross = false;
  }
}

/** Draw the card outline and scale estimate on the transparent overlay. */
export function drawCardOverlay(
  ctx: CanvasRenderingContext2D,
  result: CardDetectionResult,
  scaleX: number,
  scaleY: number
): void {
  if (!result.detected || !result.corners) return;

  const corners = result.corners.map((point) => ({
    x: point.x * scaleX,
    y: point.y * scaleY,
  }));
  const alpha = Math.max(0.55, result.confidence);
  const color =
    result.confidence > 0.7
      ? `rgba(34,197,94,${alpha})`
      : `rgba(234,179,8,${alpha})`;

  ctx.strokeStyle = color;
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(corners[0].x, corners[0].y);
  for (let i = 1; i < corners.length; i++) ctx.lineTo(corners[i].x, corners[i].y);
  ctx.closePath();
  ctx.stroke();

  for (const point of corners) {
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(point.x, point.y, 6, 0, Math.PI * 2);
    ctx.fill();
  }

  const labelY = Math.max(18, Math.min(...corners.map((point) => point.y)) - 10);
  const labelX = Math.max(6, Math.min(...corners.map((point) => point.x)));
  ctx.fillStyle = color;
  ctx.font = 'bold 13px Inter, sans-serif';
  ctx.fillText(
    result.measurementReady ? 'ID-1 reference ready' : 'Adjust ID-1 reference',
    labelX,
    labelY
  );
}
