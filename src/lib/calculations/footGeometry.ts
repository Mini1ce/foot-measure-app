import type { FootContourResult, HomographyTransform, Point } from '@/types';
import { invertHomography, transformPoint } from './homography';
import { clamp01, distance, median } from '@/lib/math';

interface ProjectedPoint {
  image: Point;
  plane: Point;
  major: number;
  minor: number;
}

interface WidthSlice {
  centerMajor: number;
  normalizedPosition: number;
  width: number;
  minimumMinor: number;
  maximumMinor: number;
}

function percentile(values: number[], amount: number): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const position = clamp01(amount) * (sorted.length - 1);
  const lower = Math.floor(position);
  const upper = Math.ceil(position);
  if (lower === upper) return sorted[lower];
  const weight = position - lower;
  return sorted[lower] * (1 - weight) + sorted[upper] * weight;
}

function emptyResult(): FootContourResult {
  return {
    detected: false,
    lengthPx: 0,
    widthPx: 0,
    contourPoints: [],
    heelPoint: null,
    toePoint: null,
    widestPoints: null,
    geometryConfidence: 0,
    shapeSignature: [],
  };
}

function covarianceAxis(points: Point[]): { center: Point; majorAxis: Point; minorAxis: Point } {
  const center = points.reduce(
    (sum, point) => ({
      x: sum.x + point.x / points.length,
      y: sum.y + point.y / points.length,
    }),
    { x: 0, y: 0 }
  );
  let covarianceXX = 0;
  let covarianceYY = 0;
  let covarianceXY = 0;
  for (const point of points) {
    const x = point.x - center.x;
    const y = point.y - center.y;
    covarianceXX += x * x;
    covarianceYY += y * y;
    covarianceXY += x * y;
  }
  const angle = 0.5 * Math.atan2(2 * covarianceXY, covarianceXX - covarianceYY);
  const majorAxis = { x: Math.cos(angle), y: Math.sin(angle) };
  return {
    center,
    majorAxis,
    minorAxis: { x: -majorAxis.y, y: majorAxis.x },
  };
}

function buildWidthSlices(
  projectedContour: ProjectedPoint[],
  minimumMajor: number,
  length: number,
  binCount: number
): WidthSlice[] {
  const slices: WidthSlice[] = [];
  for (let bin = 0; bin < binCount; bin++) {
    const centerMajor = minimumMajor + (length * (bin + 0.5)) / binCount;
    const intersections: number[] = [];
    for (let index = 0; index < projectedContour.length; index++) {
      const first = projectedContour[index];
      const second = projectedContour[(index + 1) % projectedContour.length];
      const crosses =
        (first.major <= centerMajor && second.major > centerMajor) ||
        (second.major <= centerMajor && first.major > centerMajor);
      if (!crosses) continue;
      const amount = (centerMajor - first.major) / (second.major - first.major);
      intersections.push(first.minor + (second.minor - first.minor) * amount);
    }
    if (intersections.length < 2) continue;
    const minimumMinor = Math.min(...intersections);
    const maximumMinor = Math.max(...intersections);
    const width = maximumMinor - minimumMinor;
    if (width <= 0) continue;
    slices.push({
      centerMajor,
      normalizedPosition: (bin + 0.5) / binCount,
      width,
      minimumMinor,
      maximumMinor,
    });
  }
  return slices;
}

function endWidth(slices: WidthSlice[], start: number, end: number): number {
  return median(
    slices
      .filter((slice) => slice.normalizedPosition >= start && slice.normalizedPosition <= end)
      .map((slice) => slice.width)
  );
}

/**
 * Measure a contour in either image space or the card's millimetre plane.
 * Width is the upper quartile of sustained perpendicular cross-sections in
 * the 32–82% heel-relative region. This excludes heel/toe end effects and is
 * deliberately not the single largest mask slice.
 */
export function measureFootGeometry(
  imagePoints: Point[],
  homography: HomographyTransform | null = null
): FootContourResult {
  if (imagePoints.length < 12) return emptyResult();

  const analysisPoints: { image: Point; plane: Point }[] = [];
  for (const image of imagePoints) {
    const plane = homography ? transformPoint(homography, image) : image;
    if (!plane || !Number.isFinite(plane.x) || !Number.isFinite(plane.y)) {
      return emptyResult();
    }
    analysisPoints.push({ image, plane });
  }

  const axes = covarianceAxis(analysisPoints.map((item) => item.plane));
  const projectedContour: ProjectedPoint[] = analysisPoints.map(({ image, plane }) => {
    const relativeX = plane.x - axes.center.x;
    const relativeY = plane.y - axes.center.y;
    return {
      image,
      plane,
      major: relativeX * axes.majorAxis.x + relativeY * axes.majorAxis.y,
      minor: relativeX * axes.minorAxis.x + relativeY * axes.minorAxis.y,
    };
  });
  const projected = [...projectedContour].sort((first, second) => first.major - second.major);

  const endpointTrim = projected.length >= 100 ? Math.floor(projected.length * 0.005) : 0;
  const firstEnd = projected[endpointTrim];
  const secondEnd = projected[projected.length - 1 - endpointTrim];
  const planeLength = secondEnd.major - firstEnd.major;
  if (!Number.isFinite(planeLength) || planeLength <= 0) return emptyResult();

  const binCount = 36;
  const slices = buildWidthSlices(projectedContour, firstEnd.major, planeLength, binCount);
  if (slices.length < 12) return emptyResult();

  // The forefoot is normally wider than the heel. If both ends are nearly
  // symmetric, either direction yields the same robust central-width result.
  const firstSideWidth = endWidth(slices, 0.08, 0.28);
  const secondSideWidth = endWidth(slices, 0.72, 0.92);
  const toeAtFirstEnd = firstSideWidth > secondSideWidth;
  const heelEnd = toeAtFirstEnd ? secondEnd : firstEnd;
  const toeEnd = toeAtFirstEnd ? firstEnd : secondEnd;
  const planeLengthPoints: [Point, Point] = [heelEnd.major, toeEnd.major]
    .map((major) => ({
      x: axes.center.x + axes.majorAxis.x * major,
      y: axes.center.y + axes.majorAxis.y * major,
    })) as [Point, Point];

  const candidateSlices = slices.filter((slice) => {
    const heelRelative = toeAtFirstEnd
      ? 1 - slice.normalizedPosition
      : slice.normalizedPosition;
    return heelRelative >= 0.32 && heelRelative <= 0.82;
  });
  if (candidateSlices.length < 8) return emptyResult();

  const candidateWidths = candidateSlices.map((slice) => slice.width);
  const representativeWidth = percentile(candidateWidths, 0.75);
  const selectedSlice = candidateSlices.reduce((best, slice) =>
    Math.abs(slice.width - representativeWidth) < Math.abs(best.width - representativeWidth)
      ? slice
      : best
  );
  const planeWidthPoints: [Point, Point] = [selectedSlice.minimumMinor, selectedSlice.maximumMinor]
    .map((minor) => ({
      x: axes.center.x + axes.majorAxis.x * selectedSlice.centerMajor + axes.minorAxis.x * minor,
      y: axes.center.y + axes.majorAxis.y * selectedSlice.centerMajor + axes.minorAxis.y * minor,
    })) as [Point, Point];
  let widthImagePoints = planeWidthPoints;
  let lengthImagePoints = planeLengthPoints;
  if (homography) {
    const inverse = invertHomography(homography);
    if (!inverse) return emptyResult();
    const first = transformPoint(inverse, planeWidthPoints[0]);
    const second = transformPoint(inverse, planeWidthPoints[1]);
    if (!first || !second) return emptyResult();
    widthImagePoints = [first, second];
    const heelImage = transformPoint(inverse, planeLengthPoints[0]);
    const toeImage = transformPoint(inverse, planeLengthPoints[1]);
    if (!heelImage || !toeImage) return emptyResult();
    lengthImagePoints = [heelImage, toeImage];
  }
  const widthToLengthRatio = representativeWidth / planeLength;
  if (widthToLengthRatio < 0.16 || widthToLengthRatio > 0.62) return emptyResult();

  const medianWidth = median(candidateWidths);
  const medianAbsoluteDeviation = median(
    candidateWidths.map((value) => Math.abs(value - medianWidth))
  );
  const profileConsistency = medianWidth > 0
    ? clamp01(1 - medianAbsoluteDeviation / (medianWidth * 0.28))
    : 0;
  const sliceCoverage = clamp01(candidateSlices.length / 18);
  const geometryConfidence = clamp01(profileConsistency * 0.72 + sliceCoverage * 0.28);

  const signature: number[] = [];
  for (let segment = 0; segment < 10; segment++) {
    const start = segment / 10;
    const end = (segment + 1) / 10;
    const values = slices
      .filter((slice) => slice.normalizedPosition >= start && slice.normalizedPosition < end)
      .map((slice) => slice.width / planeLength);
    signature.push(values.length > 0 ? median(values) : 0);
  }
  if (toeAtFirstEnd) signature.reverse();

  const sampleStep = Math.max(1, Math.ceil(imagePoints.length / 500));
  const contourPoints = imagePoints.filter((_, index) => index % sampleStep === 0);
  return {
    detected: true,
    lengthPx: distance(lengthImagePoints[0], lengthImagePoints[1]),
    widthPx: distance(widthImagePoints[0], widthImagePoints[1]),
    contourPoints,
    heelPoint: lengthImagePoints[0],
    toePoint: lengthImagePoints[1],
    widestPoints: widthImagePoints,
    geometryConfidence,
    shapeSignature: signature,
  };
}

// ─── Heel-against-wall measurement ─────────────────────────────────────────

/**
 * The wall the heel touches, located from the reference card pushed against
 * the same wall. The heel itself is usually hidden by the leg from a phone
 * held above the foot, so length is measured from this line to the toe tip.
 */
export interface WallReference {
  /** Two image points on the wall-floor line (the card's wall-side edge). */
  imageLine: [Point, Point];
  /** The same line on the card plane, millimetres. */
  planeLine: [Point, Point];
  /** Unit normal on the card plane pointing away from the wall. */
  planeNormal: Point;
  /** Image point on the floor side (the card centre), for clipping masks. */
  imageInterior: Point;
}

export interface CameraCenter {
  x: number;
  y: number;
  /** Height above the floor, millimetres. */
  height: number;
}

/**
 * Wall line from the card edge lowest in the image. The on-screen guides put
 * the wall at the bottom of the frame, so the card edge nearest the bottom is
 * the one pushed against the wall.
 */
export function wallReferenceFromCard(
  corners: Point[] | null,
  homography: HomographyTransform | null
): WallReference | null {
  if (!corners || corners.length !== 4 || !homography) return null;
  let bestEdge = -1;
  let bestY = Number.NEGATIVE_INFINITY;
  for (let edge = 0; edge < 4; edge++) {
    const midY = (corners[edge].y + corners[(edge + 1) % 4].y) / 2;
    if (midY > bestY) {
      bestY = midY;
      bestEdge = edge;
    }
  }
  const imageA = corners[bestEdge];
  const imageB = corners[(bestEdge + 1) % 4];
  const planeA = transformPoint(homography, imageA);
  const planeB = transformPoint(homography, imageB);
  const imageInterior = corners.reduce(
    (sum, point) => ({ x: sum.x + point.x / 4, y: sum.y + point.y / 4 }),
    { x: 0, y: 0 }
  );
  const planeInterior = transformPoint(homography, imageInterior);
  if (!planeA || !planeB || !planeInterior) return null;
  const length = distance(planeA, planeB);
  if (!(length > 1)) return null;
  const along = { x: (planeB.x - planeA.x) / length, y: (planeB.y - planeA.y) / length };
  let normal = { x: -along.y, y: along.x };
  if ((planeInterior.x - planeA.x) * normal.x + (planeInterior.y - planeA.y) * normal.y < 0) {
    normal = { x: -normal.x, y: -normal.y };
  }
  return {
    imageLine: [imageA, imageB],
    planeLine: [planeA, planeB],
    planeNormal: normal,
    imageInterior,
  };
}

/**
 * Camera position on the card plane from the image-to-plane homography and a
 * nominal focal length (principal point at the image centre). A 10% focal
 * error moves the estimated height by about 10%, which only scales the small
 * parallax correction below.
 */
export function estimateCameraCenter(
  homography: HomographyTransform,
  frameWidth: number,
  frameHeight: number,
  focalPx: number
): CameraCenter | null {
  const inverse = invertHomography(homography);
  if (!inverse || !(focalPx > 0)) return null;
  const [g11, g12, g13, g21, g22, g23, g31, g32, g33] = inverse.matrix;
  const cx = frameWidth / 2 - 0.5;
  const cy = frameHeight / 2 - 0.5;
  // K^-1 * G, column by column.
  const column = (a: number, b: number, c: number) => [(a - cx * c) / focalPx, (b - cy * c) / focalPx, c];
  const m1 = column(g11, g21, g31);
  const m2 = column(g12, g22, g32);
  const m3 = column(g13, g23, g33);
  const norm = (v: number[]) => Math.hypot(v[0], v[1], v[2]);
  let scale = 2 / (norm(m1) + norm(m2));
  if (!Number.isFinite(scale)) return null;
  if (m3[2] * scale < 0) scale = -scale; // the plane lies in front of the camera
  const r1 = m1.map((value) => value * scale);
  const r2 = m2.map((value) => value * scale);
  const t = m3.map((value) => value * scale);
  const r3 = [
    r1[1] * r2[2] - r1[2] * r2[1],
    r1[2] * r2[0] - r1[0] * r2[2],
    r1[0] * r2[1] - r1[1] * r2[0],
  ];
  const dot = (a: number[], b: number[]) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const center = { x: -dot(r1, t), y: -dot(r2, t), height: Math.abs(dot(r3, t)) };
  return Number.isFinite(center.x) && Number.isFinite(center.y) && center.height > 50
    ? center
    : null;
}

/**
 * The silhouette edge of a foot is above the floor (toe tip about 11 mm, ball
 * edges about 18 mm). Seen from the camera it lands further from the point
 * below the camera than it really is; move it back along that ray.
 */
function removeParallax(point: Point, camera: CameraCenter | null, heightMm: number): Point {
  if (!camera || camera.height <= heightMm * 2) return point;
  const amount = heightMm / camera.height;
  return {
    x: point.x + (camera.x - point.x) * amount,
    y: point.y + (camera.y - point.y) * amount,
  };
}

export const TOE_TIP_EDGE_HEIGHT_MM = 11;
export const BALL_EDGE_HEIGHT_MM = 18;
/**
 * A ball edge's effective silhouette height depends on which way the camera
 * sees it: the edge turned away from the camera reads higher, the edge facing
 * it lower. Height = BALL_EDGE_HEIGHT_MM + this · (outward horizontal distance
 * from below the camera / camera height), clamped to
 * [0, BALL_EDGE_MAX_HEIGHT_MM].
 *
 * Empirical: fitted on 13 real phone frames of both feet with two-book ruler
 * widths (2026-12-16). With a fixed 18 mm, width read +2 mm with the phone
 * over the foot and up to +20 mm with it ~14 cm to the side (card-beside-foot
 * framing puts it there); with this term, all frames read within ±3 mm
 * except one whose card scale was also off. Refitted 2026-12-25 (120 to 90)
 * on 35 frames with whole-card outlines and a 107 mm ruler width: the mean
 * error went from -2.7 mm to about 0. The synthetic foot in
 * scripts/accuracy-sim.cjs does not show this effect, so the cause is not
 * settled; re-check on new feet and phones.
 */
export const BALL_EDGE_HEIGHT_PER_SLOPE_MM = 90;
export const BALL_EDGE_MAX_HEIGHT_MM = 60;

function ballEdgeHeight(point: Point, outward: Point, camera: CameraCenter | null): number {
  if (!camera) return BALL_EDGE_HEIGHT_MM;
  const slope = ((point.x - camera.x) * outward.x + (point.y - camera.y) * outward.y) / camera.height;
  return Math.max(0, Math.min(BALL_EDGE_MAX_HEIGHT_MM, BALL_EDGE_HEIGHT_MM + BALL_EDGE_HEIGHT_PER_SLOPE_MM * slope));
}

/**
 * The two outline points that bound the ball of the foot on either side,
 * measured square to the foot's axis. The axis is the centre line of the
 * mid-foot and forefoot cross-sections (35-85% of the length): the ankle,
 * and the leg when a mask includes it, stay out of it. Works in the wall
 * frame (major = from the wall, minor = along it). Null when too sparse.
 */
function ballWidthPoints(
  projected: ProjectedPoint[],
  slices: WidthSlice[],
  rawLength: number
): { low: ProjectedPoint; high: ProjectedPoint; across: { major: number; minor: number } } | null {
  const centre = slices.filter((slice) => slice.normalizedPosition >= 0.35 && slice.normalizedPosition <= 0.85);
  if (centre.length < 8) return null;
  // Least-squares centre line: minor = a + slope · major.
  const meanMajor = centre.reduce((sum, slice) => sum + slice.centerMajor, 0) / centre.length;
  const mids = centre.map((slice) => (slice.minimumMinor + slice.maximumMinor) / 2);
  const meanMinor = mids.reduce((sum, value) => sum + value, 0) / mids.length;
  let sxy = 0;
  let sxx = 0;
  centre.forEach((slice, index) => {
    sxy += (slice.centerMajor - meanMajor) * (mids[index] - meanMinor);
    sxx += (slice.centerMajor - meanMajor) ** 2;
  });
  if (!(sxx > 0)) return null;
  // A foot turned more than ~20° from square to the wall is not trusted.
  const slope = Math.max(-0.36, Math.min(0.36, sxy / sxx));
  const norm = Math.hypot(1, slope);
  const axis = { major: 1 / norm, minor: slope / norm };
  const across = { major: -axis.minor, minor: axis.major };

  // Ball band (50-74% of the length from the heel: the big- and little-toe
  // joints), measured along the axis from the toe end.
  const alongOf = (point: ProjectedPoint) => point.major * axis.major + point.minor * axis.minor;
  const toeAlong = Math.max(...projected.map(alongOf));
  const from = toeAlong - rawLength * 0.5;
  // Stop short of the toes: a splayed little toe is not ball width.
  const to = toeAlong - rawLength * 0.26;
  const region = projected.filter((point) => {
    const along = alongOf(point);
    return along >= from && along <= to;
  });
  if (region.length < 20) return null;
  const offsetOf = (point: ProjectedPoint) => point.major * across.major + point.minor * across.minor;
  const sorted = [...region].sort((first, second) => offsetOf(first) - offsetOf(second));
  // Trim a sliver of each end against single-pixel mask spurs.
  const trim = Math.min(Math.floor(sorted.length * 0.01), 3);
  return { low: sorted[trim], high: sorted[sorted.length - 1 - trim], across };
}

/**
 * Measure a foot whose heel touches the wall. Length is the distance from the
 * wall line to the toe tip along the wall normal; width is the robust
 * cross-section in the 32-82% region, perpendicular to that normal. Parts of
 * the outline behind 30% of the length (heel, leg overlap) never affect the
 * result.
 */
export function measureFootAgainstWall(
  imagePoints: Point[],
  homography: HomographyTransform,
  wall: WallReference,
  camera: CameraCenter | null
): FootContourResult {
  if (imagePoints.length < 12) return emptyResult();
  const inverse = invertHomography(homography);
  if (!inverse) return emptyResult();
  const [wallA, wallB] = wall.planeLine;
  const along = (() => {
    const length = distance(wallA, wallB);
    return { x: (wallB.x - wallA.x) / length, y: (wallB.y - wallA.y) / length };
  })();
  const normal = wall.planeNormal;

  const projected: ProjectedPoint[] = [];
  for (const image of imagePoints) {
    const plane = transformPoint(homography, image);
    if (!plane) return emptyResult();
    const relativeX = plane.x - wallA.x;
    const relativeY = plane.y - wallA.y;
    projected.push({
      image,
      plane,
      major: relativeX * normal.x + relativeY * normal.y,
      minor: relativeX * along.x + relativeY * along.y,
    });
  }

  const byDistance = [...projected].sort((first, second) => second.major - first.major);
  const trim = byDistance.length >= 100 ? Math.floor(byDistance.length * 0.005) : 0;
  const toe = byDistance[trim];
  const rawLength = toe.major;
  if (!(rawLength >= 100 && rawLength <= 400)) return emptyResult();

  const toePlane = removeParallax(toe.plane, camera, TOE_TIP_EDGE_HEIGHT_MM);
  const length = (toePlane.x - wallA.x) * normal.x + (toePlane.y - wallA.y) * normal.y;
  const toeAlong = (toePlane.x - wallA.x) * along.x + (toePlane.y - wallA.y) * along.y;
  const heelPlane = { x: wallA.x + along.x * toeAlong, y: wallA.y + along.y * toeAlong };

  const binCount = 36;
  const slices = buildWidthSlices(projected, 0, rawLength, binCount);
  const candidateSlices = slices.filter(
    (slice) => slice.normalizedPosition >= 0.32 && slice.normalizedPosition <= 0.82
  );
  if (candidateSlices.length < 8) return emptyResult();
  const candidateWidths = candidateSlices.map((slice) => slice.width);
  const representativeWidth = percentile(candidateWidths, 0.75);
  const selectedSlice = candidateSlices.reduce((best, slice) =>
    Math.abs(slice.width - representativeWidth) < Math.abs(best.width - representativeWidth)
      ? slice
      : best
  );
  // Width as a ruler takes it: the widest extent across the ball, square
  // to the foot's own axis. The big-toe and little-toe joints bulge at
  // different points along the foot, so no single cross-section reaches
  // both; one slice read 6-8 mm short of the ruler on real feet.
  const ball = ballWidthPoints(projected, slices, rawLength);
  const widthPlane = ball
    ? (() => {
        const across = {
          x: normal.x * ball.across.major + along.x * ball.across.minor,
          y: normal.y * ball.across.major + along.y * ball.across.minor,
        };
        // low is on the -across side, high on the +across side.
        return [
          { point: ball.low.plane, outward: { x: -across.x, y: -across.y } },
          { point: ball.high.plane, outward: across },
        ].map(({ point, outward }) => removeParallax(point, camera, ballEdgeHeight(point, outward, camera)));
      })()
    : [selectedSlice.minimumMinor, selectedSlice.maximumMinor].map((minor) =>
        removeParallax(
          {
            x: wallA.x + normal.x * selectedSlice.centerMajor + along.x * minor,
            y: wallA.y + normal.y * selectedSlice.centerMajor + along.y * minor,
          },
          camera,
          BALL_EDGE_HEIGHT_MM
        )
      );
  // Plane direction of the width: across.major along the wall normal plus
  // across.minor along the wall.
  const acrossPlane = ball
    ? {
        x: normal.x * ball.across.major + along.x * ball.across.minor,
        y: normal.y * ball.across.major + along.y * ball.across.minor,
      }
    : null;
  if (acrossPlane) {
    // The two bulges sit at different points along the foot. Downstream the
    // width is the distance between widestPoints, so put both on one line
    // square to the axis (through their midpoint): otherwise the staggered,
    // diagonal span reads 5-15 mm wider than a ruler on real frames.
    const mid = { x: (widthPlane[0].x + widthPlane[1].x) / 2, y: (widthPlane[0].y + widthPlane[1].y) / 2 };
    for (let index = 0; index < 2; index++) {
      const offset = (widthPlane[index].x - mid.x) * acrossPlane.x + (widthPlane[index].y - mid.y) * acrossPlane.y;
      widthPlane[index] = { x: mid.x + acrossPlane.x * offset, y: mid.y + acrossPlane.y * offset };
    }
  }
  const width = distance(widthPlane[0], widthPlane[1]);
  if (width / length < 0.16 || width / length > 0.62) return emptyResult();

  const toImage = (plane: Point) => transformPoint(inverse, plane);
  const heelImage = toImage(heelPlane);
  const toeImage = toImage(toePlane);
  const widthFirst = toImage(widthPlane[0]);
  const widthSecond = toImage(widthPlane[1]);
  if (!heelImage || !toeImage || !widthFirst || !widthSecond) return emptyResult();

  const medianWidth = median(candidateWidths);
  const medianAbsoluteDeviation = median(candidateWidths.map((value) => Math.abs(value - medianWidth)));
  const profileConsistency = medianWidth > 0
    ? clamp01(1 - medianAbsoluteDeviation / (medianWidth * 0.28))
    : 0;
  const sliceCoverage = clamp01(candidateSlices.length / 18);
  const geometryConfidence = clamp01(profileConsistency * 0.72 + sliceCoverage * 0.28);

  const signature: number[] = [];
  for (let segment = 0; segment < 10; segment++) {
    const values = slices
      .filter((slice) => slice.normalizedPosition >= segment / 10 && slice.normalizedPosition < (segment + 1) / 10)
      .map((slice) => slice.width / rawLength);
    signature.push(values.length > 0 ? median(values) : 0);
  }

  const sampleStep = Math.max(1, Math.ceil(imagePoints.length / 500));
  return {
    detected: true,
    lengthPx: distance(heelImage, toeImage),
    widthPx: distance(widthFirst, widthSecond),
    contourPoints: imagePoints.filter((_, index) => index % sampleStep === 0),
    heelPoint: heelImage,
    toePoint: toeImage,
    widestPoints: [widthFirst, widthSecond],
    geometryConfidence,
    shapeSignature: signature,
    measuredRegionPoints: projected
      .filter((point, index) => point.major >= rawLength * 0.3 && index % sampleStep === 0)
      .map((point) => point.image),
  };
}


// ─── Points marked by hand on a still (photo mode) ─────────────────────────

/** Millimetres from the wall (major) and along it (minor). */
function inWallFrame(plane: Point, wall: WallReference): { major: number; minor: number } {
  const [wallA, wallB] = wall.planeLine;
  const length = distance(wallA, wallB);
  const x = plane.x - wallA.x;
  const y = plane.y - wallA.y;
  return {
    major: x * wall.planeNormal.x + y * wall.planeNormal.y,
    minor: (x * (wallB.x - wallA.x) + y * (wallB.y - wallA.y)) / length,
  };
}

/** Both ends of a foot and the way it points, in the wall frame (mm from the card's edge, mm along it). */
export interface FootLine {
  /** How far the foot is turned from square to the card's edge, toward growing `minor`. */
  turnRad: number;
  toe: { major: number; minor: number };
  /** Middle of the heel along the card's edge. */
  heelMinor: number;
}

/**
 * The foot's own long axis runs a little to the little-toe side of the
 * direction the steps in footLine() find. 0 to 4 degrees fit about equally.
 */
const AXIS_OUTWARD_RAD = (2 * Math.PI) / 180;

/**
 * The way the foot points and its toe tip along that line, from the outline.
 * People rarely place a foot square to the card: 20 scans of one foot pair
 * (2026-12-31) were turned by up to 8 degrees, and a ruler follows the foot, not
 * the card. The direction is the mean of two that err differently: the centre
 * line of the mid-foot, and the one that makes the front half narrowest.
 */
export function footLine(
  points: Point[],
  homography: HomographyTransform,
  wall: WallReference,
  camera: CameraCenter | null,
  /** From visibleHeel(); null puts the heel on the foot's centre line. */
  heelMinor: number | null
): (FootLine & { toeImage: Point }) | null {
  const outline: { major: number; minor: number }[] = [];
  for (const point of points) {
    const plane = transformPoint(homography, point);
    if (!plane) return null;
    outline.push(inWallFrame(plane, wall));
  }
  const end = Math.max(...outline.map(({ major }) => major));
  if (!(end >= 100)) return null;

  // Centre line: middles of the cross-sections between 35% and 85%.
  const bins = 36;
  const middles: { major: number; minor: number }[] = [];
  for (let bin = Math.ceil(0.35 * bins - 0.5); (bin + 0.5) / bins <= 0.85; bin++) {
    const slice = outline.filter(({ major }) => major >= (end * bin) / bins && major < (end * (bin + 1)) / bins);
    if (slice.length < 2) continue;
    const minors = slice.map(({ minor }) => minor);
    middles.push({ major: (end * (bin + 0.5)) / bins, minor: (Math.min(...minors) + Math.max(...minors)) / 2 });
  }
  if (middles.length < 8) return null;
  const meanMajor = middles.reduce((sum, { major }) => sum + major, 0) / middles.length;
  const meanMinor = middles.reduce((sum, { minor }) => sum + minor, 0) / middles.length;
  const slope =
    middles.reduce((sum, { major, minor }) => sum + (major - meanMajor) * (minor - meanMinor), 0) /
    middles.reduce((sum, { major }) => sum + (major - meanMajor) ** 2, 0);

  // Narrowest view of the front half.
  const front = outline.filter(({ major }) => major > 0.45 * end);
  let narrowest = Infinity;
  let narrowRad = 0;
  for (let degrees = -25; degrees <= 25; degrees += 0.5) {
    const turn = (degrees * Math.PI) / 180;
    const offsets = front.map(({ major, minor }) => minor * Math.cos(turn) - major * Math.sin(turn));
    const width = Math.max(...offsets) - Math.min(...offsets);
    if (width < narrowest) {
      narrowest = width;
      narrowRad = turn;
    }
  }

  // The card lies beside the big toe, at 0..its length along the edge.
  const middle = outline.reduce((sum, { minor }) => sum + minor, 0) / outline.length;
  const towardCard = middle < distance(wall.planeLine[0], wall.planeLine[1]) / 2 ? 1 : -1;
  const turnRad = (Math.atan(slope) + narrowRad) / 2 - towardCard * AXIS_OUTWARD_RAD;

  let toe: FootLine['toe'] | null = null;
  let toeImage = points[0];
  let furthest = -Infinity;
  points.forEach((image) => {
    const position = toePositionMm(image, homography, wall, camera);
    if (!position) return;
    const along = position.major * Math.cos(turnRad) + position.minor * Math.sin(turnRad);
    if (along > furthest) {
      furthest = along;
      toe = position;
      toeImage = image;
    }
  });
  if (!toe) return null;
  return {
    turnRad,
    toe,
    toeImage,
    heelMinor: heelMinor ?? meanMinor - slope * (meanMajor - HEEL_RADIUS_MM),
  };
}

/** Where a toe edge seen in the picture really is, in the wall frame. */
export function toePositionMm(
  toe: Point,
  homography: HomographyTransform,
  wall: WallReference,
  camera: CameraCenter | null
): { major: number; minor: number } | null {
  const plane = transformPoint(homography, toe);
  return plane && inWallFrame(removeParallax(plane, camera, TOE_TIP_EDGE_HEIGHT_MM), wall);
}

/** A picture point beside the toe, square to the foot's own line: the direction to draw the toe line in. */
export function besideToe(toe: Point, homography: HomographyTransform, wall: WallReference, turnRad: number): Point | null {
  const inverse = invertHomography(homography);
  const plane = transformPoint(homography, toe);
  if (!inverse || !plane) return null;
  const [wallA, wallB] = wall.planeLine;
  const length = distance(wallA, wallB);
  const major = -Math.sin(turnRad) * 50;
  const minor = Math.cos(turnRad) * 50;
  return transformPoint(inverse, {
    x: plane.x + wall.planeNormal.x * major + ((wallB.x - wallA.x) / length) * minor,
    y: plane.y + wall.planeNormal.y * major + ((wallB.y - wallA.y) / length) * minor,
  });
}

/** Heel to toe along the foot's own line, for a round heel ending `heelMm` from the card's edge. */
export function lengthAlongFoot(line: FootLine, heelMm: number): number {
  const centre = { major: heelMm + HEEL_RADIUS_MM, minor: line.heelMinor };
  return (
    (line.toe.major - centre.major) * Math.cos(line.turnRad) +
    (line.toe.minor - centre.minor) * Math.sin(line.turnRad) +
    HEEL_RADIUS_MM
  );
}

/**
 * The back of the heel bulges out above the floor, so in the picture it ends
 * past the point it really reaches. Fitted with the arc below on 37 real
 * frames with the heel at a wall and 7 without one (2026-12-25, one person):
 * scatter 3.6 mm (1 sigma), every frame without a wall within 6 mm.
 */
export const HEEL_EDGE_HEIGHT_MM = 20;
/** Radius of the back of the heel; 28 to 45 mm fit about equally well. */
const HEEL_RADIUS_MM = 36;
/** The part of the heel's curve that is used: this far turned from the foot's side. */
const HEEL_ARC_DEG = [25, 70];
/** Only from here on it is surely the heel and not the side of the foot. */
const HEEL_CURVE_DEG = 35;

/** Where a heel edge seen in the picture really ends, mm from the card's wall-side edge. */
export function heelPositionMm(
  heel: Point,
  homography: HomographyTransform,
  wall: WallReference,
  camera: CameraCenter | null
): number | null {
  const plane = transformPoint(homography, heel);
  return plane && inWallFrame(removeParallax(plane, camera, HEEL_EDGE_HEIGHT_MM), wall).major;
}

/** The reverse: the picture point where a heel ending `heelMm` from the card edge shows its end, in line with `near`. */
export function heelImagePoint(
  heelMm: number,
  near: Point,
  homography: HomographyTransform,
  wall: WallReference,
  camera: CameraCenter | null
): Point | null {
  const inverse = invertHomography(homography);
  const plane = transformPoint(homography, near);
  if (!inverse || !plane) return null;
  const offset = heelMm - inWallFrame(plane, wall).major;
  const x = plane.x + wall.planeNormal.x * offset;
  const y = plane.y + wall.planeNormal.y * offset;
  if (!camera || camera.height <= HEEL_EDGE_HEIGHT_MM * 2) return transformPoint(inverse, { x, y });
  const stretch = camera.height / (camera.height - HEEL_EDGE_HEIGHT_MM);
  return transformPoint(inverse, { x: camera.x + (x - camera.x) * stretch, y: camera.y + (y - camera.y) * stretch });
}

/**
 * Where the outline's heel really ends, mm from the card's wall-side edge
 * (negative: past it). From above the leg hides the heel's end and the
 * outline runs on into the leg, so this follows only the side toward the
 * card, where the heel is in plain view: every point of its curve says where
 * a round heel ends, however the foot is turned. Null when no curve shows.
 *
 * `minorMm` is the middle of that round heel along the card's edge.
 * `seenMm` is how much of the foot's length the curve covers. With the calf
 * over the heel only a stub shows, or the corner where the outline was cut
 * at the ankle, and the end read from it lies centimetres short.
 * `turnedDeg` is how far round the heel the curve is followed: 0 is the side
 * of the foot, 90 its very end.
 */
export function visibleHeel(
  points: Point[],
  homography: HomographyTransform,
  wall: WallReference,
  camera: CameraCenter | null
): { endMm: number; minorMm: number; seenMm: number; turnedDeg: number } | null {
  const [wallA, wallB] = wall.planeLine;
  const cardLength = distance(wallA, wallB);
  const outline: { major: number; minor: number }[] = [];
  let middle = 0;
  for (const point of points) {
    const plane = transformPoint(homography, point);
    if (!plane) return null;
    outline.push(inWallFrame(plane, wall));
    middle += outline[outline.length - 1].minor / points.length;
  }
  // The card lies at 0..cardLength along the wall line.
  const towardCard = middle < cardLength / 2 ? 1 : -1;
  /** The outline's edge on the card's side, this far from the card's edge. */
  const side = (major: number): number | null => {
    let edge = -Infinity;
    for (let index = 0; index < outline.length; index++) {
      const a = outline[index];
      const b = outline[(index + 1) % outline.length];
      if ((a.major <= major) === (b.major <= major)) continue;
      const minor = a.minor + ((major - a.major) / (b.major - a.major)) * (b.minor - a.minor);
      edge = Math.max(edge, towardCard * minor);
    }
    return edge === -Infinity ? null : edge;
  };
  // Start at the widest point of the heel and walk toward the wall.
  let widest = -Infinity;
  let start = 0;
  for (let major = -5; major <= 55; major++) {
    const edge = side(major);
    if (edge !== null && edge > widest) {
      widest = edge;
      start = major;
    }
  }
  const along = { x: (wallB.x - wallA.x) / cardLength, y: (wallB.y - wallA.y) / cardLength };
  const [from, to, curve] = [...HEEL_ARC_DEG, HEEL_CURVE_DEG].map((degrees) => (degrees * Math.PI) / 180);
  const centres: { major: number; minor: number }[] = [];
  let seenMm = 0;
  let furthest = 0;
  for (let major = start + 10; major >= -55; major--) {
    const ahead = side(major + 3);
    const behind = side(major - 3);
    if (ahead === null || behind === null) break;
    const turned = Math.atan2(ahead - behind, 6);
    // The curve straightens out again where the leg begins.
    if (seenMm > 0 && turned < curve) break;
    if (turned >= curve && turned <= to) seenMm++;
    const edge = side(major);
    if (turned < from || turned > to || edge === null) continue;
    furthest = Math.max(furthest, turned);
    const plane = {
      x: wallA.x + along.x * towardCard * edge + wall.planeNormal.x * major,
      y: wallA.y + along.y * towardCard * edge + wall.planeNormal.y * major,
    };
    const seen = inWallFrame(removeParallax(plane, camera, HEEL_EDGE_HEIGHT_MM), wall);
    centres.push({
      major: seen.major + HEEL_RADIUS_MM * Math.sin(turned),
      minor: seen.minor - towardCard * HEEL_RADIUS_MM * Math.cos(turned),
    });
  }
  if (seenMm < 3) return null;
  return {
    endMm: median(centres.map(({ major }) => major)) - HEEL_RADIUS_MM,
    minorMm: median(centres.map(({ minor }) => minor)),
    seenMm,
    turnedDeg: (furthest * 180) / Math.PI,
  };
}

/** Foot width between two side edges marked in the picture, measured along the wall. */
export function markedWidthMm(
  sides: [Point, Point],
  homography: HomographyTransform,
  wall: WallReference,
  camera: CameraCenter | null
): number | null {
  const planes = sides.map((side) => transformPoint(homography, side));
  const [first, second] = planes;
  if (!first || !second) return null;
  const [wallA, wallB] = wall.planeLine;
  const length = distance(wallA, wallB);
  const along = { x: (wallB.x - wallA.x) / length, y: (wallB.y - wallA.y) / length };
  const sign = inWallFrame(second, wall).minor >= inWallFrame(first, wall).minor ? 1 : -1;
  const minors = [
    { point: first, outward: { x: -along.x * sign, y: -along.y * sign } },
    { point: second, outward: { x: along.x * sign, y: along.y * sign } },
  ].map(({ point, outward }) =>
    inWallFrame(removeParallax(point, camera, ballEdgeHeight(point, outward, camera)), wall).minor
  );
  const width = Math.abs(minors[1] - minors[0]);
  return width > 0 ? width : null;
}
