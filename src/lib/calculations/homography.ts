import { CARD_HEIGHT_MM, CARD_WIDTH_MM } from '@/constants';
import type { HomographyTransform, Point } from '@/types';

const MATRIX_SIZE = 8;
const EPSILON = 1e-9;

function polygonArea(points: Point[]): number {
  let twiceArea = 0;
  for (let index = 0; index < points.length; index++) {
    const next = points[(index + 1) % points.length];
    twiceArea += points[index].x * next.y - next.x * points[index].y;
  }
  return Math.abs(twiceArea) / 2;
}

function distance(first: Point, second: Point): number {
  return Math.hypot(second.x - first.x, second.y - first.y);
}

/** Solve an 8x8 system with partial pivoting. */
function solveLinearSystem(coefficients: number[][], values: number[]): number[] | null {
  const augmented = coefficients.map((row, index) => [...row, values[index]]);

  for (let column = 0; column < MATRIX_SIZE; column++) {
    let pivotRow = column;
    for (let row = column + 1; row < MATRIX_SIZE; row++) {
      if (Math.abs(augmented[row][column]) > Math.abs(augmented[pivotRow][column])) {
        pivotRow = row;
      }
    }

    const pivot = augmented[pivotRow][column];
    if (!Number.isFinite(pivot) || Math.abs(pivot) < EPSILON) return null;
    [augmented[column], augmented[pivotRow]] = [augmented[pivotRow], augmented[column]];

    for (let valueIndex = column; valueIndex <= MATRIX_SIZE; valueIndex++) {
      augmented[column][valueIndex] /= pivot;
    }

    for (let row = 0; row < MATRIX_SIZE; row++) {
      if (row === column) continue;
      const factor = augmented[row][column];
      if (Math.abs(factor) < EPSILON) continue;
      for (let valueIndex = column; valueIndex <= MATRIX_SIZE; valueIndex++) {
        augmented[row][valueIndex] -= factor * augmented[column][valueIndex];
      }
    }
  }

  const solution = augmented.map((row) => row[MATRIX_SIZE]);
  return solution.every(Number.isFinite) ? solution : null;
}

function targetRectangle(corners: Point[]): {
  points: Point[];
  orientation: HomographyTransform['cardOrientation'];
  widthMm: number;
  heightMm: number;
} {
  const horizontalLength = (distance(corners[0], corners[1]) + distance(corners[3], corners[2])) / 2;
  const verticalLength = (distance(corners[0], corners[3]) + distance(corners[1], corners[2])) / 2;
  const landscape = horizontalLength >= verticalLength;
  const widthMm = landscape ? CARD_WIDTH_MM : CARD_HEIGHT_MM;
  const heightMm = landscape ? CARD_HEIGHT_MM : CARD_WIDTH_MM;
  return {
    orientation: landscape ? 'landscape' : 'portrait',
    widthMm,
    heightMm,
    points: [
      { x: 0, y: 0 },
      { x: widthMm, y: 0 },
      { x: widthMm, y: heightMm },
      { x: 0, y: heightMm },
    ],
  };
}

/** Apply an image-to-plane homography. Returns null near the projective horizon. */
export function transformPoint(
  transform: HomographyTransform,
  point: Point
): Point | null {
  const [h11, h12, h13, h21, h22, h23, h31, h32, h33] = transform.matrix;
  const denominator = h31 * point.x + h32 * point.y + h33;
  if (!Number.isFinite(denominator) || Math.abs(denominator) < EPSILON) return null;
  const x = (h11 * point.x + h12 * point.y + h13) / denominator;
  const y = (h21 * point.x + h22 * point.y + h23) / denominator;
  return Number.isFinite(x) && Number.isFinite(y) ? { x, y } : null;
}

/**
 * Build an image-pixel to millimetre transform from ordered card corners.
 * Corners must be TL, TR, BR, BL. Long/short physical axes are selected for
 * both landscape and portrait cards; rotation of the output plane does not
 * affect Euclidean distances.
 */
export function createCardHomography(corners: Point[] | null): HomographyTransform | null {
  if (
    !corners ||
    corners.length !== 4 ||
    corners.some((point) => !Number.isFinite(point.x) || !Number.isFinite(point.y)) ||
    polygonArea(corners) < 16 ||
    corners.some((point, index) => distance(point, corners[(index + 1) % 4]) < 2)
  ) {
    return null;
  }

  const target = targetRectangle(corners);
  const coefficients: number[][] = [];
  const values: number[] = [];
  for (let index = 0; index < 4; index++) {
    const { x, y } = corners[index];
    const { x: u, y: v } = target.points[index];
    coefficients.push([x, y, 1, 0, 0, 0, -u * x, -u * y]);
    values.push(u);
    coefficients.push([0, 0, 0, x, y, 1, -v * x, -v * y]);
    values.push(v);
  }

  const solution = solveLinearSystem(coefficients, values);
  if (!solution) return null;
  const matrix: HomographyTransform['matrix'] = [
    solution[0], solution[1], solution[2],
    solution[3], solution[4], solution[5],
    solution[6], solution[7], 1,
  ];
  const provisional: HomographyTransform = {
    matrix,
    cardOrientation: target.orientation,
    destinationWidthMm: target.widthMm,
    destinationHeightMm: target.heightMm,
    reprojectionErrorMm: Number.POSITIVE_INFINITY,
  };

  let squaredError = 0;
  for (let index = 0; index < 4; index++) {
    const projected = transformPoint(provisional, corners[index]);
    if (!projected) return null;
    const error = distance(projected, target.points[index]);
    squaredError += error * error;
  }
  const reprojectionErrorMm = Math.sqrt(squaredError / 4);
  if (!Number.isFinite(reprojectionErrorMm) || reprojectionErrorMm > 0.1) return null;

  return { ...provisional, reprojectionErrorMm };
}

export function distanceOnPlaneMm(
  transform: HomographyTransform,
  first: Point,
  second: Point
): number | null {
  const transformedFirst = transformPoint(transform, first);
  const transformedSecond = transformPoint(transform, second);
  if (!transformedFirst || !transformedSecond) return null;
  const value = distance(transformedFirst, transformedSecond);
  return Number.isFinite(value) && value > 0 ? value : null;
}

export function invertHomography(
  transform: HomographyTransform
): HomographyTransform | null {
  const [a, b, c, d, e, f, g, h, i] = transform.matrix;
  const cofactor00 = e * i - f * h;
  const cofactor01 = c * h - b * i;
  const cofactor02 = b * f - c * e;
  const cofactor10 = f * g - d * i;
  const cofactor11 = a * i - c * g;
  const cofactor12 = c * d - a * f;
  const cofactor20 = d * h - e * g;
  const cofactor21 = b * g - a * h;
  const cofactor22 = a * e - b * d;
  const determinant = a * cofactor00 + b * cofactor10 + c * cofactor20;
  if (!Number.isFinite(determinant) || Math.abs(determinant) < EPSILON) return null;
  const inverse = [
    cofactor00, cofactor01, cofactor02,
    cofactor10, cofactor11, cofactor12,
    cofactor20, cofactor21, cofactor22,
  ].map((value) => value / determinant) as HomographyTransform['matrix'];
  return { ...transform, matrix: inverse };
}

export function cardPlaneCenter(transform: HomographyTransform): Point {
  return {
    x: transform.destinationWidthMm / 2,
    y: transform.destinationHeightMm / 2,
  };
}

// ─── Camera-constrained card homography ────────────────────────────────────

type Vector3 = [number, number, number];

function cross(a: Vector3, b: Vector3): Vector3 {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

function normalize3(v: Vector3): Vector3 {
  const length = Math.hypot(v[0], v[1], v[2]);
  return [v[0] / length, v[1] / length, v[2] / length];
}

/** Rotation matrix (rows) from a rotation vector (Rodrigues). */
function rodrigues(w: Vector3): number[][] {
  const angle = Math.hypot(w[0], w[1], w[2]);
  if (angle < 1e-12) return [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  const [x, y, z] = [w[0] / angle, w[1] / angle, w[2] / angle];
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  const t = 1 - c;
  return [
    [c + x * x * t, x * y * t - z * s, x * z * t + y * s],
    [y * x * t + z * s, c + y * y * t, y * z * t - x * s],
    [z * x * t - y * s, z * y * t + x * s, c + z * z * t],
  ];
}

function multiply3(a: number[][], b: number[][]): number[][] {
  return a.map((row) => [0, 1, 2].map((column) => row[0] * b[0][column] + row[1] * b[1][column] + row[2] * b[2][column]));
}

function solveSmall(matrix: number[][], vector: number[]): number[] | null {
  const size = vector.length;
  const augmented = matrix.map((row, index) => [...row, vector[index]]);
  for (let column = 0; column < size; column++) {
    let pivotRow = column;
    for (let row = column + 1; row < size; row++) {
      if (Math.abs(augmented[row][column]) > Math.abs(augmented[pivotRow][column])) pivotRow = row;
    }
    if (Math.abs(augmented[pivotRow][column]) < 1e-15) return null;
    [augmented[column], augmented[pivotRow]] = [augmented[pivotRow], augmented[column]];
    for (let row = 0; row < size; row++) {
      if (row === column) continue;
      const factor = augmented[row][column] / augmented[column][column];
      for (let index = column; index <= size; index++) augmented[row][index] -= factor * augmented[column][index];
    }
  }
  const solution = augmented.map((row, index) => row[size] / row[index]);
  return solution.every(Number.isFinite) ? solution : null;
}

/**
 * Re-fit the card homography as a real camera view of a flat card: a pinhole
 * camera with a nominal focal length and the principal point at the image
 * centre (6 pose parameters instead of a free 8-parameter homography).
 *
 * A free homography fits four corners exactly, so sub-pixel corner noise goes
 * straight into its perspective terms; extrapolated 250 mm from a 54 mm card
 * that is a 1% length error. The pose model cannot bend that way. Returns the
 * input unchanged when the corners do not fit the camera model (for example
 * a cropped or zoomed stream), so the result is never worse than before.
 */
export interface CameraTiltPrior {
  /** Unit vector pointing down (towards the floor) in camera coordinates:
   *  x right, y down in the image, z along the optical axis. */
  down: [number, number, number];
  /** How far (1 sigma, radians) the true floor normal may be from `down`. */
  sigmaRad: number;
}

/** Expected sub-pixel corner noise (1 sigma) that weighs a tilt prior. */
const CORNER_SIGMA_PX = 0.7;

/** Filled by the camera fit: corner RMS (px) of the best pinhole pose. */
export interface CameraFitReport {
  rmsPx?: number;
  /** RMS over corners and tilt prior together (px): how plausible the pose is. */
  costPx?: number;
}

export function refineCardHomographyWithCamera(
  transform: HomographyTransform,
  corners: Point[],
  frameWidth: number,
  frameHeight: number,
  focalPx: number,
  maxRmsPx = 1.2,
  tiltPrior: CameraTiltPrior | null = null,
  fit?: CameraFitReport
): HomographyTransform {
  const inverse = invertHomography(transform);
  if (!inverse || corners.length !== 4 || !(focalPx > 0)) return transform;
  const plane = targetRectangle(corners).points;
  const cx = frameWidth / 2 - 0.5;
  const cy = frameHeight / 2 - 0.5;

  // Initial pose from the free homography (plane -> image = inverse).
  const [g11, g12, g13, g21, g22, g23, g31, g32, g33] = inverse.matrix;
  const column = (a: number, b: number, c: number): Vector3 => [(a - cx * c) / focalPx, (b - cy * c) / focalPx, c];
  const m1 = column(g11, g21, g31);
  const m2 = column(g12, g22, g32);
  const m3 = column(g13, g23, g33);
  let scale = 2 / (Math.hypot(...m1) + Math.hypot(...m2));
  if (!Number.isFinite(scale)) return transform;
  if (m3[2] * scale < 0) scale = -scale;
  const a1 = normalize3(m1.map((value) => value * scale) as Vector3);
  const a2raw = m2.map((value) => value * scale) as Vector3;
  const r3 = normalize3(cross(a1, a2raw));
  const r2 = cross(r3, a1);
  // Rotation with columns r1, r2, r3.
  const base = [0, 1, 2].map((row) => [a1[row], r2[row], r3[row]]);
  let translation: Vector3 = m3.map((value) => value * scale) as Vector3;
  let rotationVector: Vector3 = [0, 0, 0];

  const priorWeight = tiltPrior && tiltPrior.sigmaRad > 0 ? CORNER_SIGMA_PX / tiltPrior.sigmaRad : 0;
  const project = (parameters: number[]): number[] => {
    const rotation = multiply3(base, rodrigues([parameters[0], parameters[1], parameters[2]]));
    const residuals: number[] = [];
    for (let index = 0; index < 4; index++) {
      const { x, y } = plane[index];
      const camera = [0, 1, 2].map(
        (row) => rotation[row][0] * x + rotation[row][1] * y + parameters[3 + row]
      );
      if (camera[2] <= 1) return [];
      residuals.push(
        (focalPx * camera[0]) / camera[2] + cx - corners[index].x,
        (focalPx * camera[1]) / camera[2] + cy - corners[index].y
      );
    }
    if (priorWeight > 0 && tiltPrior) {
      // The card's own foreshortening is a weak tilt cue (a 2 px corner
      // error reads as several degrees), and tilt is what scales a length
      // extrapolated 250 mm from the card. The floor normal from the
      // phone's gravity sensor, or the straight-down shot the app asks
      // for, is a prior the corners must outweigh.
      residuals.push(
        priorWeight * (rotation[0][2] - tiltPrior.down[0]),
        priorWeight * (rotation[1][2] - tiltPrior.down[1])
      );
    }
    return residuals;
  };

  let parameters = [...rotationVector, ...translation];
  let residuals = project(parameters);
  const residualCount = residuals.length;
  if (residualCount < 8) return transform;
  for (let iteration = 0; iteration < 20; iteration++) {
    const jacobian: number[][] = residuals.map(() => new Array(6).fill(0));
    for (let parameter = 0; parameter < 6; parameter++) {
      const step = parameter < 3 ? 1e-6 : 1e-4;
      const shifted = [...parameters];
      shifted[parameter] += step;
      const shiftedResiduals = project(shifted);
      if (shiftedResiduals.length !== residualCount) return transform;
      for (let row = 0; row < residualCount; row++) {
        jacobian[row][parameter] = (shiftedResiduals[row] - residuals[row]) / step;
      }
    }
    const normal = [0, 1, 2, 3, 4, 5].map((i) =>
      [0, 1, 2, 3, 4, 5].map((j) => jacobian.reduce((sum, row) => sum + row[i] * row[j], 0))
    );
    const gradient = [0, 1, 2, 3, 4, 5].map((i) =>
      -jacobian.reduce((sum, row, index) => sum + row[i] * residuals[index], 0)
    );
    const delta = solveSmall(normal, gradient);
    if (!delta) return transform;
    const next = parameters.map((value, index) => value + delta[index]);
    const nextResiduals = project(next);
    if (nextResiduals.length !== residualCount) break;
    const cost = residuals.reduce((sum, value) => sum + value * value, 0);
    const nextCost = nextResiduals.reduce((sum, value) => sum + value * value, 0);
    if (nextCost > cost) break;
    parameters = next;
    residuals = nextResiduals;
    if (Math.max(...delta.map(Math.abs)) < 1e-9) break;
  }
  const rms = Math.sqrt(residuals.slice(0, 8).reduce((sum, value) => sum + value * value, 0) / 4);
  if (fit) {
    fit.rmsPx = rms;
    fit.costPx = Math.sqrt(residuals.reduce((sum, value) => sum + value * value, 0) / 4);
  }
  if (!(rms <= maxRmsPx)) return transform;

  rotationVector = [parameters[0], parameters[1], parameters[2]];
  translation = [parameters[3], parameters[4], parameters[5]];
  const rotation = multiply3(base, rodrigues(rotationVector));
  // Plane -> image: K [r1 r2 t].
  const rows = [0, 1, 2].map((row) => [rotation[row][0], rotation[row][1], translation[row]]);
  const forward = [
    rows[0].map((value, index) => focalPx * value + cx * rows[2][index]),
    rows[1].map((value, index) => focalPx * value + cy * rows[2][index]),
    rows[2],
  ];
  const planeToImage: HomographyTransform = {
    ...transform,
    matrix: [...forward[0], ...forward[1], ...forward[2]] as HomographyTransform['matrix'],
  };
  const imageToPlane = invertHomography(planeToImage);
  if (!imageToPlane) return transform;
  const normalizer = imageToPlane.matrix[8];
  if (!Number.isFinite(normalizer) || Math.abs(normalizer) < EPSILON) return transform;
  let squaredError = 0;
  const refined: HomographyTransform = {
    ...transform,
    matrix: imageToPlane.matrix.map((value) => value / normalizer) as HomographyTransform['matrix'],
  };
  for (let index = 0; index < 4; index++) {
    const projected = transformPoint(refined, corners[index]);
    if (!projected) return transform;
    squaredError += distance(projected, plane[index]) ** 2;
  }
  return { ...refined, reprojectionErrorMm: Math.sqrt(squaredError / 4) };
}
