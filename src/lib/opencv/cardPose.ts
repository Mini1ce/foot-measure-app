/* eslint-disable @typescript-eslint/no-explicit-any -- OpenCV.js exposes an untyped global runtime. */
/**
 * Find a card's outline as one rigid object: an ISO ID-1 card of known size
 * seen by a camera of known focal length (6 pose parameters), aligned to the
 * image edges on all four sides at once.
 *
 * Finding each edge on its own lets one side snap to the magnetic stripe,
 * a printed frame or a grout line; a pixel or two there becomes several
 * millimetres at the toe, 250 mm away. Here a side can only move if the
 * whole card still fits, and the finished outline must have floor just
 * outside and card just inside on every side.
 */
import type { Point } from '@/types';
import type { CameraTiltPrior } from '@/lib/calculations/homography';
import { CARD_HEIGHT_MM, CARD_POSE_MIN_SCORE, CARD_WIDTH_MM } from '@/constants';

declare const cv: any;

type Vector3 = [number, number, number];
type Matrix3 = [Vector3, Vector3, Vector3];

export interface CardCamera {
  focalPx: number;
  /** Principal point in the pixels of the image being searched. */
  centerX: number;
  centerY: number;
}

export interface CardPoseFit {
  /** Clockwise on screen from the top-left, exact projection of the pose. */
  corners: Point[];
  /** Floor direction in camera axes: the tilt this pose implies. */
  down: Vector3;
  /** 0-1.7: edges found, floor outside, card inside; see CARD_POSE_MIN_SCORE. */
  score: number;
  /** Mean and weakest share of each side that lies on a real edge. */
  edgeShare: number;
  weakestSide: number;
}

/** Channels: luma, red-blue, red-green. */
interface Pixels {
  channels: Float32Array[];
  width: number;
  height: number;
}

interface Pose {
  rotation: Matrix3;
  translation: Vector3;
  /** Card size along screen-x and screen-y, mm. */
  width: number;
  height: number;
}

interface EdgeSample {
  side: number;
  /** Point on the card, mm from its centre. */
  x: number;
  y: number;
  /** Outward image normal. */
  nx: number;
  ny: number;
  /** Signed distance (px, outward) to the nearest image edge; null if none. */
  offset: number | null;
  strength: number;
}

/** Edges start here, clear of the rounded corners (radius 3.2 mm). */
const CORNER_INSET_MM = 4.5;
/** Weakest colour step (levels over 2 px) that counts as an edge. */
const MIN_EDGE_STEP = 3;
/** Where to look for a floor line in line with a side, clear of the card itself. */
const LINE_PAST_CORNER_MM = [5, 7, 9];
/** Such a line differs at least this much (levels) from the floor on both sides of it. */
const MIN_LINE_CONTRAST = 8;
const COARSE_SAMPLES = 18;
const FINE_SAMPLES = 36;
/** Finished candidates that are aligned again with every sample. */
const FINE_CANDIDATES = 6;

/** Where to start from, relative to a detected outline: depth and shifts in mm. */
const START_DEPTHS = [0, -0.03, 0.03, -0.06, 0.06, 0.12, 0.2];
const START_SHIFTS_X = [0, -2.2, 2.2];
const START_SHIFTS_Y = [0, -2.2, 2.2, -4.4];
/**
 * When nothing fits from there, two sides of the best outline are kept and the
 * others moved: a card this much wider or narrower, or shifted this far, mm.
 */
const OTHER_CARD_GROWTH_MM = 13;
const OTHER_CARD_SHIFT_MM = 9;
const OTHER_CARD_STEP_MM = 0.5;
/** The most promising of them that are aligned. */
const OTHER_CARDS = 16;

function rotationFrom(v: Vector3): Matrix3 {
  const angle = Math.hypot(...v);
  if (angle < 1e-12) return [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  const [x, y, z] = [v[0] / angle, v[1] / angle, v[2] / angle];
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  const t = 1 - c;
  return [
    [c + x * x * t, x * y * t - z * s, x * z * t + y * s],
    [y * x * t + z * s, c + y * y * t, y * z * t - x * s],
    [z * x * t - y * s, z * y * t + x * s, c + z * z * t],
  ];
}

function multiply(a: Matrix3, b: Matrix3): Matrix3 {
  return a.map((row) => [0, 1, 2].map((j) => row[0] * b[0][j] + row[1] * b[1][j] + row[2] * b[2][j])) as Matrix3;
}

/** Solve a 6x6 system in place (Gauss-Jordan with pivoting). */
function solve6(matrix: number[][], vector: number[]): number[] | null {
  const m = matrix.map((row, index) => [...row, vector[index]]);
  for (let column = 0; column < 6; column++) {
    let pivot = column;
    for (let row = column + 1; row < 6; row++) if (Math.abs(m[row][column]) > Math.abs(m[pivot][column])) pivot = row;
    if (Math.abs(m[pivot][column]) < 1e-14) return null;
    [m[column], m[pivot]] = [m[pivot], m[column]];
    for (let row = 0; row < 6; row++) {
      if (row === column) continue;
      const factor = m[row][column] / m[column][column];
      for (let k = column; k <= 6; k++) m[row][k] -= factor * m[column][k];
    }
  }
  const solution = m.map((row, index) => row[6] / row[index]);
  return solution.every(Number.isFinite) ? solution : null;
}

function project(pose: Pose, camera: CardCamera, x: number, y: number): Point {
  const { rotation: r, translation: t } = pose;
  const depth = r[2][0] * x + r[2][1] * y + t[2];
  return {
    x: (camera.focalPx * (r[0][0] * x + r[0][1] * y + t[0])) / depth + camera.centerX,
    y: (camera.focalPx * (r[1][0] * x + r[1][1] * y + t[1])) / depth + camera.centerY,
  };
}

/** Card corners in mm, clockwise on screen from the top-left. */
function cardCorners(pose: Pose): Array<[number, number]> {
  const x = pose.width / 2;
  const y = pose.height / 2;
  return [[-x, -y], [x, -y], [x, y], [-x, y]];
}

function projectCorners(pose: Pose, camera: CardCamera): Point[] {
  return cardCorners(pose).map(([x, y]) => project(pose, camera, x, y));
}

/** Facing the camera squarely, at the depth and turn a rough outline suggests. */
function startingPose(outline: Point[], camera: CardCamera): Pose {
  const centre = outline.reduce((sum, p) => ({ x: sum.x + p.x / 4, y: sum.y + p.y / 4 }), { x: 0, y: 0 });
  const angle = (p: Point) => Math.atan2(p.y - centre.y, p.x - centre.x);
  const [a, b, c, d] = [...outline].sort((p, q) => angle(p) - angle(q));
  const length = (p: Point, q: Point) => Math.hypot(q.x - p.x, q.y - p.y);
  const perimeter = length(a, b) + length(b, c) + length(c, d) + length(d, a);
  const across = length(a, b) + length(c, d) >= length(b, c) + length(d, a);
  const depth = (camera.focalPx * 2 * (CARD_WIDTH_MM + CARD_HEIGHT_MM)) / perimeter;
  return {
    rotation: rotationFrom([0, 0, Math.atan2(b.y - a.y + c.y - d.y, b.x - a.x + c.x - d.x)]),
    translation: [
      ((centre.x - camera.centerX) / camera.focalPx) * depth,
      ((centre.y - camera.centerY) / camera.focalPx) * depth,
      depth,
    ],
    width: across ? CARD_WIDTH_MM : CARD_HEIGHT_MM,
    height: across ? CARD_HEIGHT_MM : CARD_WIDTH_MM,
  };
}

function readPixels(image: any): Pixels {
  const blurred = new cv.Mat();
  try {
    cv.GaussianBlur(image, blurred, new cv.Size(0, 0), 1.1);
    const data = blurred.data as Uint8Array;
    const width = blurred.cols as number;
    const height = blurred.rows as number;
    const count = width * height;
    const channels = [new Float32Array(count), new Float32Array(count), new Float32Array(count)];
    for (let index = 0, at = 0; index < count; index++, at += 4) {
      const red = data[at];
      const green = data[at + 1];
      const blue = data[at + 2];
      channels[0][index] = 0.3 * red + 0.59 * green + 0.11 * blue;
      channels[1][index] = red - blue;
      channels[2][index] = red - green;
    }
    return { channels, width, height };
  } finally {
    blurred.delete();
  }
}

function sample(channel: Float32Array, width: number, x: number, y: number): number {
  const column = x | 0;
  const row = y | 0;
  const a = x - column;
  const b = y - row;
  const at = row * width + column;
  return (
    (channel[at] * (1 - a) + channel[at + 1] * a) * (1 - b) +
    (channel[at + width] * (1 - a) + channel[at + width + 1] * a) * b
  );
}

/** Image edges next to the projected outline, searched along each side's normal. */
function observeEdges(pose: Pose, pixels: Pixels, camera: CardCamera, reachPx: number, perSide: number): EdgeSample[] {
  const samples: EdgeSample[] = [];
  const corners = cardCorners(pose);
  const reach = Math.ceil(reachPx) + 2;
  const profile = new Float32Array(reach * 2 + 1);
  for (let side = 0; side < 4; side++) {
    const [ax, ay] = corners[side];
    const [bx, by] = corners[(side + 1) % 4];
    const lengthMm = side % 2 ? pose.height : pose.width;
    const a = project(pose, camera, ax, ay);
    const b = project(pose, camera, bx, by);
    const lengthPx = Math.hypot(b.x - a.x, b.y - a.y);
    const nx = (b.y - a.y) / lengthPx;
    const ny = -(b.x - a.x) / lengthPx;
    for (let index = 0; index < perSide; index++) {
      const f = (CORNER_INSET_MM + ((lengthMm - 2 * CORNER_INSET_MM) * (index + 0.5)) / perSide) / lengthMm;
      const x = ax + (bx - ax) * f;
      const y = ay + (by - ay) * f;
      const at = project(pose, camera, x, y);
      const edge: EdgeSample = { side, x, y, nx, ny, offset: null, strength: 0 };
      samples.push(edge);
      const margin = reach * 1.5 + 2;
      if (!(at.x > margin && at.y > margin && at.x < pixels.width - margin - 1 && at.y < pixels.height - margin - 1)) continue;
      for (let step = -reach; step <= reach; step++) {
        let strongest = 0;
        for (const channel of pixels.channels) {
          let change = 0;
          // Three neighbours along the side steady the profile against noise.
          for (let along = -1; along <= 1; along++) {
            const px = at.x + nx * step - ny * along * 1.2;
            const py = at.y + ny * step + nx * along * 1.2;
            change += sample(channel, pixels.width, px + nx, py + ny) - sample(channel, pixels.width, px - nx, py - ny);
          }
          strongest = Math.max(strongest, Math.abs(change) / 3);
        }
        profile[step + reach] = strongest;
      }
      for (let k = 1; k < profile.length - 1; k++) {
        const value = profile[k];
        if (value < MIN_EDGE_STEP || value < profile[k - 1] || value <= profile[k + 1]) continue;
        const curve = profile[k - 1] - 2 * value + profile[k + 1];
        const offset = k - reach + (curve ? (0.5 * (profile[k - 1] - profile[k + 1])) / curve : 0);
        if (Math.abs(offset) > reachPx) continue;
        if (edge.offset === null || Math.abs(offset) < Math.abs(edge.offset)) {
          edge.offset = offset;
          edge.strength = value;
        }
      }
    }
  }
  return samples;
}

/** One Gauss-Newton step towards the observed edges; also how far it moved (about px). */
function stepPose(
  pose: Pose, edges: EdgeSample[], reachPx: number, camera: CardCamera, prior: CameraTiltPrior, perSide: number
): { pose: Pose; moved: number } | null {
  const normal: number[][] = Array.from({ length: 6 }, () => new Array<number>(6).fill(0));
  const gradient = new Array<number>(6).fill(0);
  const add = (row: number[], residual: number, weight: number) => {
    for (let i = 0; i < 6; i++) {
      gradient[i] += weight * row[i] * residual;
      for (let j = 0; j < 6; j++) normal[i][j] += weight * row[i] * row[j];
    }
  };
  const { rotation: r, translation: t } = pose;
  let used = 0;
  for (const edge of edges) {
    if (edge.offset === null) continue;
    used++;
    const rx = r[0][0] * edge.x + r[0][1] * edge.y;
    const ry = r[1][0] * edge.x + r[1][1] * edge.y;
    const rz = r[2][0] * edge.x + r[2][1] * edge.y;
    const depth = rz + t[2];
    const gx = (camera.focalPx / depth) * edge.nx;
    const gy = (camera.focalPx / depth) * edge.ny;
    const gz = -(gx * (rx + t[0]) + gy * (ry + t[1])) / depth;
    const ratio = edge.offset / reachPx;
    // Far or faint edges count less (Tukey); the sum does not depend on
    // how many samples were taken.
    const weight = (1 - ratio * ratio) ** 2 * Math.min(1, edge.strength / 12) * (FINE_SAMPLES / perSide);
    add([gz * ry - gy * rz, gx * rz - gz * rx, gy * rx - gx * ry, gx, gy, gz], edge.offset, weight);
  }
  if (used < perSide) return null;
  const down: Vector3 = [r[0][2], r[1][2], r[2][2]];
  const priorWeight = 1 / prior.sigmaRad ** 2;
  add([0, down[2], -down[1], 0, 0, 0], prior.down[0] - down[0], priorWeight);
  add([-down[2], 0, down[0], 0, 0, 0], prior.down[1] - down[1], priorWeight);
  for (let i = 0; i < 6; i++) normal[i][i] *= 1 + 1e-9;
  const d = solve6(normal, gradient);
  if (!d) return null;
  const turn = Math.hypot(d[0], d[1], d[2]);
  const damp = turn > 0.1 ? 0.1 / turn : 1;
  return {
    pose: {
      ...pose,
      rotation: multiply(rotationFrom([d[0] * damp, d[1] * damp, d[2] * damp]), r),
      translation: [t[0] + d[3], t[1] + d[4], t[2] + d[5]],
    },
    moved: Math.max(turn * 300, Math.abs(d[3]), Math.abs(d[4]), Math.abs(d[5])),
  };
}

function alignPose(
  start: Pose, pixels: Pixels, camera: CardCamera, prior: CameraTiltPrior, perSide: number,
  schedule: Array<[reachPx: number, steps: number]>
): Pose | null {
  let pose = start;
  for (const [reachPx, steps] of schedule) {
    for (let index = 0; index < steps; index++) {
      const next = stepPose(pose, observeEdges(pose, pixels, camera, reachPx, perSide), reachPx, camera, prior, perSide);
      if (!next || !(next.pose.translation[2] > 50)) return null;
      pose = next.pose;
      if (next.moved < 0.01) break;
    }
  }
  return pose;
}

/**
 * Where a card ends next to an outline that settled just beside its edge. Seen
 * from the card outwards, a card lighter than what is beside it ends where the
 * brightness drops:
 * - shadow: the outline sits on the rise after that drop, from the card's thin
 *   shadow to the floor;
 * - rim: the outline sits on the rise before it, from the print to a light rim.
 * Steps are in levels per px of brightness.
 */
interface CardEnd {
  kind: 'rim' | 'shadow';
  /** The rim or the shadow is at most this wide, mm. */
  maxWidthMm: number;
  minDrop: number;
  minRise: number;
}
/** Rim first: a dark printed band inside a rim looks like a shadow. */
const CARD_ENDS: CardEnd[] = [
  { kind: 'rim', maxWidthMm: 2, minDrop: 1.5, minRise: 6 },
  { kind: 'shadow', maxWidthMm: 1.5, minDrop: 2.5, minRise: 1.2 },
];
/** A side is moved when this share of its samples shows its end on one line. */
const CARD_END_MIN_SHARE = 0.6;
const CARD_END_SEARCH_PX = 6;
const CARD_END_STEP_PX = 0.5;
/** The outline is on the rise, or already on the drop, within this distance. */
const CARD_END_NEAR_PX = 1.75;

/** Offsets from the outline to where the card ends, as one kind of end shows it; null for samples without it. */
function observeCardEnds(pose: Pose, pixels: Pixels, camera: CardCamera, end: CardEnd): EdgeSample[] {
  const samples = observeEdges(pose, pixels, camera, 1.5, FINE_SAMPLES);
  const luma = pixels.channels[0];
  const count = (CARD_END_SEARCH_PX * 2) / CARD_END_STEP_PX + 1;
  const profile = new Float32Array(count);
  const placeOf = (index: number) => index * CARD_END_STEP_PX - CARD_END_SEARCH_PX;
  const reach = Math.round((end.maxWidthMm * camera.focalPx) / pose.translation[2] / CARD_END_STEP_PX);
  const margin = CARD_END_SEARCH_PX * 1.5 + 4;
  for (const edge of samples) {
    edge.offset = null;
    const at = project(pose, camera, edge.x, edge.y);
    if (!(at.x > margin && at.y > margin && at.x < pixels.width - margin - 1 && at.y < pixels.height - margin - 1)) continue;
    for (let index = 0; index < count; index++) {
      const out = placeOf(index);
      let change = 0;
      for (let along = -2; along <= 2; along++) {
        const px = at.x + edge.nx * out - edge.ny * along * 1.2;
        const py = at.y + edge.ny * out + edge.nx * along * 1.2;
        change += sample(luma, pixels.width, px + edge.nx, py + edge.ny) - sample(luma, pixels.width, px - edge.nx, py - edge.ny);
      }
      profile[index] = change / 10;
    }
    for (let k = 1; k < count - 1; k++) {
      const drop = -profile[k];
      if (drop < end.minDrop || drop < -profile[k - 1] || drop <= -profile[k + 1]) continue;
      const from = end.kind === 'rim' ? Math.max(0, k - reach) : k + 1;
      const to = end.kind === 'rim' ? k - 1 : Math.min(count - 1, k + reach);
      let rise = from;
      for (let j = from + 1; j <= to; j++) if (profile[j] > profile[rise]) rise = j;
      if (rise > to || profile[rise] < end.minRise) continue;
      const curve = profile[k - 1] - 2 * profile[k] + profile[k + 1];
      const offset = placeOf(k + (curve ? (0.5 * (profile[k - 1] - profile[k + 1])) / curve : 0));
      if (Math.min(Math.abs(placeOf(rise)), Math.abs(offset)) > CARD_END_NEAR_PX) continue;
      // The outermost one: a drop further in belongs to the print.
      edge.offset = offset;
      edge.strength = drop;
    }
  }
  return samples;
}

/** Per side, the share of samples that agree on where the card ends. */
function cardEndShares(edges: EdgeSample[]): number[] {
  return [0, 1, 2, 3].map((side) => {
    const offsets = edges.flatMap((edge) => (edge.side === side && edge.offset !== null ? [edge.offset] : [])).sort((a, b) => a - b);
    const middle = offsets[offsets.length >> 1];
    return offsets.filter((offset) => Math.abs(offset - middle) <= CARD_END_NEAR_PX).length / FINE_SAMPLES;
  });
}

/** Move a finished outline onto the card's own edge, all four sides as one rigid card. */
function settleOnCard(start: Pose, pixels: Pixels, camera: CardCamera, prior: CameraTiltPrior): Pose {
  const shares = CARD_ENDS.map((end) => cardEndShares(observeCardEnds(start, pixels, camera, end)));
  const kinds = [0, 1, 2, 3].map((side) => shares.findIndex((share) => share[side] >= CARD_END_MIN_SHARE));
  if (kinds.every((kind) => kind < 0)) return start;
  let pose = start;
  for (let index = 0; index < 8; index++) {
    const plain = observeEdges(pose, pixels, camera, 3, FINE_SAMPLES);
    const ends = CARD_ENDS.map((end, kind) => (kinds.includes(kind) ? observeCardEnds(pose, pixels, camera, end) : plain));
    const edges = plain.map((edge, at) => (kinds[edge.side] < 0 ? edge : ends[kinds[edge.side]][at]));
    const next = stepPose(pose, edges, CARD_END_SEARCH_PX, camera, prior, FINE_SAMPLES);
    if (!next || !(next.pose.translation[2] > 50)) return start;
    pose = next.pose;
    if (next.moved < 0.01) break;
  }
  return pose;
}

type Colour = [number, number, number];

function colourGap(a: Colour, b: Colour): number {
  return Math.hypot(a[0] - b[0], 0.7 * (a[1] - b[1]), 0.7 * (a[2] - b[2]));
}

function medianColour(colours: Colour[]): Colour | null {
  if (colours.length === 0) return null;
  return [0, 1, 2].map((channel) => {
    const values = colours.map((colour) => colour[channel]).sort((a, b) => a - b);
    return values[values.length >> 1];
  }) as Colour;
}

/**
 * How well each side separates card from floor, 0-1. An outline on printed
 * artwork has card, not floor, just outside; one on a grout line has floor
 * just inside. A line that runs on past both of the card's corners is grout:
 * the card may lie against it, but the outline must not take it in.
 */
function sideQuality(corners: Point[], cardWidthMm: number, cardHeightMm: number, pixels: Pixels): number[] {
  const count = 30;
  const pxPerMm = Math.hypot(corners[1].x - corners[0].x, corners[1].y - corners[0].y) / cardWidthMm;
  const colourAt = (x: number, y: number): Colour | null => (
    x < 1 || y < 1 || x > pixels.width - 3 || y > pixels.height - 3
      ? null
      : pixels.channels.map((channel) => sample(channel, pixels.width, x, y)) as Colour
  );
  /** Whether a thin floor line runs along a side, `mm` out from it, seen past both corners. */
  const floorLineAt = (side: number, mm: number): boolean => {
    const a = corners[side];
    const b = corners[(side + 1) % 4];
    const lengthMm = side % 2 ? cardHeightMm : cardWidthMm;
    const alongX = (b.x - a.x) / lengthMm;
    const alongY = (b.y - a.y) / lengthMm;
    const beyond = (end: number, out: number): Colour | null => medianColour(
      LINE_PAST_CORNER_MM.map((past) => {
        const along = end === 0 ? -past : lengthMm + past;
        return colourAt(a.x + alongX * along + alongY * out, a.y + alongY * along - alongX * out);
      }).filter((colour): colour is Colour => colour !== null)
    );
    return [0, 1].every((end) => {
      const line = beyond(end, mm);
      const floors = [beyond(end, mm * 6), beyond(end, -mm * 4)];
      return line !== null && floors.every((floor) => floor !== null && colourGap(line, floor) >= MIN_LINE_CONTRAST);
    });
  };
  const midY = (side: number) => (corners[side].y + corners[(side + 1) % 4].y) / 2;
  const wallSide = [0, 1, 2, 3].reduce((best, side) => (midY(side) > midY(best) ? side : best), 0);
  const rows = [0, 1, 2, 3].map((side) => {
    const a = corners[side];
    const b = corners[(side + 1) % 4];
    const length = Math.hypot(b.x - a.x, b.y - a.y);
    const nx = (b.y - a.y) / length;
    const ny = -(b.x - a.x) / length;
    const lengthMm = side % 2 ? cardHeightMm : cardWidthMm;
    return Array.from({ length: count }, (_, index) => {
      const f = (CORNER_INSET_MM + ((lengthMm - 2 * CORNER_INSET_MM) * (index + 0.5)) / count) / lengthMm;
      const at = (mm: number) =>
        colourAt(a.x + (b.x - a.x) * f + nx * mm * pxPerMm, a.y + (b.y - a.y) * f + ny * mm * pxPerMm);
      return {
        outside: at(1),
        justOutside: at(0.45),
        justInside: at(-0.45),
        inside: [at(-1), at(-2.5), at(-4)],
        strip: at(-2),
        floor: medianColour([at(3), at(4.5), at(6)].filter((colour): colour is Colour => colour !== null)),
      };
    });
  });
  // Beyond the wall side is the wall, so its floor colour is the floor
  // beside the card's two corners there.
  const beside = (row: (typeof rows)[number]) =>
    medianColour(row.map((entry) => entry.floor).filter((colour): colour is Colour => colour !== null));
  const before = beside(rows[(wallSide + 3) % 4].slice(-8));
  const after = beside(rows[(wallSide + 1) % 4].slice(0, 8));
  const wallFloor = (index: number): Colour | null => {
    if (!before || !after) return before ?? after;
    const t = (index + 0.5) / count;
    return before.map((value, channel) => value * (1 - t) + after[channel] * t) as Colour;
  };
  // Floor colour all round, so a neighbouring tile of another shade does not
  // pass for the card when the outline sits on the grout between them.
  const around = rows.map((row, side) => (side === wallSide ? null : beside(row)));
  return rows.map((row, side) => {
    const others = around.filter((colour, other): colour is Colour => colour !== null && other !== side);
    const lineOutside = side !== wallSide && floorLineAt(side, 1);
    const lineInside = floorLineAt(side, -1);
    let total = 0;
    let seen = 0;
    row.forEach((entry, index) => {
      const floor = side === wallSide ? wallFloor(index) : entry.floor;
      const [inside, ...deeper] = entry.inside;
      if (!floor || !entry.outside || !entry.justOutside || !entry.justInside || !inside) return;
      seen++;
      const step = Math.min(1, Math.max(colourGap(entry.justOutside, entry.justInside), colourGap(inside, entry.outside) * 0.7) / 9);
      const card = deeper[deeper.length - 1];
      if (lineInside && card && entry.strip
        && Math.min(colourGap(inside, card), colourGap(entry.strip, card)) >= MIN_LINE_CONTRAST) return;
      // Against a line the floor check says nothing, so the card must start right here.
      const floorOutside = lineOutside
        ? (card && colourGap(inside, card) < colourGap(inside, entry.outside) ? 1 : 0)
        : Math.exp(-((colourGap(entry.outside, floor) / (side === wallSide ? 16 : 6)) ** 2));
      const cardInside = Math.min(1,
        Math.max(...[inside, ...deeper].map((colour) => (
          colour ? Math.min(colourGap(colour, floor), ...others.map((other) => colourGap(colour, other))) : 0
        ))) / 6);
      total += step * floorOutside * cardInside;
    });
    return seen > count * 0.6 ? total / seen : 0;
  });
}

function scorePose(pose: Pose, pixels: Pixels, camera: CardCamera, prior: CameraTiltPrior): CardPoseFit {
  const corners = projectCorners(pose, camera);
  const share = [0, 0, 0, 0];
  let squared = 0;
  let found = 0;
  for (const edge of observeEdges(pose, pixels, camera, 1.5, FINE_SAMPLES)) {
    if (edge.offset === null) continue;
    share[edge.side] += 1 / FINE_SAMPLES;
    squared += edge.offset ** 2;
    found++;
  }
  const mean = (values: number[]) => values.reduce((sum, value) => sum + value, 0) / values.length;
  const quality = sideQuality(corners, pose.width, pose.height, pixels);
  const rmsPx = found > 0 ? Math.sqrt(squared / found) : 1.5;
  const down: Vector3 = [pose.rotation[0][2], pose.rotation[1][2], pose.rotation[2][2]];
  const tiltSigmas = Math.hypot(down[0] - prior.down[0], down[1] - prior.down[1]) / prior.sigmaRad;
  const edgeShare = mean(share);
  const weakestSide = Math.min(...share);
  return {
    corners,
    down,
    edgeShare,
    weakestSide,
    score:
      0.5 * mean(quality) + 0.5 * Math.min(...quality) + 0.35 * edgeShare + 0.35 * weakestSide -
      0.25 * Math.max(0, rmsPx - 0.35) - 0.02 * tiltSigmas ** 2,
  };
}

/**
 * Other cards that share two sides with a wrong outline. A white card on a
 * white floor is often found by a frame printed on it, or with one side on the
 * grout: two sides are right and the others millimetres off, farther than
 * alignPose() looks. Best floor outside and card inside first.
 */
function cardsSharingTwoSides(from: Pose, pixels: Pixels, camera: CardCamera): Pose[] {
  const { rotation: r, translation: t, width, height } = from;
  const cards: Array<{ pose: Pose; quality: number }> = [];
  const add = (scale: number, x: number, y: number) => {
    // A larger card at this distance looks the same as a real one closer by.
    const translation = [0, 1, 2].map((i) => (t[i] + r[i][0] * x + r[i][1] * y) / scale) as Vector3;
    const pose: Pose = { ...from, translation };
    const sides = sideQuality(projectCorners(pose, camera), width, height, pixels);
    cards.push({ pose, quality: sides.reduce((sum, value) => sum + value, 0) / 4 + Math.min(...sides) });
  };
  // Two sides that meet stay: the card grows or shrinks away from their corner.
  for (let mm = -OTHER_CARD_GROWTH_MM; mm <= OTHER_CARD_GROWTH_MM; mm += OTHER_CARD_STEP_MM) {
    const scale = 1 + mm / width;
    for (const x of [-1, 1]) for (const y of [-1, 1]) add(scale, (x * mm) / 2, (y * (scale - 1) * height) / 2);
  }
  // Two opposite sides stay: the card slides along them.
  for (let mm = -OTHER_CARD_SHIFT_MM; mm <= OTHER_CARD_SHIFT_MM; mm += OTHER_CARD_STEP_MM) {
    add(1, mm, 0);
    add(1, 0, mm);
  }
  return cards.sort((a, b) => b.quality - a.quality).slice(0, OTHER_CARDS).map(({ pose }) => pose);
}

function farthestCorner(a: Point[], b: Point[]): number {
  return Math.max(...a.map((point, index) => Math.hypot(point.x - b[index].x, point.y - b[index].y)));
}

/**
 * Best whole-card outline near a detected one, or null when nothing aligns.
 * The detected outline only has to be roughly right: the search also starts
 * from shifted, larger and smaller cards around it.
 */
export function fitCardPose(
  image: any, outline: Point[], camera: CardCamera, prior: CameraTiltPrior
): CardPoseFit | null {
  if (outline.length !== 4) return null;
  const pixels = readPixels(image);
  const base = startingPose(outline, camera);
  if (!(base.translation[2] > 50) || !base.translation.every(Number.isFinite)) return null;
  let found: Array<{ pose: Pose; fit: CardPoseFit }> = [];
  const tryFrom = (start: Pose) => {
    const pose = alignPose(start, pixels, camera, prior, COARSE_SAMPLES, [[5, 4], [3, 3]]);
    if (!pose) return;
    const corners = projectCorners(pose, camera);
    if (found.some((other) => farthestCorner(other.fit.corners, corners) < 0.8)) return;
    found.push({ pose, fit: scorePose(pose, pixels, camera, prior) });
  };
  const finest = (): { pose: Pose; fit: CardPoseFit } | null => {
    let best: { pose: Pose; fit: CardPoseFit } | null = null;
    found.sort((a, b) => b.fit.score - a.fit.score);
    for (const { pose } of found.slice(0, FINE_CANDIDATES)) {
      const aligned = alignPose(pose, pixels, camera, prior, FINE_SAMPLES, [[3, 5]]);
      if (!aligned) continue;
      const fit = scorePose(aligned, pixels, camera, prior);
      if (!best || fit.score > best.fit.score) best = { pose: aligned, fit };
    }
    return best;
  };
  for (const depth of START_DEPTHS) {
    for (const dx of START_SHIFTS_X) {
      for (const dy of START_SHIFTS_Y) {
        if (Math.abs(depth) > 0.1 ? dx === 0 : Math.abs(depth) > 0.05 && dx !== 0) continue;
        const scale = 1 + depth;
        tryFrom({
          ...base,
          translation: [
            base.translation[0] * scale + dx * Math.max(1, depth * 20),
            base.translation[1] * scale + dy,
            base.translation[2] * scale,
          ],
        });
      }
    }
  }
  let best = finest();
  if (!best) return null;
  if (best.fit.score < CARD_POSE_MIN_SCORE) {
    found = [];
    cardsSharingTwoSides(best.pose, pixels, camera).forEach(tryFrom);
    const other = finest();
    if (other && other.fit.score > best.fit.score) best = other;
  }
  const { rotation, ...settled } = settleOnCard(best.pose, pixels, camera, prior);
  return {
    ...best.fit,
    corners: projectCorners({ rotation, ...settled }, camera),
    down: [rotation[0][2], rotation[1][2], rotation[2][2]],
  };
}
