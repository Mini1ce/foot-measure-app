/* eslint-disable @typescript-eslint/no-explicit-any -- OpenCV.js Mat objects are untyped. */
import type { HomographyTransform, Point } from '@/types';
import { invertHomography, transformPoint } from '@/lib/calculations/homography';
import type { WallReference } from '@/lib/calculations/footGeometry';

declare const cv: any;

export interface ToeEdgeRefinement {
  /** Applied shift of the toe tip along the foot axis, image pixels (+ = longer). */
  shiftPx: number;
  /** Profiles that found a clean skin/floor edge. */
  acceptedProfiles: number;
  totalProfiles: number;
  applied: boolean;
}

export interface ToeEdgeRefinementOptions {
  /** Camera pixels per segmentation-model pixel; sets the search radius. */
  imagePxPerModelPx: number;
}

/** Toe points within this distance of the tip are profiled. */
const PROFILE_BAND_MM = 3;
/** The correction fades out over this distance behind the tip. */
const FADE_BAND_MM = 15;
/** Largest correction, in model pixels: the network is trusted to this. */
const MAX_SHIFT_MODEL_PX = 1.6;
const MIN_EDGE_CONTRAST = 14;
const MIN_ACCEPTED_PROFILES = 5;
const MIN_ACCEPTED_FRACTION = 0.5;
const MAX_SHIFT_MAD_PX = 1.2;
const PROFILE_STEP_PX = 0.25;

function median(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0 ? (sorted[middle - 1] + sorted[middle]) / 2 : sorted[middle];
}

function bilinear(data: Uint8Array, width: number, height: number, x: number, y: number): number | null {
  if (x < 0 || y < 0 || x > width - 1 || y > height - 1) return null;
  const x0 = Math.floor(x);
  const y0 = Math.floor(y);
  const x1 = Math.min(width - 1, x0 + 1);
  const y1 = Math.min(height - 1, y0 + 1);
  const fx = x - x0;
  const fy = y - y0;
  return (
    data[y0 * width + x0] * (1 - fx) * (1 - fy) +
    data[y0 * width + x1] * fx * (1 - fy) +
    data[y1 * width + x0] * (1 - fx) * fy +
    data[y1 * width + x1] * fx * fy
  );
}

/**
 * Locate the skin/floor edge on one intensity profile. Returns the offset
 * (pixels along the profile, 0 = mask edge) of the half-level crossing of
 * the dominant edge, or null when the profile has no single clean edge.
 */
function locateEdge(profile: number[], radiusPx: number): number | null {
  const count = profile.length;
  const plateau = Math.max(3, Math.round(1.5 / PROFILE_STEP_PX));
  const inside = median(profile.slice(0, plateau));
  const outside = median(profile.slice(count - plateau));
  const contrast = outside - inside;
  if (Math.abs(contrast) < MIN_EDGE_CONTRAST) return null;
  const sign = Math.sign(contrast);
  const half = (inside + outside) / 2;

  // The steepest step in the expected direction is the edge; a shadow or a
  // toenail highlight shows up as a weaker or opposite step and is ignored.
  let steepest = -1;
  let steepestIndex = -1;
  for (let index = 1; index < count; index++) {
    const step = (profile[index] - profile[index - 1]) * sign;
    if (step > steepest) {
      steepest = step;
      steepestIndex = index;
    }
  }
  if (steepestIndex < 0 || steepest <= 0) return null;

  // Nearest half-level crossing to the steepest step.
  let best: number | null = null;
  for (let index = 1; index < count; index++) {
    const previous = (profile[index - 1] - half) * sign;
    const current = (profile[index] - half) * sign;
    if (previous < 0 && current >= 0) {
      const fraction = previous / (previous - current);
      const position = index - 1 + fraction;
      if (best === null || Math.abs(position - steepestIndex) < Math.abs(best - steepestIndex)) {
        best = position;
      }
    }
  }
  if (best === null || Math.abs(best - steepestIndex) > 2 / PROFILE_STEP_PX) return null;
  const offset = best * PROFILE_STEP_PX - radiusPx;
  return Math.abs(offset) <= radiusPx - 1 ? offset : null;
}

/**
 * Snap the toe end of a model outline to the camera image's own skin/floor
 * edge. The segmentation network sees the foot on a 384 grid (about 1.2 mm
 * per pixel on a phone frame) and may sit a pixel inside or outside the true
 * outline; with the heel fixed by the wall, that error goes straight into
 * the length. The camera frame is 2-3x finer, so a sub-pixel edge along the
 * foot axis at the tip removes most of that bias. The correction is a single
 * robust shift, capped to what the network can plausibly be off by, and is
 * skipped when the edge is unclear (low contrast, socks, clutter).
 */
export function refineToeEdge(
  src: any,
  points: Point[],
  homography: HomographyTransform,
  wall: WallReference,
  options: ToeEdgeRefinementOptions
): { points: Point[]; refinement: ToeEdgeRefinement } {
  const unchanged = (totalProfiles = 0, acceptedProfiles = 0) => ({
    points,
    refinement: { shiftPx: 0, acceptedProfiles, totalProfiles, applied: false },
  });
  if (!src || points.length < 12 || !(options.imagePxPerModelPx > 0)) return unchanged();
  const inverse = invertHomography(homography);
  if (!inverse) return unchanged();

  const origin = wall.planeLine[0];
  const normal = wall.planeNormal;
  const distances: number[] = [];
  const planes: Point[] = [];
  for (const point of points) {
    const plane = transformPoint(homography, point);
    if (!plane) return unchanged();
    planes.push(plane);
    distances.push((plane.x - origin.x) * normal.x + (plane.y - origin.y) * normal.y);
  }
  const sorted = [...distances].sort((a, b) => b - a);
  const trim = sorted.length >= 100 ? Math.floor(sorted.length * 0.005) : 0;
  const tipDistance = sorted[trim];
  const tipIndex = distances.indexOf(tipDistance);
  const tipPlane = planes[tipIndex];

  // Foot axis in the image at the toe: the wall normal mapped through the
  // inverse homography, one millimetre long.
  const tipImage = transformPoint(inverse, tipPlane);
  const aheadImage = transformPoint(inverse, {
    x: tipPlane.x + normal.x,
    y: tipPlane.y + normal.y,
  });
  if (!tipImage || !aheadImage) return unchanged();
  const pxPerMm = Math.hypot(aheadImage.x - tipImage.x, aheadImage.y - tipImage.y);
  if (!(pxPerMm > 0.2)) return unchanged();
  const axis = {
    x: (aheadImage.x - tipImage.x) / pxPerMm,
    y: (aheadImage.y - tipImage.y) / pxPerMm,
  };

  const maxShiftPx = MAX_SHIFT_MODEL_PX * options.imagePxPerModelPx;
  const radiusPx = Math.max(4, Math.min(12, maxShiftPx + 3));
  const profileIndices = distances
    .map((distance, index) => ({ distance, index }))
    .filter(({ distance }) => distance >= tipDistance - PROFILE_BAND_MM)
    .map(({ index }) => index);
  const stride = Math.max(1, Math.ceil(profileIndices.length / 48));
  const selected = profileIndices.filter((_, order) => order % stride === 0);
  if (selected.length < MIN_ACCEPTED_PROFILES) return unchanged(selected.length);

  // Grey crop around the toe only; blurred slightly so sensor noise and
  // JPEG blocks do not create false steps.
  const margin = Math.ceil(radiusPx) + 3;
  const xs = selected.map((index) => points[index].x);
  const ys = selected.map((index) => points[index].y);
  const left = Math.max(0, Math.floor(Math.min(...xs) - margin));
  const top = Math.max(0, Math.floor(Math.min(...ys) - margin));
  const right = Math.min(src.cols, Math.ceil(Math.max(...xs) + margin));
  const bottom = Math.min(src.rows, Math.ceil(Math.max(...ys) + margin));
  if (right - left < 4 || bottom - top < 4) return unchanged(selected.length);

  let view: any = null;
  let grey: any = null;
  let blurred: any = null;
  const offsets: number[] = [];
  try {
    view = src.roi(new cv.Rect(left, top, right - left, bottom - top));
    grey = new cv.Mat();
    const channels = view.channels();
    if (channels === 4) cv.cvtColor(view, grey, cv.COLOR_RGBA2GRAY);
    else if (channels === 3) cv.cvtColor(view, grey, cv.COLOR_RGB2GRAY);
    else view.copyTo(grey);
    blurred = new cv.Mat();
    cv.GaussianBlur(grey, blurred, new cv.Size(3, 3), 0.8, 0.8, cv.BORDER_REPLICATE);
    const data: Uint8Array = blurred.data;
    const width = blurred.cols;
    const height = blurred.rows;

    for (const index of selected) {
      const point = points[index];
      const profile: number[] = [];
      let complete = true;
      for (let t = -radiusPx; t <= radiusPx + 1e-9; t += PROFILE_STEP_PX) {
        const value = bilinear(
          data,
          width,
          height,
          point.x + axis.x * t - left,
          point.y + axis.y * t - top
        );
        if (value === null) {
          complete = false;
          break;
        }
        profile.push(value);
      }
      if (!complete) continue;
      const offset = locateEdge(profile, radiusPx);
      if (offset !== null) offsets.push(offset);
    }
  } finally {
    blurred?.delete();
    grey?.delete();
    view?.delete();
  }

  if (
    offsets.length < MIN_ACCEPTED_PROFILES ||
    offsets.length < selected.length * MIN_ACCEPTED_FRACTION
  ) {
    return unchanged(selected.length, offsets.length);
  }
  const shift = median(offsets);
  const spread = median(offsets.map((offset) => Math.abs(offset - shift)));
  if (spread > MAX_SHIFT_MAD_PX || Math.abs(shift) > maxShiftPx) {
    return unchanged(selected.length, offsets.length);
  }

  // Full shift at the tip, fading to none FADE_BAND_MM behind it, so the
  // outline stays continuous and the width region is untouched.
  const fullUntil = tipDistance - PROFILE_BAND_MM;
  const fadeFrom = tipDistance - FADE_BAND_MM;
  const refined = points.map((point, index) => {
    const distance = distances[index];
    if (distance <= fadeFrom) return point;
    const weight = distance >= fullUntil ? 1 : (distance - fadeFrom) / (fullUntil - fadeFrom);
    return { x: point.x + axis.x * shift * weight, y: point.y + axis.y * shift * weight };
  });
  return {
    points: refined,
    refinement: {
      shiftPx: shift,
      acceptedProfiles: offsets.length,
      totalProfiles: selected.length,
      applied: true,
    },
  };
}
