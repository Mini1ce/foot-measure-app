/**
 * Light checks while the user aims in photo mode. They only decide when to
 * shoot; nothing here measures, so none of it moves the result.
 */
import type { CardDetectionResult, FootROI, FootSegmentationMask, GuidanceCode, LetterboxPlacement } from '@/types';
import {
  CAPTURE_HEEL_MIN_POSITION,
  CAPTURE_LINE_TOLERANCE,
  FOOT_SEGMENTER_THRESHOLD,
} from '@/constants';

/** Greyscale copy of a small RGBA image. */
export function toGrey(rgba: ArrayLike<number>): Float32Array {
  const grey = new Float32Array(rgba.length / 4);
  for (let i = 0; i < grey.length; i++) {
    grey[i] = rgba[i * 4] * 0.299 + rgba[i * 4 + 1] * 0.587 + rgba[i * 4 + 2] * 0.114;
  }
  return grey;
}

/**
 * Greyscale thumbnail, each pixel the average of `factor` x `factor` pixels of
 * a larger RGBA image. Shrinking a video frame in one go skips pixels, and on
 * a finely patterned floor (parquet, small tiles) the skipped ones make a
 * steady hand look like movement.
 */
export function toGreyThumb(rgba: ArrayLike<number>, sourceWidth: number, factor: number): Float32Array {
  const sourceHeight = Math.floor(rgba.length / 4 / sourceWidth);
  const width = Math.floor(sourceWidth / factor);
  const height = Math.floor(sourceHeight / factor);
  const grey = new Float32Array(width * height);
  for (let y = 0; y < height * factor; y++) {
    const row = Math.floor(y / factor) * width;
    for (let x = 0; x < width * factor; x++) {
      const i = (y * sourceWidth + x) * 4;
      grey[row + Math.floor(x / factor)] += rgba[i] * 0.299 + rgba[i + 1] * 0.587 + rgba[i + 2] * 0.114;
    }
  }
  const count = factor * factor;
  for (let i = 0; i < grey.length; i++) grey[i] /= count;
  return grey;
}

/**
 * How far the picture moved between two thumbnails, as a share of its width.
 * Brightness change divided by the local slope is the shift that would cause
 * it, so a busy floor and a plain one read alike.
 */
export function motionBetween(previous: Float32Array, current: Float32Array, width: number): number {
  const height = Math.floor(current.length / width);
  if (previous.length !== current.length || width < 3 || height < 3) return Infinity;
  let change = 0;
  let slope = 0;
  let offset = 0;
  for (let i = 0; i < current.length; i++) offset += current[i] - previous[i];
  offset /= current.length; // auto-exposure drift is not movement
  for (let y = 1; y < height - 1; y++) {
    for (let x = 1; x < width - 1; x++) {
      const i = y * width + x;
      change += Math.abs(current[i] - previous[i] - offset);
      slope += Math.hypot(current[i + 1] - current[i - 1], current[i + width] - current[i - width]) / 2;
    }
  }
  return slope > 0 ? change / slope / width : Infinity;
}

/** Sharpness of a greyscale image: mean squared Laplacian. Only comparable within one burst. */
export function sharpness(grey: Float32Array, width: number): number {
  const height = Math.floor(grey.length / width);
  let sum = 0;
  let count = 0;
  for (let y = 1; y < height - 1; y++) {
    for (let x = 1; x < width - 1; x++) {
      const i = y * width + x;
      const value = 4 * grey[i] - grey[i - 1] - grey[i + 1] - grey[i - width] - grey[i + width];
      sum += value * value;
      count++;
    }
  }
  return count > 0 ? sum / count : 0;
}

export type FootAim = 'ok' | 'not-found' | 'cut-off' | 'heel-off-line';

/** Where the model sees the foot inside the foot guide. */
export function footAim(mask: FootSegmentationMask, placement: LetterboxPlacement): FootAim {
  const scale = mask.width / placement.targetSize;
  const x0 = Math.round(placement.x * scale);
  const y0 = Math.round(placement.y * scale);
  const width = Math.max(1, Math.round(placement.width * scale));
  const height = Math.max(1, Math.round(placement.height * scale));
  let area = 0;
  let top = -1;
  let bottom = -1;
  for (let y = 0; y < height; y++) {
    let row = 0;
    for (let x = 0; x < width; x++) {
      if (mask.data[(y0 + y) * mask.width + x0 + x] >= FOOT_SEGMENTER_THRESHOLD) row++;
    }
    area += row;
    if (row >= width * 0.03) {
      if (top < 0) top = y;
      bottom = y;
    }
  }
  // A foot fills well over a twentieth of its guide; less is a stray patch.
  if (top < 0 || area < width * height * 0.05 || bottom - top < height * 0.3) return 'not-found';
  if (top < height * 0.015) return 'cut-off';
  return bottom / height >= CAPTURE_HEEL_MIN_POSITION ? 'ok' : 'heel-off-line';
}

export type CardAim = { ok: boolean; guidance: GuidanceCode | null; lineOffset: number | null };

/** Card found with all four corners and its wall-side edge on the blue line. */
export function cardAim(card: CardDetectionResult, footGuide: FootROI): CardAim {
  let lineOffset: number | null = null;
  if (card.corners) {
    const lowest = card.corners.map((point) => point.y).sort((a, b) => b - a);
    lineOffset = ((lowest[0] + lowest[1]) / 2 - (footGuide.y + footGuide.height)) / footGuide.height;
  }
  const guidance: GuidanceCode | null = card.measurementReady
    ? null
    : card.issue === 'too-small' ? 'card-too-small'
      : card.issue === 'too-large' ? 'card-too-large'
        : card.issue === 'too-tilted' ? 'camera-tilted'
          : card.issue === 'partially-occluded' ? 'card-occluded'
            : card.issue === 'outside-guide' ? 'card-outside-guide'
              : card.detected ? 'card-wrong-shape' : 'card-not-found';
  return { ok: guidance === null, guidance, lineOffset };
}

export function onWallLine(lineOffset: number | null): boolean {
  return lineOffset !== null && Math.abs(lineOffset) <= CAPTURE_LINE_TOLERANCE;
}
