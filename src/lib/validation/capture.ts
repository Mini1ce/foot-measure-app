import type { CardDetectionResult, FootContourResult } from '@/types';
import { analysisFrameSize, type FrameRois } from '@/lib/pipeline/analyzeFrame';
import type { Point } from '@/types';

/**
 * Geometry the live pipeline measured (on its downscaled analysis frame) in
 * the full-resolution frame's pixels, so it lines up with the saved image.
 */
function scaledGeometry(
  frameWidth: number,
  frameHeight: number,
  footContour: FootContourResult | null,
  cardDetection: CardDetectionResult | null,
  rois: FrameRois | null
): Omit<ValidationCapture, 'frameImage' | 'frameWidth' | 'frameHeight'> {
  const { scale } = analysisFrameSize(frameWidth, frameHeight);
  const point = (p: Point): Point => ({ x: (p.x + 0.5) * scale - 0.5, y: (p.y + 0.5) * scale - 0.5 });
  const points = (list: Point[] | null | undefined) => (list ? list.map(point) : null);
  const rect = <T extends { x: number; y: number; width: number; height: number }>(r: T | null | undefined) =>
    r ? { ...r, x: r.x * scale, y: r.y * scale, width: r.width * scale, height: r.height * scale } : null;
  let homography: number[] | null = null;
  if (cardDetection?.homography) {
    // Pixel = H·mm; scaling pixels (about the pixel-centre convention) is a
    // left multiplication.
    const m = [...cardDetection.homography.matrix];
    const shift = 0.5 * scale - 0.5;
    homography = [
      scale * m[0] + shift * m[6], scale * m[1] + shift * m[7], scale * m[2] + shift * m[8],
      scale * m[3] + shift * m[6], scale * m[4] + shift * m[7], scale * m[5] + shift * m[8],
      m[6], m[7], m[8],
    ];
  }
  return {
    contourPoints: footContour?.detected ? points(footContour.contourPoints) ?? [] : [],
    heelPoint: footContour?.heelPoint ? point(footContour.heelPoint) : null,
    toePoint: footContour?.toePoint ? point(footContour.toePoint) : null,
    widestPoints: (points(footContour?.widestPoints ?? null) as ValidationCapture['widestPoints']) ?? null,
    cardCorners: points(cardDetection?.corners ?? null),
    homography,
    footRoi: rect(rois?.footRoi),
    cardGuide: rect(rois?.cardGuide),
  };
}
import type { ValidationCapture } from './store';

/**
 * Snapshot the current camera frame and the geometry measured on it, in the
 * full-resolution frame's pixel coordinates.
 */
export function captureValidationSnapshot(
  video: HTMLVideoElement | null,
  footContour: FootContourResult | null,
  cardDetection: CardDetectionResult | null,
  rois: FrameRois | null
): ValidationCapture | null {
  if (!video || video.videoWidth <= 0 || video.videoHeight <= 0) return null;
  const canvas = document.createElement('canvas');
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  const context = canvas.getContext('2d');
  if (!context) return null;
  context.drawImage(video, 0, 0, canvas.width, canvas.height);
  // PNG: lossless, so the frame can be re-segmented and re-measured offline
  // exactly as the app saw it (scripts/evaluate-validation.cjs).
  let frameImage: string;
  try {
    frameImage = canvas.toDataURL('image/png');
  } catch {
    return null;
  }
  return {
    frameImage,
    frameWidth: canvas.width,
    frameHeight: canvas.height,
    ...scaledGeometry(canvas.width, canvas.height, footContour, cardDetection, rois),
  };
}

/**
 * The current camera frame as a PNG blob plus the measured geometry, for
 * the dev upload. Unlike captureValidationSnapshot no data URL is built, so
 * a large phone frame does not need a multi-megabyte string in memory.
 */
export async function captureFrameBlob(
  video: HTMLVideoElement | null,
  footContour: FootContourResult | null,
  cardDetection: CardDetectionResult | null,
  rois: FrameRois | null
): Promise<{ blob: Blob; capture: ValidationCapture }> {
  if (!video || video.videoWidth <= 0 || video.videoHeight <= 0) throw new Error('camera frame not ready');
  const canvas = document.createElement('canvas');
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  const context = canvas.getContext('2d');
  if (!context) throw new Error('no 2d canvas');
  context.drawImage(video, 0, 0, canvas.width, canvas.height);
  const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, 'image/png'));
  if (!blob) throw new Error(`PNG encode failed (${canvas.width}x${canvas.height})`);
  return {
    blob,
    capture: {
      frameImage: '',
      frameWidth: canvas.width,
      frameHeight: canvas.height,
      ...scaledGeometry(canvas.width, canvas.height, footContour, cardDetection, rois),
    },
  };
}

/** A still already held in a canvas, with the geometry measured on that same still. */
export function captureFromCanvas(
  canvas: HTMLCanvasElement,
  footContour: FootContourResult | null,
  cardDetection: CardDetectionResult | null,
  rois: FrameRois | null
): ValidationCapture | null {
  try {
    return {
      frameImage: canvas.toDataURL('image/png'),
      frameWidth: canvas.width,
      frameHeight: canvas.height,
      ...scaledGeometry(canvas.width, canvas.height, footContour, cardDetection, rois),
    };
  } catch {
    return null;
  }
}
