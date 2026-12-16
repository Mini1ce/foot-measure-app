/* eslint-disable @typescript-eslint/no-explicit-any -- OpenCV.js exposes an untyped global runtime. */
import { FOOT_SEGMENTER_IMAGE_SIZE } from '@/constants';
import { calculateLetterboxPlacement } from '@/lib/mediapipe/footSegmenter';
import { deleteCardPatch, resetCardSearchThrottle } from '@/lib/opencv/cardDetector';
import { analyzeFrame, cardSourceRegion, computeFrameRois } from './analyzeFrame';

declare const cv: any;

/**
 * Run the whole frame analysis once on a drawn scene (floor, wall, card,
 * foot), then once more following the card. The first analysis of a session
 * runs every OpenCV routine for the first time and took 1.6 s in Node and
 * about 3 s in a laptop browser, far longer on a phone, which froze the camera
 * view just after the scan started. Called while the instructions are on
 * screen. Returns the time it took in ms.
 */
export function warmUpPipeline(): number {
  const start = performance.now();
  const width = 720;
  const height = 1280;
  // A portrait phone screen; only its aspect matters here.
  const rois = computeFrameRois(width, height, 390, 693);
  const roi = rois.footRoi;
  const mats: any[] = [];
  const track = <T,>(mat: T): T => {
    mats.push(mat);
    return mat;
  };
  let follow: ReturnType<typeof analyzeFrame>['cardFollow'] = null;
  try {
    const frame = track(new cv.Mat(height, width, cv.CV_8UC4, new cv.Scalar(214, 206, 192, 255)));
    const wallY = Math.round(roi.y + roi.height * 0.97);
    cv.rectangle(frame, new cv.Point(0, wallY), new cv.Point(width, height), new cv.Scalar(110, 96, 84, 255), -1);
    const footCenter = new cv.Point(Math.round(roi.x + roi.width / 2), Math.round(roi.y + roi.height * 0.55));
    const footAxes = new cv.Size(Math.round(roi.width * 0.18), Math.round(roi.height * 0.4));
    cv.ellipse(frame, footCenter, footAxes, 0, 0, 360, new cv.Scalar(200, 150, 120, 255), -1);
    const guide = rois.cardGuide;
    if (guide) {
      const cardWidth = guide.width * 0.8;
      const cardHeight = cardWidth / 1.586;
      const x = guide.x + (guide.width - cardWidth) / 2;
      const y = guide.y + guide.height - cardHeight - 4;
      cv.rectangle(frame, new cv.Point(Math.round(x), Math.round(y)), new cv.Point(Math.round(x + cardWidth), Math.round(y + cardHeight)), new cv.Scalar(70, 160, 200, 255), -1);
    }

    // The card is read on a sharper crop of a 1080p camera frame.
    const scale = 1.5;
    const video = track(new cv.Mat());
    cv.resize(frame, video, new cv.Size(width * scale, height * scale), 0, 0, cv.INTER_LINEAR);
    let cardSource = null;
    if (guide) {
      const region = cardSourceRegion(guide, scale, video.cols, video.rows);
      const crop = track(video.roi(new cv.Rect(region.x, region.y, region.width, region.height)));
      cardSource = { image: track(crop.clone()), originX: region.x, originY: region.y, scale };
    }

    // A model mask: the same foot ellipse, letterboxed like the real input.
    const size = FOOT_SEGMENTER_IMAGE_SIZE;
    const placement = calculateLetterboxPlacement(roi.width, roi.height, size);
    const data = new Float32Array(size * size);
    if (placement) {
      const cx = placement.x + placement.width / 2;
      const cy = placement.y + placement.height * 0.55;
      const rx = placement.width * 0.18;
      const ry = placement.height * 0.4;
      for (let y = 0; y < size; y++) {
        for (let x = 0; x < size; x++) {
          if (((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1) data[y * size + x] = 0.95;
        }
      }
    }
    const segmentation = placement ? { mask: { data, width: size, height: size }, roi, placement } : null;

    for (let pass = 0; pass < 2; pass++) {
      const result = analyzeFrame({
        src: frame,
        frameWidth: width,
        frameHeight: height,
        rois,
        segmentation,
        cardSource,
        liveVideo: true,
        cardFollow: follow,
      });
      deleteCardPatch(follow?.patch);
      follow = result.cardFollow;
    }
  } finally {
    deleteCardPatch(follow?.patch);
    for (const mat of mats.reverse()) mat?.delete?.();
    resetCardSearchThrottle();
  }
  return performance.now() - start;
}
