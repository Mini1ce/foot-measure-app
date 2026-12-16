import type { FootSegmentationMask } from '@/types';

export interface MaskTemporalFilterOptions {
  /** Weight of the newest frame in the running average (0..1]. */
  newFrameWeight?: number;
  /** Start over when frames are further apart than this (ms). */
  maxGapMs?: number;
  /**
   * Start over when the new frame's foot region overlaps the running
   * average by less than this IoU: the phone or foot moved, so blending
   * would draw a ghost outline between the old and new position.
   */
  minOverlapIou?: number;
  /** Probability used to binarize both masks for the overlap check. */
  overlapThreshold?: number;
}

export interface MaskTemporalFilterResult {
  mask: FootSegmentationMask;
  /** IoU between this frame and the previous average, or null after a reset. */
  overlapIou: number | null;
  reset: boolean;
}

const DEFAULTS: Required<MaskTemporalFilterOptions> = {
  newFrameWeight: 0.55,
  maxGapMs: 450,
  minOverlapIou: 0.72,
  overlapThreshold: 0.5,
};

/**
 * Exponential moving average of the model's foot-probability map.
 *
 * The segmenter runs on each frame independently, so the 0.5 crossing along
 * the toes and heel flickers by a few mask pixels and small skin-coloured
 * blobs pop in and out. The foot ROI is fixed in the frame, so consecutive
 * probability maps line up pixel for pixel while the phone is held still;
 * averaging them removes that flicker before contour extraction. Any real
 * movement (low overlap) or a pause resets the average so it never lags.
 */
export class MaskTemporalFilter {
  private readonly options: Required<MaskTemporalFilterOptions>;
  private average: Float32Array | null = null;
  private width = 0;
  private height = 0;
  private lastTimestamp = Number.NEGATIVE_INFINITY;

  constructor(options: MaskTemporalFilterOptions = {}) {
    this.options = { ...DEFAULTS, ...options };
  }

  reset(): void {
    this.average = null;
    this.width = 0;
    this.height = 0;
    this.lastTimestamp = Number.NEGATIVE_INFINITY;
  }

  update(mask: FootSegmentationMask, timestamp: number): MaskTemporalFilterResult {
    const { newFrameWeight, maxGapMs, minOverlapIou, overlapThreshold } = this.options;
    const sameShape =
      this.average !== null &&
      this.width === mask.width &&
      this.height === mask.height &&
      this.average.length === mask.data.length;
    const gap = timestamp - this.lastTimestamp;
    this.lastTimestamp = timestamp;

    if (!sameShape || !(gap >= 0 && gap <= maxGapMs)) {
      return this.restart(mask);
    }

    const average = this.average!;
    const data = mask.data;
    let intersection = 0;
    let union = 0;
    for (let index = 0; index < data.length; index++) {
      const previous = average[index] >= overlapThreshold;
      const current = data[index] >= overlapThreshold;
      if (previous && current) intersection++;
      if (previous || current) union++;
    }
    const overlapIou = union === 0 ? 1 : intersection / union;
    if (overlapIou < minOverlapIou) {
      const restarted = this.restart(mask);
      return { ...restarted, overlapIou };
    }

    const keep = 1 - newFrameWeight;
    for (let index = 0; index < data.length; index++) {
      average[index] = average[index] * keep + data[index] * newFrameWeight;
    }
    return {
      mask: { data: new Float32Array(average), width: this.width, height: this.height },
      overlapIou,
      reset: false,
    };
  }

  private restart(mask: FootSegmentationMask): MaskTemporalFilterResult {
    this.average = new Float32Array(mask.data);
    this.width = mask.width;
    this.height = mask.height;
    return {
      mask: { data: new Float32Array(mask.data), width: mask.width, height: mask.height },
      overlapIou: null,
      reset: true,
    };
  }
}
