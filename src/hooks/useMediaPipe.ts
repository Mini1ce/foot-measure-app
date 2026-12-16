'use client';

import { useState, useEffect, useRef, useCallback } from 'react';
import type { ImageSegmenter } from '@mediapipe/tasks-vision';
import type { FootSegmentationMask } from '@/types';
import {
  FOOT_SEGMENTER_IMAGE_SIZE,
  FOOT_SEGMENTER_MODEL_PATH,
  FOOT_SEGMENTER_WASM_PATH,
} from '@/constants';
import { copyFootMaskAndClose } from '@/lib/mediapipe/segmenterResult';

/**
 * Run the model once on a blank picture. Its first run prepares the GPU
 * (shader compilation and buffers) and blocked the page for 3-5 s on a laptop,
 * and much longer on a phone; done here it happens while the instructions are
 * on screen, not when the camera has just opened. Throws if the model cannot
 * run, so a broken GPU path falls back to the CPU before the scan starts.
 */
async function warmUpSegmenter(segmenter: ImageSegmenter): Promise<void> {
  // Let the page paint first: this call holds the main thread.
  await new Promise((resolve) => setTimeout(resolve, 50));
  const canvas = document.createElement('canvas');
  canvas.width = FOOT_SEGMENTER_IMAGE_SIZE;
  canvas.height = FOOT_SEGMENTER_IMAGE_SIZE;
  const context = canvas.getContext('2d');
  if (context) {
    context.fillStyle = '#808080';
    context.fillRect(0, 0, canvas.width, canvas.height);
  }
  copyFootMaskAndClose(segmenter.segmentForVideo(canvas, performance.now()));
}

export function useMediaPipe() {
  const [footSegmenterReady, setFootSegmenterReady] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const footSegmenterRef = useRef<ImageSegmenter | null>(null);
  const segmentFailureCountRef = useRef(0);

  useEffect(() => {
    let mounted = true;

    async function initMediaPipe() {
      try {
        const { FilesetResolver, ImageSegmenter } = await import('@mediapipe/tasks-vision');
        const vision = await FilesetResolver.forVisionTasks(FOOT_SEGMENTER_WASM_PATH);

        const createFootSegmenter = async (delegate: 'GPU' | 'CPU') =>
          ImageSegmenter.createFromOptions(vision, {
            baseOptions: {
              modelAssetPath: FOOT_SEGMENTER_MODEL_PATH,
              delegate,
            },
            runningMode: 'VIDEO',
            outputConfidenceMasks: true,
            outputCategoryMask: false,
          });

        try {
          const segmenter = await createFootSegmenter('GPU');
          try {
            await warmUpSegmenter(segmenter);
          } catch (warmUpError) {
            segmenter.close();
            throw warmUpError;
          }
          if (mounted) {
            footSegmenterRef.current = segmenter;
            setFootSegmenterReady(true);
          } else {
            segmenter.close();
          }
        } catch {
          try {
            const segmenter = await createFootSegmenter('CPU');
            try {
              await warmUpSegmenter(segmenter);
            } catch (warmUpError) {
              segmenter.close();
              throw warmUpError;
            }
            if (mounted) {
              footSegmenterRef.current = segmenter;
              setFootSegmenterReady(true);
            } else {
              segmenter.close();
            }
          } catch (segmenterError: unknown) {
            if (mounted) {
              const message = segmenterError instanceof Error
                ? segmenterError.message
                : 'Unknown foot model error';
              setError(`Foot model unavailable; using visual fallback: ${message}`);
            }
          }
        }

      } catch (initializationError: unknown) {
        if (mounted) {
          const message = initializationError instanceof Error
            ? initializationError.message
            : 'Unknown MediaPipe error';
          setError(`MediaPipe unavailable; using visual fallback: ${message}`);
        }
      }
    }

    void initMediaPipe();

    return () => {
      mounted = false;
      footSegmenterRef.current?.close();
      footSegmenterRef.current = null;
    };
  }, []);

  const segmentFoot = useCallback(
    (image: HTMLCanvasElement, timestamp: number): FootSegmentationMask | null => {
      if (!footSegmenterRef.current || !footSegmenterReady) return null;
      try {
        const result = footSegmenterRef.current.segmentForVideo(image, timestamp);
        const mask = copyFootMaskAndClose(result);
        segmentFailureCountRef.current = 0;
        return mask;
      } catch {
        segmentFailureCountRef.current++;
        if (segmentFailureCountRef.current >= 3) {
          footSegmenterRef.current?.close();
          footSegmenterRef.current = null;
          setFootSegmenterReady(false);
          setError('โมเดลตรวจเท้าหยุดตอบสนอง จึงเปลี่ยนไปใช้ OpenCV สำรอง');
        }
        return null;
      }
    },
    [footSegmenterReady]
  );

  return {
    isReady: footSegmenterReady,
    footSegmenterReady,
    error,
    segmentFoot,
  };
}
