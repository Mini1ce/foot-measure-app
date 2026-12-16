import { preload } from 'react-dom';
import { FOOT_SEGMENTER_MODEL_PATH, FOOT_SEGMENTER_WASM_PATH } from '@/constants';

/**
 * Start the large downloads (OpenCV, the foot model and its runtime, about
 * 9 MB) from the page's HTML, instead of after the page's JavaScript has run.
 * Each hint matches how the file is later requested, so it is fetched once.
 */
export default function MeasureLayout({ children }: { children: React.ReactNode }) {
  // useOpenCV adds a plain <script src="/opencv.js">.
  preload('/opencv.js', { as: 'script' });
  // MediaPipe adds its loader script with crossOrigin="anonymous", fetches the
  // SIMD runtime with credentials "same-origin", and fetches the model plainly.
  preload(`${FOOT_SEGMENTER_WASM_PATH}/vision_wasm_internal.js`, { as: 'script', crossOrigin: 'anonymous' });
  preload(`${FOOT_SEGMENTER_WASM_PATH}/vision_wasm_internal.wasm`, { as: 'fetch', crossOrigin: 'anonymous' });
  preload(FOOT_SEGMENTER_MODEL_PATH, { as: 'fetch', crossOrigin: 'anonymous' });
  return children;
}
