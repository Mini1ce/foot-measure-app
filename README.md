# Foot Measure App

Browser-based foot measurement built with Next.js/React, MediaPipe Tasks, and
OpenCV.js. Camera frames stay in the browser. The app uses a physical ID-1
reference card (`85.60 × 53.98 mm`) for calibration; it does not read the card
or verify identity.

## Measurement flow

1. Open the rear camera when available and wait for valid video metadata.
2. Find a convex ID-1-shaped quadrilateral inside the card guide.
3. Validate aspect ratio, corners, edge support, perspective, size, and
   continuity across frames.
4. Build an image-to-millimetre homography from the four ordered card corners,
   then re-fit it as a pinhole-camera pose (nominal focal length, principal
   point at the image centre) so sub-pixel corner noise cannot bend its
   perspective terms when extrapolated from the card to the toes.
5. Segment one foot with the bundled FootNet MediaPipe model. If that model is
   unavailable, retain the OpenCV contour fallback.
6. Heel against the wall: the card's wall-side edge gives the wall line. The
   mask beyond it (wall, leg) is cleared, length is the toe tip's distance
   from that line, and width is a robust cross-section in the 32-82% region.
   Both are corrected for parallax (toe tip about 11 mm, ball edges about
   18 mm above the floor) using the camera position recovered from the card.
   The leg often hides the heel from above, so the heel itself is never used.
   With open floor behind the card (no wall) the frame is refused: the
   shin hides the heel's end, which then reads 4-17 mm short.
7. Accept five compatible frames, reject camera/scale/orientation/
   contour jumps, and report medians with a quality status.

The old pixels-per-millimetre (PPM) path remains as a low-confidence preview
when homography is unavailable. PPM-only results cannot be saved and do not
produce a shoe-size recommendation.

## Run locally

```bash
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000). A real phone must load the
site from a secure HTTPS origin before the browser will expose its camera
(localhost is the normal development exception).

Production verification:

```bash
npm run lint
npx tsc --noEmit --incremental false
npm run test:detection
npm run test:accuracy
npm run build
npm run start
```

`test:detection` covers synthetic perspective/portrait/landscape cards,
sub-pixel card-corner accuracy, sub-pixel model-mask upsampling,
non-card rectangles, rotated feet, widest-point geometry, invalid homography,
tracking resets, object-cover mapping, processing backpressure, and resource
cleanup. These fixtures are deterministic engineering checks, not evidence of
physical accuracy on real feet or phones.

`test:accuracy` (scripts/accuracy-sim.cjs, a few minutes) ray-traces a 3D
foot with a leg, a wall, tiles, and a card through a pinhole camera, runs the
same per-frame pipeline as the app (src/lib/pipeline/analyzeFrame.ts), and
checks length within 3 mm and width within 4 mm across foot sizes, phone tilt,
height, offset, focal length, card style, sensor noise, and a mask with or
without the leg. `--only=<name>`, `--verbose`, and `--dump=<dir>` help debugging.

## Real-world accuracy (validation)

Simulation cannot prove accuracy on real feet. The app has an on-device
validation mode:

1. Measure a foot, then on the result screen open "ทดสอบความแม่นยำ" and enter
   the hand-measured length (heel against a wall, book at the longest toe,
   ruler from wall to book; or a Brannock device). Records stay in IndexedDB.
2. `/validation` shows the share within ±2.5 mm (half a shoe size), the
   EU-size match rate, bias, and the lower 95% confidence bound. Proving 95%
   needs roughly 75+ measurements that all pass, across people, floors, and
   phones.
3. "ส่งออกพร้อมภาพ" exports frames (PNG), ROIs, and true lengths.
   `node scripts/evaluate-validation.cjs <export.json>` reports the phone's
   accuracy; with `--masks=<dir>` from `python ml/validation_masks.py` it
   re-runs the app pipeline with each candidate segmentation model and ranks
   them by millimetre error. The SynFoot negatives Colab notebook (v4) writes
   those masks automatically when the export is in Drive.

## Capture requirements

- Stand with the bare heel touching a wall (or a cabinet side square to the
  floor).
- Put a standard ID-1 reference card flat on the floor beside the foot with
  one long edge against the same wall.
- Hold the phone above and roughly parallel to the floor, with the wall on the
  guides' bottom line.
- Keep the toes, both sides of the foot, and the card inside their guides with
  even lighting.
- Keep the phone, foot, and card still while seven accepted samples are
  collected.
- Save is enabled only when the card, foot, homography, tracking, and final
  confidence policy all pass.

A single monocular image cannot prove that two objects are on the same plane,
and geometry cannot semantically distinguish every ID-1-shaped printed object
from a genuine reference card. The guides, tilt/size/edge checks, and temporal
stability reduce these risks but do not eliminate them.

## Model and training

The bundled model is
`public/models/foot_segmenter_fp16_metadata.tflite`. Dataset provenance,
training, evaluation, export, and known limitations are documented in
`ml/README.md` and `ml/MODEL_CARD.md`. The training code (`ml/`) is kept
on the training machine, not in Git: the app does not use it, and only the
exported `.tflite` model is deployed.

The measurement changes in this project do not retrain or modify the bundled
model. Real-device validation with dimensioned feet, multiple phones, lighting
conditions, surfaces, skin tones, and camera angles is still required before
making a physical-accuracy claim.
