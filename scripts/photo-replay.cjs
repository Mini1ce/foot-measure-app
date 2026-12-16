#!/usr/bin/env node
/* eslint-disable @typescript-eslint/no-require-imports -- CommonJS harness, same loader as evaluate-validation. */
/**
 * Turn ordinary phone photos (foot + ID-1 card on the floor) into app-like
 * validation records, so the real pipeline can be replayed on them.
 *
 * Each photo is rectified to a top-down view of the floor so the card sits in the app's card
 * guide with its wall-side (lower) edge on the guide's bottom line, exactly
 * where a user would put it, and written as a /validation export. Then:
 *
 *   python ml/validation_masks.py --export <out.json> --model base=... --output <masks>
 *   node scripts/evaluate-validation.cjs <out.json> --masks=<masks> --per-record
 *
 * Usage:
 *   node scripts/photo-replay.cjs <photos.json> <out.json> [--debug-dir=<dir>]
 *
 * photos.json: [{ "file": "a.png", "cardCenter": [x, y], "rotate": 0|90|180|270,
 *                 "trueLengthMm": 255 (optional) }]
 * cardCenter is a rough hint (in the rotated photo) for the card search.
 *
 * Without a wall in the photo the "length" is measured from the card's lower
 * edge, not from the heel, so it is only meaningful when the photo was taken
 * with the heel and the card against a wall.
 */
const fs = require('node:fs');
const path = require('node:path');
const { decodePngDataUrl } = require('./evaluate-validation.cjs');
const { detectCard } = require('../src/lib/opencv/cardDetector.ts');
const { computeFrameRois } = require('../src/lib/pipeline/analyzeFrame.ts');

const EXPORT_SCHEMA = 'foot-measure-validation/v1';
const FRAME_WIDTH = 720;
const FRAME_HEIGHT = 1280;
const DISPLAY_WIDTH = 360;
const DISPLAY_HEIGHT = 480;

function encodePng(mat) {
  const zlib = require('node:zlib');
  const width = mat.cols;
  const height = mat.rows;
  const raw = Buffer.alloc((width * 4 + 1) * height);
  for (let y = 0; y < height; y++) {
    Buffer.from(mat.data.buffer, mat.data.byteOffset + y * width * 4, width * 4).copy(raw, y * (width * 4 + 1) + 1);
  }
  const chunk = (type, data) => {
    const body = Buffer.concat([Buffer.from(type), data]);
    const out = Buffer.alloc(12 + data.length);
    out.writeUInt32BE(data.length, 0);
    body.copy(out, 4);
    out.writeUInt32BE(zlib.crc32(body) >>> 0, 8 + data.length);
    return out;
  };
  const header = Buffer.alloc(13);
  header.writeUInt32BE(width, 0);
  header.writeUInt32BE(height, 4);
  header[8] = 8;
  header[9] = 6;
  return Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    chunk('IHDR', header),
    chunk('IDAT', zlib.deflateSync(raw)),
    chunk('IEND', Buffer.alloc(0)),
  ]);
}

function rotate(mat, degrees) {
  if (!degrees) return mat;
  // This opencv.js build has no cv.rotate: use transpose + flip.
  const out = new cv.Mat();
  if (degrees === 180) {
    cv.flip(mat, out, -1);
  } else {
    cv.transpose(mat, out);
    cv.flip(out, out, degrees === 90 ? 1 : 0);
  }
  mat.delete();
  return out;
}

function warp(image, homography, size, border = cv.BORDER_REFLECT_101) {
  const out = new cv.Mat();
  const matrix = cv.matFromArray(3, 3, cv.CV_64F, homography);
  cv.warpPerspective(image, out, matrix, size, cv.INTER_LINEAR, border, new cv.Scalar(0, 0, 0, 0));
  matrix.delete();
  return out;
}

function multiply(a, b) {
  const out = new Array(9).fill(0);
  for (let row = 0; row < 3; row++) {
    for (let column = 0; column < 3; column++) {
      for (let k = 0; k < 3; k++) out[row * 3 + column] += a[row * 3 + k] * b[k * 3 + column];
    }
  }
  return out;
}

/** Blend `source` into `target` inside the quad grown by `margin`, feathered. */
function blendQuad(target, source, quad, margin) {
  const center = quad.reduce((sum, point) => ({ x: sum.x + point.x / 4, y: sum.y + point.y / 4 }), { x: 0, y: 0 });
  const alpha = cv.Mat.zeros(target.rows, target.cols, cv.CV_8UC1);
  const grown = quad.map((point) => {
    const dx = point.x - center.x;
    const dy = point.y - center.y;
    const length = Math.hypot(dx, dy);
    return [Math.round(point.x + (dx / length) * margin), Math.round(point.y + (dy / length) * margin)];
  });
  const polygon = cv.matFromArray(4, 1, cv.CV_32SC2, grown.flat());
  const polygons = new cv.MatVector();
  polygons.push_back(polygon);
  cv.drawContours(alpha, polygons, 0, new cv.Scalar(255), -1);
  polygons.delete();
  polygon.delete();
  const feather = margin > 0 ? Math.max(3, Math.round(margin * 0.8) | 1) : 3;
  cv.GaussianBlur(alpha, alpha, new cv.Size(feather, feather), 0);
  const a = alpha.data;
  for (let pixel = 0; pixel < a.length; pixel++) {
    const weight = a[pixel] / 255;
    if (weight === 0) continue;
    for (let channel = 0; channel < 3; channel++) {
      const index = pixel * 4 + channel;
      target.data[index] = Math.round(source.data[index] * weight + target.data[index] * (1 - weight));
    }
  }
  alpha.delete();
}

function main() {
  const [listPath, outPath] = process.argv.slice(2).filter((arg) => !arg.startsWith('--'));
  const debugDir = process.argv.find((arg) => arg.startsWith('--debug-dir='))?.slice(12);
  if (!listPath || !outPath) {
    console.error('usage: node scripts/photo-replay.cjs <photos.json> <out.json> [--debug-dir=<dir>]');
    process.exit(2);
  }
  const base = path.dirname(path.resolve(listPath));
  const photos = JSON.parse(fs.readFileSync(listPath, 'utf8'));
  const rois = computeFrameRois(FRAME_WIDTH, FRAME_HEIGHT, DISPLAY_WIDTH, DISPLAY_HEIGHT);
  const guide = rois.cardGuide;
  const records = [];
  if (debugDir) fs.mkdirSync(debugDir, { recursive: true });

  for (const photo of photos) {
    const file = path.resolve(base, photo.file);
    let image = decodePngDataUrl(`data:image/png;base64,${fs.readFileSync(file).toString('base64')}`);
    image = rotate(image, photo.rotate ?? 0);
    // Search a crop around the hint, framed like the app frames the card
    // (the photo's own framing would trip the card-size-in-frame gates).
    const [cx, cy] = photo.cardCenter;
    const cropX = Math.max(0, Math.round(cx - 260));
    const cropY = Math.max(0, Math.round(cy - 320));
    const cropW = Math.min(image.cols - cropX, 520);
    const cropH = Math.min(image.rows - cropY, 640);
    const crop = image.roi(new cv.Rect(cropX, cropY, cropW, cropH)).clone();
    const hint = { x: cx - cropX - 120, y: cy - cropY - 85, width: 240, height: 170 };
    const card = detectCard(crop, crop.cols, crop.rows, { guideRect: hint });
    crop.delete();
    // Hand-held photos are often taken at an angle; the app would ask for a
    // straighter shot, but the outline is still good enough to rectify.
    const usable = card.corners && (card.measurementReady || card.issue === 'too-tilted' || card.issue === 'wrong-shape');
    if (!usable) {
      console.log(`${photo.file}: card not usable in the photo (${card.issue ?? 'not found'}), skipped`);
      image.delete();
      continue;
    }
    // Corners are ordered TL, TR, BR, BL; the wall side is the lower edge.
    const photoCorners = card.corners.map((point) => ({ x: point.x + cropX, y: point.y + cropY }));
    // Rectify the floor plane with the card's homography: the card becomes
    // a true ID-1 rectangle in the card guide, lower edge on the wall line,
    // as a straight-down app frame would show it.
    const pxPerMm = (guide.width * 0.86) / 85.6;
    const wallV = guide.y + guide.height - 3;
    const left = guide.x + guide.width / 2 - (85.6 * pxPerMm) / 2;
    const target = [
      { x: left, y: wallV - 53.98 * pxPerMm },
      { x: left + 85.6 * pxPerMm, y: wallV - 53.98 * pxPerMm },
      { x: left + 85.6 * pxPerMm, y: wallV },
      { x: left, y: wallV },
    ];
    const sourcePoints = cv.matFromArray(4, 1, cv.CV_32FC2, photoCorners.flatMap((point) => [point.x, point.y]));
    const targetPoints = cv.matFromArray(4, 1, cv.CV_32FC2, target.flatMap((point) => [point.x, point.y]));
    const homographyMat = cv.getPerspectiveTransform(sourcePoints, targetPoints);
    sourcePoints.delete();
    targetPoints.delete();
    const rectify = Array.from(homographyMat.data64F);
    homographyMat.delete();
    const size = new cv.Size(FRAME_WIDTH, FRAME_HEIGHT);
    let frame;
    let trueLengthMm = photo.trueLengthMm ?? 0;
    if (photo.mask && photo.pseudoWallMm) {
      // Photo without a wall: shift everything but the card so the labelled
      // toe tip is pseudoWallMm in front of the card's lower edge.
      let mask = decodePngDataUrl(`data:image/png;base64,${fs.readFileSync(path.resolve(base, photo.mask)).toString('base64')}`);
      mask = rotate(mask, photo.rotate ?? 0);
      const warpedMask = warp(mask, rectify, size, cv.BORDER_CONSTANT);
      mask.delete();
      let toeY = null;
      let toeX = null;
      const bandStart = Math.max(0, Math.round(left - 2.4 * 85.6 * pxPerMm));
      for (let y = 0; y < warpedMask.rows && toeY === null; y++) {
        for (let x = bandStart; x < left; x++) {
          if (warpedMask.data[(y * warpedMask.cols + x) * 4] >= 128) {
            toeY = y;
            toeX = x;
            break;
          }
        }
      }
      if (toeY === null) {
        warpedMask.delete();
        console.log(`${photo.file}: no toe tip in the label mask, skipped`);
        image.delete();
        continue;
      }
      // Foot centre across: mean x of the labelled foot in the forefoot band
      // (toe tip to 150 mm behind it), connected to the toe tip's column range.
      let sumX = 0;
      let count = 0;
      const bandEnd = Math.min(warpedMask.rows, Math.round(toeY + 150 * pxPerMm));
      for (let y = toeY; y < bandEnd; y++) {
        for (let x = Math.max(0, toeX - Math.round(90 * pxPerMm)); x < Math.min(left, toeX + Math.round(90 * pxPerMm)); x++) {
          if (warpedMask.data[(y * warpedMask.cols + x) * 4] >= 128) {
            sumX += x;
            count++;
          }
        }
      }
      warpedMask.delete();
      const footCenterX = count ? sumX / count : toeX;
      const shiftY = toeY - (wallV - photo.pseudoWallMm * pxPerMm);
      const shiftX = footCenterX - (rois.footGuide.x + rois.footGuide.width / 2);
      if (process.env.REPLAY_DEBUG) console.log(`  toe ${toeX},${toeY} centre ${footCenterX.toFixed(0)} shift ${shiftX.toFixed(1)},${shiftY.toFixed(1)}`);
      const shifted = multiply([1, 0, -shiftX, 0, 1, -shiftY, 0, 0, 1], rectify);
      frame = warp(image, shifted, size);
      const cardFrame = warp(image, rectify, size);
      // Erase the card's old spot with the floor that was under its new one,
      // then paste the card into the guide.
      const oldSpot = target.map((point) => ({ x: point.x - shiftX, y: point.y - shiftY }));
      const floorPatch = new cv.Mat();
      const move = cv.matFromArray(2, 3, cv.CV_64F, [1, 0, -shiftX, 0, 1, -shiftY]);
      cv.warpAffine(frame, floorPatch, move, size, cv.INTER_LINEAR, cv.BORDER_REFLECT_101);
      move.delete();
      blendQuad(frame, floorPatch, oldSpot, 0.12 * 85.6 * pxPerMm);
      floorPatch.delete();
      // The card alone, no rim of its old floor: that rim would be a
      // differently lit halo around it that no real scene has.
      blendQuad(frame, cardFrame, target, 0);
      cardFrame.delete();
      trueLengthMm = photo.pseudoWallMm;
    } else {
      frame = warp(image, rectify, size);
    }
    image.delete();
    const widthPx = 85.6 * pxPerMm;
    const png = encodePng(frame);
    frame.delete();
    if (debugDir) fs.writeFileSync(path.join(debugDir, path.basename(photo.file)), png);
    const id = path.basename(photo.file, path.extname(photo.file));
    records.push({
      id,
      note: photo.note ?? id,
      trueLengthMm,
      trueWidthMm: photo.trueWidthMm ?? null,
      measuredLengthMm: null,
      measuredWidthMm: null,
      capture: {
        frameImage: `data:image/png;base64,${png.toString('base64')}`,
        frameWidth: FRAME_WIDTH,
        frameHeight: FRAME_HEIGHT,
        footRoi: rois.footRoi,
        cardGuide: rois.cardGuide,
      },
    });
    console.log(`${photo.file}: card rectified to ${widthPx.toFixed(0)} px` +
      (trueLengthMm ? `, reference ${trueLengthMm.toFixed(1)} mm` : ''));
  }
  fs.writeFileSync(outPath, JSON.stringify({ schema: EXPORT_SCHEMA, records }));
  console.log(`${records.length}/${photos.length} photos -> ${outPath}`);
}

main();
