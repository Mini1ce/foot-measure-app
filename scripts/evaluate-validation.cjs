/* eslint-disable @typescript-eslint/no-require-imports -- CommonJS harness, same loader as detection-smoke. */
/**
 * Real-world accuracy of the measurement pipeline on exported validation
 * sessions (the app's /validation page, "export with images").
 *
 *   node scripts/evaluate-validation.cjs <export.json>
 *       Accuracy of the results the app produced on the phone.
 *
 *   node scripts/evaluate-validation.cjs <export.json> --masks=<dir>
 *       Re-run the app's own per-frame pipeline (card detection, wall
 *       measurement, tracker) on every stored frame with segmentation masks
 *       from each model in <dir>/<model-name>/ (written by
 *       `python ml/validation_masks.py`). This compares candidate models by
 *       millimetre error against hand-measured feet, not by mask IoU.
 *
 *   --per-record   print every record's error
 *   --check        exit 1 unless the best source meets the 95% target
 */
const fs = require('node:fs');
const Module = require('node:module');
const path = require('node:path');
const zlib = require('node:zlib');
const ts = require('typescript');

const projectRoot = path.resolve(__dirname, '..');
const originalResolveFilename = Module._resolveFilename;
Module._resolveFilename = function resolveAlias(request, parent, isMain, options) {
  const resolvedRequest = request.startsWith('@/')
    ? path.join(projectRoot, 'src', request.slice(2))
    : request;
  return originalResolveFilename.call(this, resolvedRequest, parent, isMain, options);
};
require.extensions['.ts'] = function transpileTypeScript(module, filename) {
  const source = fs.readFileSync(filename, 'utf8');
  const output = ts.transpileModule(source, {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020, esModuleInterop: true },
    fileName: filename,
  }).outputText;
  module._compile(output, filename);
};
global.cv = require('opencv.js');

const { analysisFrameSize, analyzeFrame, buildFrameCalibration } = require('../src/lib/pipeline/analyzeFrame.ts');
const { CardTracker } = require('../src/lib/tracking/cardTracker.ts');
const { FootTracker } = require('../src/lib/tracking/footTracker.ts');
const { calculateLetterboxPlacement } = require('../src/lib/mediapipe/footSegmenter.ts');
const {
  ACCURACY_TARGET,
  LENGTH_TOLERANCE_MM,
  computeValidationStats,
} = require('../src/lib/validation/stats.ts');

const EXPORT_SCHEMA = 'foot-measure-validation/v1';

// ─── PNG decoding (8-bit greyscale/RGB/RGBA, non-interlaced: canvas output) ─

function decodePngDataUrl(dataUrl) {
  const match = /^data:image\/png;base64,(.+)$/.exec(dataUrl ?? '');
  if (!match) throw new Error('frame is not a PNG data URL (re-export with images)');
  const buffer = Buffer.from(match[1], 'base64');
  if (buffer.readUInt32BE(0) !== 0x89504e47) throw new Error('invalid PNG signature');
  let offset = 8;
  let width = 0;
  let height = 0;
  let colourType = 0;
  const chunks = [];
  while (offset < buffer.length) {
    const length = buffer.readUInt32BE(offset);
    const type = buffer.toString('ascii', offset + 4, offset + 8);
    const data = buffer.subarray(offset + 8, offset + 8 + length);
    if (type === 'IHDR') {
      width = data.readUInt32BE(0);
      height = data.readUInt32BE(4);
      const bitDepth = data[8];
      colourType = data[9];
      if (bitDepth !== 8 || data[12] !== 0) throw new Error('only 8-bit non-interlaced PNG is supported');
    } else if (type === 'IDAT') {
      chunks.push(data);
    } else if (type === 'IEND') {
      break;
    }
    offset += 12 + length;
  }
  const channels = { 0: 1, 2: 3, 6: 4 }[colourType];
  if (!channels) throw new Error(`unsupported PNG colour type ${colourType}`);
  const raw = zlib.inflateSync(Buffer.concat(chunks));
  const stride = width * channels;
  const pixels = Buffer.alloc(stride * height);
  for (let y = 0; y < height; y++) {
    const filter = raw[y * (stride + 1)];
    const row = raw.subarray(y * (stride + 1) + 1, (y + 1) * (stride + 1));
    for (let x = 0; x < stride; x++) {
      const left = x >= channels ? pixels[y * stride + x - channels] : 0;
      const up = y > 0 ? pixels[(y - 1) * stride + x] : 0;
      const upLeft = y > 0 && x >= channels ? pixels[(y - 1) * stride + x - channels] : 0;
      let predictor = 0;
      if (filter === 1) predictor = left;
      else if (filter === 2) predictor = up;
      else if (filter === 3) predictor = (left + up) >> 1;
      else if (filter === 4) {
        const estimate = left + up - upLeft;
        const distanceLeft = Math.abs(estimate - left);
        const distanceUp = Math.abs(estimate - up);
        const distanceUpLeft = Math.abs(estimate - upLeft);
        predictor = distanceLeft <= distanceUp && distanceLeft <= distanceUpLeft
          ? left
          : distanceUp <= distanceUpLeft ? up : upLeft;
      }
      pixels[y * stride + x] = (row[x] + predictor) & 0xff;
    }
  }
  const frame = new cv.Mat(height, width, cv.CV_8UC4);
  for (let index = 0; index < width * height; index++) {
    const source = index * channels;
    const target = index * 4;
    if (channels === 1) {
      frame.data[target] = frame.data[target + 1] = frame.data[target + 2] = pixels[source];
    } else {
      frame.data[target] = pixels[source];
      frame.data[target + 1] = pixels[source + 1];
      frame.data[target + 2] = pixels[source + 2];
    }
    frame.data[target + 3] = 255;
  }
  return frame;
}

// ─── Masks from ml/validation_masks.py ─────────────────────────────────────

function loadModelMasks(masksDir) {
  if (!masksDir) return [];
  return fs.readdirSync(masksDir, { withFileTypes: true })
    .filter((entry) => entry.isDirectory() && fs.existsSync(path.join(masksDir, entry.name, 'index.json')))
    .map((entry) => {
      const directory = path.join(masksDir, entry.name);
      const index = JSON.parse(fs.readFileSync(path.join(directory, 'index.json'), 'utf8'));
      return { name: entry.name, directory, index };
    });
}

function readMask(model, recordId) {
  const item = model.index.records?.[recordId];
  if (!item) return null;
  const bytes = fs.readFileSync(path.join(model.directory, item.file));
  const size = model.index.size;
  if (bytes.length !== size * size * 4) throw new Error(`${model.name}/${item.file}: wrong size`);
  const data = new Float32Array(bytes.buffer, bytes.byteOffset, size * size).slice();
  return { data, width: size, height: size };
}

// ─── Re-measurement with the app pipeline ──────────────────────────────────

function measureRecord(fullFrame, fullCapture, mask) {
  // Frames above 720p are analysed as the phone does: a downscaled copy,
  // with the card read on the full-resolution frame.
  const size = analysisFrameSize(fullCapture.frameWidth, fullCapture.frameHeight);
  const scaleRect = (r) => (r ? { x: r.x / size.scale, y: r.y / size.scale, width: r.width / size.scale, height: r.height / size.scale } : null);
  let frame = fullFrame;
  let cardSource = null;
  const capture = { ...fullCapture };
  if (size.scale > 1.05) {
    frame = new cv.Mat();
    cv.resize(fullFrame, frame, new cv.Size(size.width, size.height), 0, 0, cv.INTER_AREA);
    cardSource = { image: fullFrame, originX: 0, originY: 0, scale: size.scale };
    capture.frameWidth = size.width;
    capture.frameHeight = size.height;
    capture.footRoi = scaleRect(fullCapture.footRoi);
    capture.cardGuide = scaleRect(fullCapture.cardGuide);
  }
  const roi = capture.footRoi;
  const placement = calculateLetterboxPlacement(roi.width, roi.height, mask.width);
  const rois = { footGuide: roi, footRoi: roi, cardGuide: capture.cardGuide };
  let analysis;
  try {
    analysis = analyzeFrame({
      src: frame,
      frameWidth: capture.frameWidth,
      frameHeight: capture.frameHeight,
      rois,
      segmentation: { mask, roi, placement },
      cardSource,
    });
  } finally {
    if (frame !== fullFrame) frame.delete();
  }
  // One still frame repeated: the tracker's median equals that frame's value,
  // but every per-sample gate the app applies still runs.
  const tracker = new FootTracker();
  const cardTracker = new CardTracker();
  let update = null;
  for (let index = 0; index < 8; index++) {
    const timestamp = 1000 + index * 100;
    const cardTracking = cardTracker.update(analysis.cardDetection, capture.frameWidth, capture.frameHeight, timestamp);
    const calibration = buildFrameCalibration(analysis.cardDetection, cardTracking, false, analysis.footOutsideGuide || analysis.heelHidden || analysis.noWall);
    update = tracker.update(analysis.footContour, calibration, timestamp);
  }
  const measurement = update?.measurement ?? null;
  const wallCue = analysis?.wallCue ?? null;
  if (measurement) return { lengthMm: measurement.lengthMm, widthMm: measurement.widthMm, reason: null, wallCue };
  return {
    lengthMm: null,
    widthMm: null,
    wallCue,
    reason: !analysis.cardDetection.measurementReady
      ? `card ${analysis.cardDetection.issue ?? 'not ready'}`
      : !analysis.footContour?.detected
        ? 'foot not found'
        : analysis.footOutsideGuide ? 'foot outside guide' : analysis.heelHidden ? 'heel hidden' : analysis.noWall ? 'no wall' : 'tracker rejected',
  };
}

function summarize(name, rows, perRecord) {
  const measured = rows.filter((row) => row.lengthMm !== null);
  const stats = computeValidationStats(measured.map((row) => ({
    measuredLengthMm: row.lengthMm,
    measuredWidthMm: row.widthMm,
    trueLengthMm: row.record.trueLengthMm,
    trueWidthMm: row.record.trueWidthMm,
  })));
  const pct = (value) => `${(value * 100).toFixed(1)}%`;
  console.log(
    `${name.padEnd(28)} measured ${String(measured.length).padStart(3)}/${rows.length}` +
      `  within ±${LENGTH_TOLERANCE_MM}mm ${pct(stats.withinToleranceRate).padStart(6)}` +
      ` (≥${pct(stats.withinToleranceLowerBound)} at 95% CI)` +
      `  size ${pct(stats.sizeMatchRate).padStart(6)}` +
      `  MAE ${stats.lengthMaeMm.toFixed(2)}  bias ${stats.lengthBiasMm >= 0 ? '+' : ''}${stats.lengthBiasMm.toFixed(2)}` +
      `  p95 ${stats.lengthP95AbsMm.toFixed(1)}` +
      (stats.widthCount ? `  width MAE ${stats.widthMaeMm.toFixed(1)}` : '')
  );
  if (perRecord) {
    for (const row of rows) {
      const label = `${row.record.id.slice(0, 8)} ${row.record.note ?? ''}`.trim();
      console.log(row.lengthMm === null
        ? `    ${label}: ✗ ${row.reason}`
        : `    ${label}: ${(row.lengthMm - row.record.trueLengthMm).toFixed(1)} mm`);
    }
  }
  return { name, stats, measured: measured.length, total: rows.length };
}

function main() {
  const exportPath = process.argv.slice(2).find((arg) => !arg.startsWith('--'));
  if (!exportPath) {
    console.error('usage: node scripts/evaluate-validation.cjs <export.json> [--masks=<dir>] [--per-record] [--check]');
    process.exit(2);
  }
  const masksDir = process.argv.find((arg) => arg.startsWith('--masks='))?.slice(8);
  const perRecord = process.argv.includes('--per-record');
  const exported = JSON.parse(fs.readFileSync(exportPath, 'utf8'));
  if (exported.schema !== EXPORT_SCHEMA) throw new Error(`expected schema ${EXPORT_SCHEMA}`);
  const records = exported.records ?? [];

  const results = [];
  results.push(summarize(
    'app (on the phone)',
    records.map((record) => ({ record, lengthMm: record.measuredLengthMm, widthMm: record.measuredWidthMm })),
    perRecord
  ));

  for (const model of loadModelMasks(masksDir)) {
    const rows = [];
    for (const record of records) {
      const capture = record.capture;
      if (!capture?.frameImage || !capture.footRoi) {
        rows.push({ record, lengthMm: null, widthMm: null, reason: 'no frame/ROI in export' });
        continue;
      }
      const mask = readMask(model, record.id);
      if (!mask) {
        rows.push({ record, lengthMm: null, widthMm: null, reason: 'no mask for record' });
        continue;
      }
      const frame = decodePngDataUrl(capture.frameImage);
      try {
        rows.push({ record, ...measureRecord(frame, capture, mask) });
      } finally {
        frame.delete();
      }
    }
    results.push(summarize(`model ${model.name}`, rows, perRecord));
  }

  if (process.argv.includes('--check')) {
    const best = results.reduce((first, second) =>
      second.stats.withinToleranceLowerBound > first.stats.withinToleranceLowerBound ? second : first
    );
    if (!(best.stats.withinToleranceLowerBound >= ACCURACY_TARGET && best.measured === best.total)) {
      console.error(`FAILED: no source proves ${ACCURACY_TARGET * 100}% within ±${LENGTH_TOLERANCE_MM} mm yet`);
      process.exit(1);
    }
    console.log(`${best.name} meets the target.`);
  }
}

if (require.main === module) main();
module.exports = { decodePngDataUrl, measureRecord };
