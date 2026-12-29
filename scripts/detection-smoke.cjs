/* eslint-disable @typescript-eslint/no-require-imports -- This smoke test installs a CommonJS TypeScript loader. */
const assert = require('node:assert/strict');
const crypto = require('node:crypto');
const fs = require('node:fs');
const Module = require('node:module');
const path = require('node:path');
const ts = require('typescript');

const projectRoot = path.resolve(__dirname, '..');
const originalResolveFilename = Module._resolveFilename;

// Load the real TypeScript detector modules without adding a test-only runner.
Module._resolveFilename = function resolveAlias(request, parent, isMain, options) {
  const resolvedRequest = request.startsWith('@/')
    ? path.join(projectRoot, 'src', request.slice(2))
    : request;
  return originalResolveFilename.call(this, resolvedRequest, parent, isMain, options);
};

require.extensions['.ts'] = function transpileTypeScript(module, filename) {
  const source = fs.readFileSync(filename, 'utf8');
  const output = ts.transpileModule(source, {
    compilerOptions: {
      module: ts.ModuleKind.CommonJS,
      target: ts.ScriptTarget.ES2020,
      esModuleInterop: true,
    },
    fileName: filename,
  }).outputText;
  module._compile(output, filename);
};

global.cv = require('opencv.js');

const { detectCard } = require('../src/lib/opencv/cardDetector.ts');
const {
  detectFootContour,
  detectFootContourFromModelMask,
} = require('../src/lib/opencv/footContour.ts');
const {
  calculateLetterboxPlacement,
} = require('../src/lib/mediapipe/footSegmenter.ts');
const {
  cardTrackingReference,
  FootTracker,
} = require('../src/lib/tracking/footTracker.ts');
const { CardTracker } = require('../src/lib/tracking/cardTracker.ts');
const TRACK = require('../src/constants/index.ts');
// Frame spacing that spans FOOT_TRACK_MIN_DURATION_MS over one full window.
const FRAME_MS = Math.ceil(TRACK.FOOT_TRACK_MIN_DURATION_MS / (TRACK.FOOT_TRACK_TARGET_SAMPLES - 1));
const {
  createCardHomography,
  distanceOnPlaneMm,
  refineCardHomographyWithCamera,
  transformPoint,
} = require('../src/lib/calculations/homography.ts');
const {
  estimateCameraCenter,
  measureFootAgainstWall,
  measureFootGeometry,
  wallReferenceFromCard,
} = require('../src/lib/calculations/footGeometry.ts');
const {
  buildMeasurementResult,
  buildMeasurementResultFromMillimeters,
  findShoeSizeEntry,
  recommendShoeSize,
} = require('../src/lib/calculations/dimensions.ts');
const { canCaptureMeasurement } = require('../src/lib/calculations/measurementPolicy.ts');
const {
  calculateDisplayGuideRects,
  calculateObjectCoverGeometry,
  displayRectToSource,
  sourcePointToDisplay,
} = require('../src/lib/camera/objectCover.ts');
const {
  CameraSetupError,
  classifyCameraError,
  stopMediaStream,
} = require('../src/lib/camera/mediaStream.ts');
const { copyFootMaskAndClose } = require('../src/lib/mediapipe/segmenterResult.ts');
const { MaskTemporalFilter } = require('../src/lib/mediapipe/maskTemporalFilter.ts');
const { FrameProcessingGate } = require('../src/lib/performance/frameProcessingGate.ts');

const WIDTH = 640;
const HEIGHT = 480;
const FALLBACK_ROI = {
  x: WIDTH * 0.08,
  y: HEIGHT * 0.04,
  width: WIDTH * 0.68,
  height: HEIGHT * 0.91,
};
const DISPLAY_GUIDES = calculateDisplayGuideRects(WIDTH, HEIGHT);
assert.ok(DISPLAY_GUIDES);
const CARD_TEST_GUIDE = {
  x: DISPLAY_GUIDES.card.x * WIDTH,
  y: DISPLAY_GUIDES.card.y * HEIGHT,
  width: DISPLAY_GUIDES.card.width * WIDTH,
  height: DISPLAY_GUIDES.card.height * HEIGHT,
};

function createFrame(red = 214, green = 214, blue = 214) {
  const frame = new cv.Mat(HEIGHT, WIDTH, cv.CV_8UC4);
  for (let index = 0; index < frame.data.length; index += 4) {
    frame.data[index] = red;
    frame.data[index + 1] = green;
    frame.data[index + 2] = blue;
    frame.data[index + 3] = 255;
  }
  return frame;
}

function setPixel(frame, x, y, colour) {
  const index = (y * WIDTH + x) * 4;
  frame.data[index] = colour[0];
  frame.data[index + 1] = colour[1];
  frame.data[index + 2] = colour[2];
  frame.data[index + 3] = 255;
}

function paintCard(frame, left, top, width, height) {
  const border = 4;
  for (let y = top; y < top + height; y++) {
    for (let x = left; x < left + width; x++) {
      const isBorder =
        x < left + border ||
        x >= left + width - border ||
        y < top + border ||
        y >= top + height - border;
      setPixel(frame, x, y, isBorder ? [35, 35, 35] : [248, 248, 248]);
    }
  }
}

function distanceToSegment(x, y, start, end) {
  const dx = end.x - start.x;
  const dy = end.y - start.y;
  const lengthSquared = dx * dx + dy * dy;
  const amount = lengthSquared === 0
    ? 0
    : Math.max(0, Math.min(1, ((x - start.x) * dx + (y - start.y) * dy) / lengthSquared));
  return Math.hypot(x - (start.x + amount * dx), y - (start.y + amount * dy));
}

function paintPolygonCard(frame, points) {
  const minimumX = Math.floor(Math.min(...points.map((point) => point.x)));
  const maximumX = Math.ceil(Math.max(...points.map((point) => point.x)));
  const minimumY = Math.floor(Math.min(...points.map((point) => point.y)));
  const maximumY = Math.ceil(Math.max(...points.map((point) => point.y)));

  for (let y = minimumY; y <= maximumY; y++) {
    for (let x = minimumX; x <= maximumX; x++) {
      const crosses = points.map((point, index) => {
        const next = points[(index + 1) % points.length];
        return (next.x - point.x) * (y - point.y) - (next.y - point.y) * (x - point.x);
      });
      const inside = crosses.every((value) => value >= 0) || crosses.every((value) => value <= 0);
      if (!inside) continue;
      const borderDistance = Math.min(
        ...points.map((point, index) =>
          distanceToSegment(x, y, point, points[(index + 1) % points.length])
        )
      );
      setPixel(frame, x, y, borderDistance <= 4 ? [35, 35, 35] : [248, 248, 248]);
    }
  }
}

function assertNear(actual, expected, tolerance, message) {
  assert.ok(
    Math.abs(actual - expected) <= tolerance,
    `${message}: expected ${expected} ± ${tolerance}, received ${actual}`
  );
}

function invertHomographyPoint(transform, point) {
  const [a, b, c, d, e, f, g, h, i] = transform.matrix;
  const determinant =
    a * (e * i - f * h) -
    b * (d * i - f * g) +
    c * (d * h - e * g);
  assert.ok(Math.abs(determinant) > 1e-12, 'fixture homography must be invertible');
  const inverse = [
    (e * i - f * h) / determinant,
    (c * h - b * i) / determinant,
    (b * f - c * e) / determinant,
    (f * g - d * i) / determinant,
    (a * i - c * g) / determinant,
    (c * d - a * f) / determinant,
    (d * h - e * g) / determinant,
    (b * g - a * h) / determinant,
    (a * e - b * d) / determinant,
  ];
  const denominator = inverse[6] * point.x + inverse[7] * point.y + inverse[8];
  assert.ok(Math.abs(denominator) > 1e-12, 'fixture point must not lie on projective horizon');
  return {
    x: (inverse[0] * point.x + inverse[1] * point.y + inverse[2]) / denominator,
    y: (inverse[3] * point.x + inverse[4] * point.y + inverse[5]) / denominator,
  };
}

// Independent plane-to-image fixture transform. Production code only solves
// the reverse image-to-plane mapping and does not use these coefficients.
function projectKnownPlanePoint(point) {
  const denominator = 1 + 0.0008 * point.x + 0.0005 * point.y;
  return {
    x: (2.7 * point.x + 0.25 * point.y + 800) / denominator,
    y: (0.12 * point.x + 2.5 * point.y + 300) / denominator,
  };
}

function rotateAndTranslate(point, angleRad, center) {
  const cosine = Math.cos(angleRad);
  const sine = Math.sin(angleRad);
  return {
    x: center.x + point.x * cosine - point.y * sine,
    y: center.y + point.x * sine + point.y * cosine,
  };
}

function syntheticFootWidth(normalizedPosition, widthMm) {
  if (normalizedPosition <= 0.08) return widthMm * (0.38 + normalizedPosition * 3.5);
  if (normalizedPosition <= 0.32) {
    return widthMm * (0.66 + ((normalizedPosition - 0.08) / 0.24) * 0.34);
  }
  if (normalizedPosition <= 0.82) return widthMm;
  return widthMm * Math.max(0, (1 - normalizedPosition) / 0.18);
}

function createSyntheticFootPoints({
  lengthMm = 260,
  widthMm = 100,
  angleDeg = 0,
  center = { x: 280, y: 220 },
  project = (point) => point,
  addEndOutliers = false,
  asymmetryMm = 0,
} = {}) {
  const angleRad = (angleDeg * Math.PI) / 180;
  const top = [];
  const bottom = [];
  const sampleCount = 360;
  for (let index = 0; index <= sampleCount; index++) {
    const amount = index / sampleCount;
    const major = -lengthMm / 2 + amount * lengthMm;
    const isEndOutlier = addEndOutliers && [0.025, 0.05, 0.95, 0.975]
      .some((target) => Math.abs(amount - target) < 1 / sampleCount / 2);
    const halfWidth = isEndOutlier
      ? widthMm * 0.9
      : syntheticFootWidth(amount, widthMm) / 2;
    const centerOffset = asymmetryMm * Math.sin(amount * Math.PI * 2);
    top.push(project(rotateAndTranslate({ x: major, y: centerOffset + halfWidth }, angleRad, center)));
    bottom.push(project(rotateAndTranslate({ x: major, y: centerOffset - halfWidth }, angleRad, center)));
  }

  return [...top, ...bottom.reverse()];
}

function paintFoot(frame) {
  for (let y = 70; y < 430; y++) {
    for (let x = 150; x < 370; x++) {
      const body = ((x - 260) / 58) ** 2 + ((y - 270) / 140) ** 2 <= 1;
      const forefoot = ((x - 258) / 70) ** 2 + ((y - 145) / 62) ** 2 <= 1;
      const heel = ((x - 260) / 42) ** 2 + ((y - 390) / 45) ** 2 <= 1;
      if (body || forefoot || heel) setPixel(frame, x, y, [188, 126, 94]);
    }
  }
}

function testLandscapeCardAndFoot() {
  const frame = createFrame();
  try {
    paintFoot(frame);
    paintCard(frame, 495, 350, 110, 69);
    const card = detectCard(frame, WIDTH, HEIGHT, { guideRect: CARD_TEST_GUIDE });
    assert.equal(card.detected, true, 'landscape card should be detected');
    assert.ok(card.confidence >= 0.5, `card confidence was ${card.confidence}`);
    assert.equal(card.measurementReady, true, `landscape card issue was ${card.issue}`);

    const foot = detectFootContour(frame, FALLBACK_ROI, WIDTH, HEIGHT, card.corners);
    assert.equal(foot.detected, true, 'foot silhouette should be detected');
    assert.ok(foot.lengthPx > 220 && foot.lengthPx < 380, `foot length was ${foot.lengthPx}`);
    assert.ok(foot.widthPx > 80 && foot.widthPx < 190, `foot width was ${foot.widthPx}`);
  } finally {
    frame.delete();
  }
}

function testPortraitCardScale() {
  const frame = createFrame(205, 205, 205);
  try {
    paintCard(frame, 505, 280, 64, 102);
    const card = detectCard(frame, WIDTH, HEIGHT, { guideRect: CARD_TEST_GUIDE });
    assert.equal(card.detected, true, 'portrait card should be detected');
    assert.ok(card.ppm > 0.7 && card.ppm < 2, `portrait card PPM was ${card.ppm}`);
    assert.equal(card.measurementReady, true, `portrait card issue was ${card.issue}`);
  } finally {
    frame.delete();
  }
}

function testRotatedCard() {
  const frame = createFrame(202, 202, 202);
  try {
    paintPolygonCard(frame, [
      { x: 490, y: 305 },
      { x: 594, y: 335 },
      { x: 575, y: 400 },
      { x: 471, y: 370 },
    ]);
    const card = detectCard(frame, WIDTH, HEIGHT, { guideRect: CARD_TEST_GUIDE });
    assert.equal(card.detected, true, 'rotated card should be detected');
    assert.ok(card.confidence >= 0.5, `rotated card confidence was ${card.confidence}`);
  } finally {
    frame.delete();
  }
}

function testPerspectiveCardDetection() {
  const frame = createFrame(202, 202, 202);
  try {
    paintPolygonCard(frame, [
      { x: 478, y: 304 },
      { x: 597, y: 326 },
      { x: 574, y: 397 },
      { x: 469, y: 372 },
    ]);
    const card = detectCard(frame, WIDTH, HEIGHT, { guideRect: CARD_TEST_GUIDE });
    assert.equal(card.detected, true, 'mild perspective card should be detected');
    assert.ok(card.homography, 'detected perspective card should expose a homography');
    assert.ok(card.perspectiveScore >= 0.62, `perspective score was ${card.perspectiveScore}`);
    assert.equal(card.measurementReady, true, `perspective card issue was ${card.issue}`);
  } finally {
    frame.delete();
  }
}

function testWrongAspectRectangleRejected() {
  const squareFrame = createFrame(208, 208, 208);
  const stripFrame = createFrame(208, 208, 208);
  try {
    paintCard(squareFrame, 485, 320, 92, 92);
    paintCard(stripFrame, 460, 340, 155, 42);
    assert.equal(
      detectCard(squareFrame, WIDTH, HEIGHT).detected,
      false,
      'a square object must not be accepted as an ID-1 card'
    );
    assert.equal(
      detectCard(stripFrame, WIDTH, HEIGHT).detected,
      false,
      'a long rectangular object must not be accepted as an ID-1 card'
    );
  } finally {
    squareFrame.delete();
    stripFrame.delete();
  }
}

function testReferenceCardMeasurementGates() {
  const outsideFrame = createFrame(208, 208, 208);
  const smallFrame = createFrame(208, 208, 208);
  const largeFrame = createFrame(208, 208, 208);
  try {
    paintCard(outsideFrame, 100, 340, 110, 69);
    const outside = detectCard(outsideFrame, WIDTH, HEIGHT, { guideRect: CARD_TEST_GUIDE });
    assert.equal(outside.detected, true, 'an ID-1-shaped non-card rectangle may be located geometrically');
    assert.equal(outside.measurementReady, false, 'an object outside the visible card zone must not measure');
    assert.equal(outside.issue, 'outside-guide');

    paintCard(smallFrame, 515, 360, 60, 38);
    const small = detectCard(smallFrame, WIDTH, HEIGHT, { guideRect: CARD_TEST_GUIDE });
    assert.equal(small.detected, true, 'a small reference candidate should still provide guidance');
    assert.equal(small.measurementReady, false);
    assert.equal(small.issue, 'too-small');

    paintCard(largeFrame, 120, 100, 300, 189);
    const large = detectCard(largeFrame, WIDTH, HEIGHT);
    assert.equal(large.detected, true, 'a large reference candidate should still provide guidance');
    assert.equal(large.measurementReady, false);
    assert.equal(large.issue, 'too-large');
  } finally {
    outsideFrame.delete();
    smallFrame.delete();
    largeFrame.delete();
  }
}

function testLandscapePortraitAndPerspectiveHomography() {
  const landscapeCorners = [
    { x: 100, y: 80 },
    { x: 271.2, y: 80 },
    { x: 271.2, y: 187.96 },
    { x: 100, y: 187.96 },
  ];
  const landscape = createCardHomography(landscapeCorners);
  assert.ok(landscape, 'landscape card should create a homography');
  assert.equal(landscape.cardOrientation, 'landscape');
  assertNear(distanceOnPlaneMm(landscape, landscapeCorners[0], landscapeCorners[1]), 85.6, 1e-6, 'landscape long edge');
  assertNear(distanceOnPlaneMm(landscape, landscapeCorners[1], landscapeCorners[2]), 53.98, 1e-6, 'landscape short edge');

  const portraitCorners = [
    { x: 320, y: 60 },
    { x: 427.96, y: 60 },
    { x: 427.96, y: 231.2 },
    { x: 320, y: 231.2 },
  ];
  const portrait = createCardHomography(portraitCorners);
  assert.ok(portrait, 'portrait card should create a homography');
  assert.equal(portrait.cardOrientation, 'portrait');
  assertNear(distanceOnPlaneMm(portrait, portraitCorners[0], portraitCorners[1]), 53.98, 1e-6, 'portrait short edge');
  assertNear(distanceOnPlaneMm(portrait, portraitCorners[1], portraitCorners[2]), 85.6, 1e-6, 'portrait long edge');

  const perspectiveCorners = [
    { x: 0, y: 0 },
    { x: 85.6, y: 0 },
    { x: 85.6, y: 53.98 },
    { x: 0, y: 53.98 },
  ].map(projectKnownPlanePoint);
  const perspective = createCardHomography(perspectiveCorners);
  assert.ok(perspective, 'perspective card should create a homography');
  const firstPlanePoint = { x: -180, y: 24 };
  const secondPlanePoint = { x: 80, y: 24 };
  const firstImagePoint = projectKnownPlanePoint(firstPlanePoint);
  const secondImagePoint = projectKnownPlanePoint(secondPlanePoint);
  assertNear(
    distanceOnPlaneMm(perspective, firstImagePoint, secondImagePoint),
    260,
    1e-6,
    'perspective-corrected plane distance'
  );
  const reprojected = transformPoint(perspective, firstImagePoint);
  assert.ok(reprojected);
  assertNear(reprojected.x, firstPlanePoint.x, 1e-6, 'perspective round-trip x');
  assertNear(reprojected.y, firstPlanePoint.y, 1e-6, 'perspective round-trip y');

  assert.equal(createCardHomography(null), null);
  assert.equal(createCardHomography([{ x: 0, y: 0 }, { x: 1, y: 0 }, { x: 2, y: 0 }, { x: 3, y: 0 }]), null);
  assert.equal(createCardHomography([{ x: 0, y: 0 }, { x: Number.NaN, y: 0 }, { x: 2, y: 2 }, { x: 0, y: 2 }]), null);
}

const syntheticLengthErrors = [];
const syntheticWidthErrors = [];

function recordGeometryError(result, expectedLengthMm, expectedWidthMm, homography = null) {
  assert.equal(result.detected, true, 'synthetic foot should produce valid geometry');
  assert.ok(result.heelPoint && result.toePoint && result.widestPoints);
  const lengthMm = homography
    ? distanceOnPlaneMm(homography, result.heelPoint, result.toePoint)
    : result.lengthPx;
  const widthMm = homography
    ? distanceOnPlaneMm(homography, result.widestPoints[0], result.widestPoints[1])
    : result.widthPx;
  assert.ok(lengthMm && widthMm);
  syntheticLengthErrors.push(Math.abs(lengthMm - expectedLengthMm));
  syntheticWidthErrors.push(Math.abs(widthMm - expectedWidthMm));
  return { lengthMm, widthMm };
}

function testRotatedFootAndPerpendicularWidth() {
  for (const angleDeg of [0, 25, 57, 90, 133]) {
    const result = measureFootGeometry(createSyntheticFootPoints({ angleDeg }));
    const measured = recordGeometryError(result, 260, 100);
    assertNear(measured.lengthMm, 260, 2, `rotated foot length at ${angleDeg}°`);
    assertNear(measured.widthMm, 100, 3, `rotated foot width at ${angleDeg}°`);

    const lengthVector = {
      x: result.toePoint.x - result.heelPoint.x,
      y: result.toePoint.y - result.heelPoint.y,
    };
    const widthVector = {
      x: result.widestPoints[1].x - result.widestPoints[0].x,
      y: result.widestPoints[1].y - result.widestPoints[0].y,
    };
    const cosine = Math.abs(
      (lengthVector.x * widthVector.x + lengthVector.y * widthVector.y) /
      (Math.hypot(lengthVector.x, lengthVector.y) * Math.hypot(widthVector.x, widthVector.y))
    );
    assert.ok(cosine < 0.08, `width should be perpendicular at ${angleDeg}°; |cos|=${cosine}`);
  }

  const robustResult = measureFootGeometry(createSyntheticFootPoints({
    angleDeg: 41,
    addEndOutliers: true,
  }));
  const robust = recordGeometryError(robustResult, 260, 100);
  assertNear(robust.widthMm, 100, 4, 'toe/heel outliers must not inflate representative width');

  const curvedResult = measureFootGeometry(createSyntheticFootPoints({
    angleDeg: 33,
    asymmetryMm: 12,
  }));
  const curved = recordGeometryError(curvedResult, 260, 100);
  assertNear(curved.widthMm, 100, 4, 'curved asymmetric sides should use one perpendicular section');

  const unnatural = measureFootGeometry(createSyntheticFootPoints({ widthMm: 180 }));
  assert.equal(unnatural.detected, false, 'an implausibly wide contour must fail geometry validation');
}

function testPerspectiveCorrectedFootFixture() {
  const cardCorners = [
    { x: 0, y: 0 },
    { x: 85.6, y: 0 },
    { x: 85.6, y: 53.98 },
    { x: 0, y: 53.98 },
  ].map(projectKnownPlanePoint);
  const homography = createCardHomography(cardCorners);
  assert.ok(homography);
  const imagePoints = createSyntheticFootPoints({
    lengthMm: 265,
    widthMm: 102,
    angleDeg: 18,
    center: { x: -115, y: 80 },
    project: projectKnownPlanePoint,
  });
  const result = measureFootGeometry(imagePoints, homography);
  const measured = recordGeometryError(result, 265, 102, homography);
  assertNear(measured.lengthMm, 265, 2, 'homography-corrected foot length');
  assertNear(measured.widthMm, 102, 3, 'homography-corrected foot width');

  const cornerNoise = [
    { x: 1.1, y: -0.7 },
    { x: -0.8, y: 0.9 },
    { x: 0.7, y: 1.0 },
    { x: -1.0, y: -0.6 },
  ];
  const noisyHomography = createCardHomography(cardCorners.map((point, index) => ({
    x: point.x + cornerNoise[index].x,
    y: point.y + cornerNoise[index].y,
  })));
  assert.ok(noisyHomography);
  const noisyResult = measureFootGeometry(imagePoints, noisyHomography);
  const noisyMeasured = recordGeometryError(noisyResult, 265, 102, noisyHomography);
  assertNear(noisyMeasured.lengthMm, 265, 5, 'small card-corner noise length');
  assertNear(noisyMeasured.widthMm, 102, 6, 'small card-corner noise width');
}

function testBlankFrame() {
  const frame = createFrame();
  try {
    const card = detectCard(frame, WIDTH, HEIGHT);
    const foot = detectFootContour(frame, FALLBACK_ROI, WIDTH, HEIGHT);
    assert.equal(card.detected, false, 'blank frame must not contain a card');
    assert.equal(foot.detected, false, 'blank frame must not contain a foot');
  } finally {
    frame.delete();
  }
}

function testLetterboxGeometryAndModelMask() {
  assert.deepEqual(calculateLetterboxPlacement(200, 400, 384), {
    x: 96,
    y: 0,
    width: 192,
    height: 384,
    targetSize: 384,
  });
  assert.deepEqual(calculateLetterboxPlacement(400, 200, 384), {
    x: 0,
    y: 96,
    width: 384,
    height: 192,
    targetSize: 384,
  });

  const placement = calculateLetterboxPlacement(FALLBACK_ROI.width, FALLBACK_ROI.height, 384);
  for (const angleDeg of [0, 45, 90]) {
    const data = new Float32Array(384 * 384);
    const angle = (angleDeg * Math.PI) / 180;
    const cosine = Math.cos(angle);
    const sine = Math.sin(angle);
    for (let maskY = placement.y; maskY < placement.y + placement.height; maskY++) {
      for (let maskX = placement.x; maskX < placement.x + placement.width; maskX++) {
        const rotatedX = ((maskX - placement.x) / placement.width) * FALLBACK_ROI.width;
        const rotatedY = ((maskY - placement.y) / placement.height) * FALLBACK_ROI.height;
        const deltaX = rotatedX - 215;
        const deltaY = rotatedY - 230;
        const localX = 215 + deltaX * cosine + deltaY * sine;
        const localY = 230 - deltaX * sine + deltaY * cosine;
        const body = ((localX - 215) / 58) ** 2 + ((localY - 230) / 140) ** 2 <= 1;
        const forefoot = ((localX - 215) / 70) ** 2 + ((localY - 105) / 58) ** 2 <= 1;
        const heel = ((localX - 215) / 42) ** 2 + ((localY - 365) / 42) ** 2 <= 1;
        if (body || forefoot || heel) data[maskY * 384 + maskX] = 0.98;
      }
    }

    const result = detectFootContourFromModelMask(
      { data, width: 384, height: 384 },
      FALLBACK_ROI,
      placement,
      WIDTH,
      HEIGHT,
      0.5
    );
    assert.equal(result.detected, true, `model mask rotated ${angleDeg}° should produce a foot contour`);
    assert.ok(result.lengthPx > 240 && result.lengthPx < 380, `model length at ${angleDeg}° was ${result.lengthPx}`);
    assert.ok(result.widthPx > 80 && result.widthPx < 190, `model width at ${angleDeg}° was ${result.widthPx}`);
  }

  // A face or head the segmenter marks as skin is round (aspect ~1.3) and
  // must not be accepted as a foot, even with a confident mask.
  const faceData = new Float32Array(384 * 384);
  for (let maskY = placement.y; maskY < placement.y + placement.height; maskY++) {
    for (let maskX = placement.x; maskX < placement.x + placement.width; maskX++) {
      const x = ((maskX - placement.x) / placement.width) * FALLBACK_ROI.width;
      const y = ((maskY - placement.y) / placement.height) * FALLBACK_ROI.height;
      if (((x - 215) / 110) ** 2 + ((y - 230) / 140) ** 2 <= 1) faceData[maskY * 384 + maskX] = 0.98;
    }
  }
  const face = detectFootContourFromModelMask(
    { data: faceData, width: 384, height: 384 },
    FALLBACK_ROI,
    placement,
    WIDTH,
    HEIGHT,
    0.5
  );
  assert.equal(face.detected, false, 'a round face-like model mask must be rejected');
}

// Card scale error multiplies every foot measurement, so detected corners must
// sit on the physical card outline, not on the dilated edge band around it.
function testCardCornerSubpixelAccuracy() {
  const frameWidth = 1280;
  const frameHeight = 720;
  const cases = [
    { name: 'light card on grey floor', floor: [120, 120, 120], card: [235, 235, 235], border: null },
    { name: 'dark card on light floor', floor: [200, 190, 180], card: [60, 60, 140], border: null },
    { name: 'card with dark printed border', floor: [214, 214, 214], card: [248, 248, 248], border: [35, 35, 35] },
  ];
  for (const { name, floor, card, border } of cases) {
    const left = 900;
    const top = 450;
    const cardWidth = 180;
    const cardHeight = 113;
    const frame = new cv.Mat(frameHeight, frameWidth, cv.CV_8UC4);
    try {
      for (let y = 0; y < frameHeight; y++) {
        for (let x = 0; x < frameWidth; x++) {
          const inside = x >= left && x < left + cardWidth && y >= top && y < top + cardHeight;
          const onBorder = inside && border && (
            x < left + 5 || x >= left + cardWidth - 5 || y < top + 5 || y >= top + cardHeight - 5
          );
          const colour = onBorder ? border : inside ? card : floor;
          const index = (y * frameWidth + x) * 4;
          frame.data[index] = colour[0];
          frame.data[index + 1] = colour[1];
          frame.data[index + 2] = colour[2];
          frame.data[index + 3] = 255;
        }
      }
      const result = detectCard(frame, frameWidth, frameHeight);
      assert.equal(result.detected, true, `${name}: card should be detected`);
      assert.equal(result.measurementReady, true, `${name}: issue was ${result.issue}`);
      // Pixel centres are integers, so the card outline lies on half-pixels.
      const expected = [
        { x: left - 0.5, y: top - 0.5 },
        { x: left + cardWidth - 0.5, y: top - 0.5 },
        { x: left + cardWidth - 0.5, y: top + cardHeight - 0.5 },
        { x: left - 0.5, y: top + cardHeight - 0.5 },
      ];
      result.corners.forEach((corner, index) => {
        const error = Math.hypot(corner.x - expected[index].x, corner.y - expected[index].y);
        assert.ok(error <= 0.5, `${name}: corner ${index} off by ${error.toFixed(2)} px`);
      });
      const footMm = distanceOnPlaneMm(
        result.homography,
        { x: 50, y: 50 },
        { x: 50 + (260 * cardWidth) / 85.6, y: 50 }
      );
      assertNear(footMm, 260, 1, `${name}: 260 mm reference through card homography`);
    } finally {
      frame.delete();
    }
  }
}

// Phone test, 2026-12-08: a card back (white with a dark magnetic stripe) on
// white tiles was never found. Grout lines merge with the card outline and
// the stripe splits its interior, so no closed card-shaped contour exists;
// the guided straight-edge search must still find and measure it.
function testFaintCardBackOnTiles() {
  const frameWidth = 720;
  const frameHeight = 1280;
  const guide = { x: frameWidth * 0.72, y: frameHeight * 0.7, width: frameWidth * 0.24, height: frameWidth * 0.24 };
  const card = { left: Math.round(guide.x + 12), top: Math.round(guide.y + 40), width: 137, height: 86 };
  // Brightness steps of 25 and 15 grey levels, no edge shadow. Weaker steps
  // need the slight shadow a real card casts and are not asserted here.
  for (const contrast of [25, 15]) {
    let seed = contrast;
    const random = () => ((seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff);
    const raw = new cv.Mat(frameHeight, frameWidth, cv.CV_8UC4);
    const frame = new cv.Mat();
    try {
      for (let y = 0; y < frameHeight; y++) {
        for (let x = 0; x < frameWidth; x++) {
          let value = 222 + (x % 160 < 2 || y % 160 < 2 ? -25 : 0);
          const inside = x >= card.left && x < card.left + card.width && y >= card.top && y < card.top + card.height;
          if (inside) {
            const stripe = y >= card.top + card.height * 0.62 && y < card.top + card.height * 0.8;
            value = stripe ? 40 : 222 + contrast;
          }
          value += (random() - 0.5) * 8;
          const index = (y * frameWidth + x) * 4;
          raw.data[index] = raw.data[index + 1] = raw.data[index + 2] = Math.max(0, Math.min(255, value));
          raw.data[index + 3] = 255;
        }
      }
      cv.GaussianBlur(raw, frame, new cv.Size(3, 3), 0);
      const result = detectCard(frame, frameWidth, frameHeight, { guideRect: guide });
      assert.equal(result.measurementReady, true, `contrast ${contrast}: card issue was ${result.issue}`);
      assertNear(result.widthPx, card.width, 1, `contrast ${contrast}: card width`);
      assertNear(result.heightPx, card.height, 1, `contrast ${contrast}: card height`);
    } finally {
      raw.delete();
      frame.delete();
    }
  }
}

// Model edges must keep sub-mask-pixel position after upsampling to the ROI.
/** Pinhole camera looking down at the floor (z = 0), slightly tilted. */
function createTestCamera({ focal = 960, height = 560, pitchDeg = 4, rollDeg = -3, x = 0, y = 0 } = {}) {
  const pitch = (pitchDeg * Math.PI) / 180;
  const roll = (rollDeg * Math.PI) / 180;
  // Rows of R (world -> camera); camera looks along -z with image y = -world y.
  const rx = [[1, 0, 0], [0, Math.cos(pitch), -Math.sin(pitch)], [0, Math.sin(pitch), Math.cos(pitch)]];
  const ry = [[Math.cos(roll), 0, Math.sin(roll)], [0, 1, 0], [-Math.sin(roll), 0, Math.cos(roll)]];
  const base = [[1, 0, 0], [0, -1, 0], [0, 0, -1]];
  const mul = (a, b) => a.map((row) => [0, 1, 2].map((c) => row[0] * b[0][c] + row[1] * b[1][c] + row[2] * b[2][c]));
  const rotation = mul(ry, mul(rx, base));
  return {
    center: [x, y, height],
    project([px, py, pz]) {
      const d = [px - x, py - y, pz - height];
      const c = rotation.map((row) => row[0] * d[0] + row[1] * d[1] + row[2] * d[2]);
      return { x: (focal * c[0]) / c[2] + 359.5, y: (focal * c[1]) / c[2] + 639.5 };
    },
  };
}

function testValidationStats() {
  const { computeValidationStats, wilsonLowerBound } = require('../src/lib/validation/stats.ts');
  const samples = [
    { measuredLengthMm: 256.1, measuredWidthMm: 101, trueLengthMm: 255, trueWidthMm: 100 },
    { measuredLengthMm: 251.0, measuredWidthMm: 97, trueLengthMm: 255, trueWidthMm: null },
    { measuredLengthMm: 240.4, measuredWidthMm: 95, trueLengthMm: 241, trueWidthMm: 96 },
    { measuredLengthMm: 999, measuredWidthMm: 1, trueLengthMm: 50, trueWidthMm: null }, // invalid truth
  ];
  const stats = computeValidationStats(samples);
  assert.equal(stats.count, 3, 'samples with an implausible true length are ignored');
  assert.ok(Math.abs(stats.withinToleranceRate - 2 / 3) < 1e-9);
  assert.ok(Math.abs(stats.lengthBiasMm - (1.1 - 4 - 0.6) / 3) < 1e-9);
  assert.equal(stats.widthCount, 2);
  assert.ok(Math.abs(stats.widthMaeMm - 1) < 1e-9);
  // Covering rule: 256.1 mm needs the 260 size and 251 mm fits the 250 size,
  // so only the 240.4/241 pair lands on the true size.
  assert.ok(Math.abs(stats.sizeMatchRate - 1 / 3) < 1e-9, 'size match follows the covering rule');
  assert.equal(stats.meetsTarget, false, 'three samples can never prove 95%');
  assert.ok(wilsonLowerBound(60, 60) < 0.95 && wilsonLowerBound(80, 80) >= 0.95,
    'about 75+ all-passing measurements are needed to prove 95%');
}

function testCameraConstrainedHomography() {
  // Card corners with +/-0.3 px noise. A free 8-parameter homography bends
  // its perspective terms to fit that noise; 250 mm away from the card that
  // is millimetres. The pose-constrained fit must stay well below that.
  const camera = createTestCamera();
  const card = [[100, 0], [185.6, 0], [185.6, 53.98], [100, 53.98]];
  const noise = [[0.3, -0.2], [-0.3, 0.25], [0.2, 0.3], [-0.25, -0.3]];
  const imageCorners = card.map((point, index) => {
    const projected = camera.project([point[0], point[1], 0]);
    return { x: projected.x + noise[index][0], y: projected.y + noise[index][1] };
  });
  // Order TL, TR, BR, BL in the image (world y up = image up).
  const ordered = [imageCorners[3], imageCorners[2], imageCorners[1], imageCorners[0]];
  const free = createCardHomography(ordered);
  assert.ok(free, 'noisy card corners must still give a homography');
  const refined = refineCardHomographyWithCamera(free, ordered, 720, 1280, 1000);
  const heel = camera.project([0, 0, 0]);
  const toe = camera.project([0, 260, 0]);
  const freeError = Math.abs(distanceOnPlaneMm(free, heel, toe) - 260);
  const refinedError = Math.abs(distanceOnPlaneMm(refined, heel, toe) - 260);
  assert.ok(
    refinedError < 0.6 && refinedError < freeError,
    `camera-constrained homography error ${refinedError.toFixed(2)} mm (free ${freeError.toFixed(2)} mm)`
  );
  // A card that no pinhole camera could produce is left untouched.
  const skewed = ordered.map((point, index) => (index === 1 ? { x: point.x + 6, y: point.y - 4 } : point));
  const skewedFree = createCardHomography(skewed);
  assert.deepEqual(refineCardHomographyWithCamera(skewedFree, skewed, 720, 1280, 1000), skewedFree);
}

// A white card back on cream tile is about as bright as the tile; only its
// colour differs. Its magnetic stripe and printed box have far stronger edges
// than its outline, so the colour path must find and size the outline.
function testWhiteCardBackOnCreamTile() {
  const frameWidth = 720;
  const frameHeight = 1280;
  const guide = { x: 495, y: 885, width: 174, height: 174 };
  const card = { left: 507, top: 962, width: 150, height: 95 };
  let seed = 7;
  const random = () => ((seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff);
  const raw = new cv.Mat(frameHeight, frameWidth, cv.CV_8UC4);
  const frame = new cv.Mat();
  try {
    for (let y = 0; y < frameHeight; y++) {
      for (let x = 0; x < frameWidth; x++) {
        // Cream tile with a lighting gradient and grout every 180 px.
        const light = 0.9 + 0.15 * (y / frameHeight);
        let rgb = (x % 180 < 6 || y % 180 < 6) ? [150, 148, 118] : [200 * light, 202 * light, 176 * light];
        const cx = x - card.left;
        const cy = y - card.top;
        if (cx >= 0 && cx < card.width && cy >= 0 && cy < card.height) {
          rgb = [182, 196, 199];
          if (cy >= 4 && cy < 20) rgb = [18, 20, 24]; // magnetic stripe near the wall-far edge
          const inBox = cx >= 8 && cx < card.width - 8 && cy >= 62 && cy < card.height - 6;
          const onBox = inBox && (cx < 10 || cx >= card.width - 10 || cy < 64 || cy >= card.height - 8);
          if (onBox) rgb = [120, 128, 130];
        }
        const index = (y * frameWidth + x) * 4;
        for (let channel = 0; channel < 3; channel++) {
          raw.data[index + channel] = Math.max(0, Math.min(255, rgb[channel] + (random() - 0.5) * 6));
        }
        raw.data[index + 3] = 255;
      }
    }
    cv.GaussianBlur(raw, frame, new cv.Size(3, 3), 0);
    const result = detectCard(frame, frameWidth, frameHeight, { guideRect: guide });
    assert.equal(result.measurementReady, true, `white card on cream tile: issue ${result.issue}`);
    assertNear(result.widthPx, card.width, 1.2, 'white card on cream tile: width');
    assertNear(result.heightPx, card.height, 1.2, 'white card on cream tile: height');
  } finally {
    raw.delete();
    frame.delete();
  }
}

// The phone runs detection on its main thread: a frame with no card (the
// costliest case, every fallback runs) must stay far from freezing the page.
// A large-kernel morphology pass once took 40 s per frame here.
function testNoCardFrameIsFast() {
  const frameWidth = 720;
  const frameHeight = 1280;
  const guide = { x: 495, y: 885, width: 174, height: 174 };
  let seed = 11;
  const random = () => ((seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff);
  const frame = new cv.Mat(frameHeight, frameWidth, cv.CV_8UC4);
  try {
    for (let y = 0; y < frameHeight; y++) {
      for (let x = 0; x < frameWidth; x++) {
        const grout = x % 180 < 5 || y % 180 < 5;
        const glare = Math.hypot(x - 560, y - 1000) < 70 ? 40 : 0;
        const index = (y * frameWidth + x) * 4;
        const base = [grout ? 150 : 200, grout ? 148 : 202, grout ? 118 : 176];
        for (let c = 0; c < 3; c++) frame.data[index + c] = Math.min(255, base[c] + glare + (random() - 0.5) * 8);
        frame.data[index + 3] = 255;
      }
    }
    detectCard(frame, frameWidth, frameHeight, { guideRect: guide });
    const started = Date.now();
    const result = detectCard(frame, frameWidth, frameHeight, { guideRect: guide });
    const elapsed = Date.now() - started;
    assert.equal(result.measurementReady, false, 'no card means nothing to measure');
    assert.ok(elapsed < 1500, `no-card frame took ${elapsed} ms (every fallback, desktop); a phone is several times slower`);
  } finally {
    frame.delete();
  }
}

function testTiltPriorStabilizesCornerNoise() {
  const { tiltPriorFromAngles } = require('../src/lib/sensors/deviceTilt.ts');
  const { LEVEL_TILT_PRIOR } = require('../src/lib/pipeline/analyzeFrame.ts');
  const flat = tiltPriorFromAngles(0, 0);
  assertNear(flat.down[2], 1, 1e-9, 'a flat phone looks straight down');
  const raised = tiltPriorFromAngles(10, 0);
  assert.ok(raised.down[1] > 0.17, 'raising the top of the phone moves the floor point down the image');

  // Level camera, but card corners off by 1-1.5 px in a trapezoid pattern:
  // a free pose reads that as several degrees of tilt, which 250 mm from the
  // card is many millimetres. A level or gravity prior holds it.
  const camera = createTestCamera({ pitchDeg: 0, rollDeg: 0 });
  const card = [[100, 0], [185.6, 0], [185.6, 53.98], [100, 53.98]];
  const noise = [[-1.2, 0.4], [1.3, -0.3], [-0.8, 0.5], [0.9, -0.4]];
  const imageCorners = card.map((point, index) => {
    const projected = camera.project([point[0], point[1], 0]);
    return { x: projected.x + noise[index][0], y: projected.y + noise[index][1] };
  });
  const ordered = [imageCorners[3], imageCorners[2], imageCorners[1], imageCorners[0]];
  const free = createCardHomography(ordered);
  const heel = camera.project([0, 0, 0]);
  const toe = camera.project([0, 260, 0]);
  const errorWith = (prior) => Math.abs(
    distanceOnPlaneMm(refineCardHomographyWithCamera(free, ordered, 720, 1280, 960, 2, prior), heel, toe) - 260
  );
  const unconstrained = errorWith(null);
  const level = errorWith(LEVEL_TILT_PRIOR);
  const sensor = errorWith(flat);
  assert.ok(unconstrained > 3, `corner noise should mislead a free pose (${unconstrained.toFixed(2)} mm)`);
  assert.ok(level < unconstrained * 0.75, `level prior error ${level.toFixed(2)} mm vs ${unconstrained.toFixed(2)} mm`);
  assert.ok(sensor < 1.5, `gravity prior error ${sensor.toFixed(2)} mm`);

  // A truly tilted phone with a matching gravity reading keeps its accuracy.
  const tilted = createTestCamera({ pitchDeg: 6, rollDeg: -4 });
  const tiltedCorners = card.map((point) => {
    const projected = tilted.project([point[0], point[1], 0]);
    return { x: projected.x, y: projected.y };
  });
  const tiltedOrdered = [tiltedCorners[3], tiltedCorners[2], tiltedCorners[1], tiltedCorners[0]];
  const pitch = (6 * Math.PI) / 180;
  const roll = (-4 * Math.PI) / 180;
  // World down (0,0,-1) through the test camera's rotation (see createTestCamera).
  const down = [Math.sin(roll) * Math.cos(pitch), -Math.sin(pitch), Math.cos(roll) * Math.cos(pitch)];
  const tiltedHomography = refineCardHomographyWithCamera(
    createCardHomography(tiltedOrdered), tiltedOrdered, 720, 1280, 960, 2, { down, sigmaRad: 0.026 }
  );
  const tiltedError = Math.abs(
    distanceOnPlaneMm(tiltedHomography, tilted.project([0, 0, 0]), tilted.project([0, 260, 0])) - 260
  );
  assert.ok(tiltedError < 0.6, `tilted phone with gravity prior: ${tiltedError.toFixed(2)} mm`);
}

function testWallMeasurementWithParallax() {
  // Heel against the wall (y = 0), toe tip 10 mm and ball edges 18 mm above
  // the floor. Silhouette points are projected from their real height, so
  // they appear displaced away from the camera; the wall measurement must
  // undo that and ignore the heel region entirely.
  const camera = createTestCamera({ pitchDeg: 0, rollDeg: 0, x: 0, y: 150 });
  const length = 262;
  const width = 101;
  const halfWidth = (t) => (width / 2) * (t < 0.3
    ? 0.7 + t
    : t > 0.85 ? Math.sqrt(Math.max(0, 1 - ((t - 0.85) / 0.15) ** 2)) : 1);
  const world = [];
  const steps = 4000;
  for (let index = 0; index <= steps; index++) world.push([halfWidth(index / steps), (index / steps) * length]);
  for (let index = steps; index >= 0; index--) world.push([-halfWidth(index / steps), (index / steps) * length]);
  // Resample evenly along the outline (about one camera pixel apart), like a
  // CHAIN_APPROX_NONE contour, then project each point from its edge height.
  const outline = [];
  let carried = 0;
  for (let index = 1; index < world.length; index++) {
    const [ax, ay] = world[index - 1];
    const [bx, by] = world[index];
    const segment = Math.hypot(bx - ax, by - ay);
    while (carried <= segment && segment > 0) {
      const amount = carried / segment;
      const x = ax + (bx - ax) * amount;
      const y = ay + (by - ay) * amount;
      outline.push(camera.project([x, y, y > length * 0.97 ? 10 : 18]));
      carried += 0.55;
    }
    carried -= segment;
  }
  const cardWorld = [[90, 53.98], [175.6, 53.98], [175.6, 0], [90, 0]];
  const corners = cardWorld.map(([x, y]) => camera.project([x, y, 0]));
  const homography = createCardHomography(corners);
  assert.ok(homography);
  const wall = wallReferenceFromCard(corners, homography);
  assert.ok(wall, 'the card edge nearest the frame bottom is the wall');
  const center = estimateCameraCenter(homography, 720, 1280, 960);
  assert.ok(center && Math.abs(center.height - 560) < 5, 'camera height from the card homography');
  const result = measureFootAgainstWall(outline, homography, wall, center);
  assert.equal(result.detected, true);
  const lengthMm = distanceOnPlaneMm(homography, result.heelPoint, result.toePoint);
  const widthMm = distanceOnPlaneMm(homography, result.widestPoints[0], result.widestPoints[1]);
  assert.ok(Math.abs(lengthMm - length) < 0.8, `wall length ${lengthMm.toFixed(2)} mm vs ${length}`);
  assert.ok(Math.abs(widthMm - width) < 1.5, `wall width ${widthMm.toFixed(2)} mm vs ${width}`);
  const uncorrected = measureFootAgainstWall(outline, homography, wall, null);
  const uncorrectedLength = distanceOnPlaneMm(homography, uncorrected.heelPoint, uncorrected.toePoint);
  assert.ok(uncorrectedLength - length > 1, 'without parallax correction the toe reads long');
}

function testModelMaskSubpixelUpsampling() {
  const scale = 3;
  const frameWidth = WIDTH * scale;
  const frameHeight = HEIGHT * scale;
  const roi = {
    x: FALLBACK_ROI.x * scale,
    y: FALLBACK_ROI.y * scale,
    width: FALLBACK_ROI.width * scale,
    height: FALLBACK_ROI.height * scale,
  };
  const placement = calculateLetterboxPlacement(roi.width, roi.height, 384);
  // Move the toe by fractions of a fixture unit so the outline falls between
  // mask pixels; nearest-neighbour upsampling snapped it by up to ~2.3 px.
  for (const toeShift of [0, 0.45, 0.9]) {
    const inside = (x, y) =>
      ((x - 215) / 58) ** 2 + ((y - 230) / 140) ** 2 <= 1 ||
      ((x - 215) / 70) ** 2 + ((y - 105 + toeShift) / 58) ** 2 <= 1 ||
      ((x - 215) / 42) ** 2 + ((y - 365) / 42) ** 2 <= 1;
    const data = new Float32Array(384 * 384);
    const subsamples = 6;
    for (let maskY = placement.y; maskY < placement.y + placement.height; maskY++) {
      for (let maskX = placement.x; maskX < placement.x + placement.width; maskX++) {
        // Probability = area coverage, so the 0.5 contour is the true outline.
        let covered = 0;
        for (let sy = 0; sy < subsamples; sy++) {
          for (let sx = 0; sx < subsamples; sx++) {
            const x = ((maskX - placement.x + (sx + 0.5) / subsamples) / placement.width) * FALLBACK_ROI.width;
            const y = ((maskY - placement.y + (sy + 0.5) / subsamples) / placement.height) * FALLBACK_ROI.height;
            if (inside(x, y)) covered++;
          }
        }
        data[maskY * 384 + maskX] = covered / (subsamples * subsamples);
      }
    }
    const result = detectFootContourFromModelMask(
      { data, width: 384, height: 384 },
      roi,
      placement,
      frameWidth,
      frameHeight,
      0.5
    );
    assert.equal(result.detected, true, 'soft model mask should produce a foot contour');
    // Toe tip y=47-shift, heel y=407 in fixture units, three frame pixels each.
    const expectedLength = (360 + toeShift) * scale;
    assert.ok(
      Math.abs(result.lengthPx - expectedLength) <= 1.25,
      `upsampled model length was ${result.lengthPx.toFixed(2)}, expected ${expectedLength.toFixed(2)}`
    );
  }
}

function testMaskTemporalFilterStabilizesContour() {
  const scale = 3;
  const frameWidth = WIDTH * scale;
  const frameHeight = HEIGHT * scale;
  const roi = {
    x: FALLBACK_ROI.x * scale,
    y: FALLBACK_ROI.y * scale,
    width: FALLBACK_ROI.width * scale,
    height: FALLBACK_ROI.height * scale,
  };
  const placement = calculateLetterboxPlacement(roi.width, roi.height, 384);
  // Deterministic pseudo-random sequence so the test never flakes.
  let seed = 12345;
  const random = () => {
    seed = (seed * 1103515245 + 12345) % 2147483648;
    return seed / 2147483648;
  };
  const renderMask = (toeJitter, offsetX) => {
    const data = new Float32Array(384 * 384);
    const toeY = 105 + toeJitter;
    for (let maskY = placement.y; maskY < placement.y + placement.height; maskY++) {
      for (let maskX = placement.x; maskX < placement.x + placement.width; maskX++) {
        const x = ((maskX - placement.x + 0.5) / placement.width) * FALLBACK_ROI.width - offsetX;
        const y = ((maskY - placement.y + 0.5) / placement.height) * FALLBACK_ROI.height;
        // Signed distance-like soft edge, as a network's logits would give.
        const body = 1 - Math.sqrt(((x - 215) / 58) ** 2 + ((y - 230) / 140) ** 2);
        const toes = 1 - Math.sqrt(((x - 215) / 70) ** 2 + ((y - toeY) / 58) ** 2);
        const heel = 1 - Math.sqrt(((x - 215) / 42) ** 2 + ((y - 365) / 42) ** 2);
        const level = Math.max(body, toes, heel);
        let probability = 1 / (1 + Math.exp(-level * 14));
        probability += (random() - 0.5) * 0.5; // per-pixel model noise
        data[maskY * 384 + maskX] = Math.max(0, Math.min(1, probability));
      }
    }
    return { data, width: 384, height: 384 };
  };
  const lengthOf = (mask) => {
    const result = detectFootContourFromModelMask(mask, roi, placement, frameWidth, frameHeight, 0.5);
    assert.equal(result.detected, true, 'jittered mask should still produce a foot');
    return result.lengthPx;
  };
  const spread = (values) => {
    const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
    return Math.sqrt(values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / values.length);
  };

  const filter = new MaskTemporalFilter();
  const rawLengths = [];
  const filteredLengths = [];
  for (let frame = 0; frame < 14; frame++) {
    // The toe edge wobbles by up to +/-6 fixture units between frames.
    const mask = renderMask((random() - 0.5) * 12, 0);
    rawLengths.push(lengthOf(mask));
    const filtered = filter.update(mask, 1000 + frame * 100);
    if (frame > 0) assert.equal(filtered.reset, false, 'a still foot must not reset the average');
    if (frame >= 3) filteredLengths.push(lengthOf(filtered.mask));
  }
  const rawSpread = spread(rawLengths.slice(3));
  const filteredSpread = spread(filteredLengths);
  assert.ok(
    filteredSpread < rawSpread * 0.75,
    `temporal filter should reduce length jitter (raw ${rawSpread.toFixed(2)} px, filtered ${filteredSpread.toFixed(2)} px)`
  );

  // A large movement must restart the average instead of drawing a ghost.
  const moved = filter.update(renderMask(0, 120), 2500);
  assert.equal(moved.reset, true, 'a moved foot must reset the average');
  assert.ok(moved.overlapIou !== null && moved.overlapIou < 0.72);
  // So must a pause longer than the gap limit.
  assert.equal(filter.update(renderMask(0, 120), 3500).reset, true);
  // And an empty frame after a foot (foot removed) must not keep the old foot.
  const empty = filter.update({ data: new Float32Array(384 * 384), width: 384, height: 384 }, 3600);
  assert.equal(empty.reset, true);
  assert.ok(empty.mask.data.every((value) => value === 0));
  console.log(
    `Mask temporal filter length jitter: raw ${rawSpread.toFixed(2)} px -> filtered ${filteredSpread.toFixed(2)} px`
  );
}

function testBundledFootModelAssets() {
  const modelPath = path.join(projectRoot, 'public', 'models', 'foot_segmenter_fp16_metadata.tflite');
  const model = fs.readFileSync(modelPath);
  assert.equal(
    crypto.createHash('sha256').update(model).digest('hex'),
    // FootNet model fine-tuned on real photos: cream tiles, parquet, leg in view (ml/finetune).
    '98e31a037ec9785985dd52eb17577856e9da0893cee22841680d98538a7640af'
  );
  assert.ok(model.includes(Buffer.from('TFLITE_METADATA')), 'model must contain MediaPipe metadata');
  for (const asset of [
    'vision_wasm_internal.js',
    'vision_wasm_internal.wasm',
    'vision_wasm_module_internal.js',
    'vision_wasm_module_internal.wasm',
    'vision_wasm_nosimd_internal.js',
    'vision_wasm_nosimd_internal.wasm',
  ]) {
    assert.equal(
      fs.existsSync(path.join(projectRoot, 'public', 'mediapipe', 'wasm', asset)),
      true,
      `${asset} should be self-hosted`
    );
  }
}

const TRACKING_CARD_CORNERS = [
  { x: 445, y: 330 },
  { x: 616.2, y: 330 },
  { x: 616.2, y: 437.96 },
  { x: 445, y: 437.96 },
];
const TRACKING_REFERENCE = cardTrackingReference(TRACKING_CARD_CORNERS);
const TRACKING_HOMOGRAPHY = createCardHomography(TRACKING_CARD_CORNERS);
assert.ok(TRACKING_REFERENCE && TRACKING_HOMOGRAPHY, 'tracking fixtures need valid card geometry');

const TRACKING_CALIBRATION = {
  mode: 'homography',
  ppm: 2,
  confidence: 0.9,
  homography: TRACKING_HOMOGRAPHY,
  fallbackReference: TRACKING_REFERENCE,
};

function createTrackedFoot({
  lengthMm = 260,
  widthMm = 100,
  relativeCenterMm = { x: -120, y: -20 },
  angleDeg = 90,
} = {}) {
  const angle = (angleDeg * Math.PI) / 180;
  const planeCenter = {
    x: TRACKING_HOMOGRAPHY.destinationWidthMm / 2 + relativeCenterMm.x,
    y: TRACKING_HOMOGRAPHY.destinationHeightMm / 2 + relativeCenterMm.y,
  };
  const longAxis = { x: Math.cos(angle), y: Math.sin(angle) };
  const widthAxis = { x: -longAxis.y, y: longAxis.x };
  const planeHeel = {
    x: planeCenter.x - (longAxis.x * lengthMm) / 2,
    y: planeCenter.y - (longAxis.y * lengthMm) / 2,
  };
  const planeToe = {
    x: planeCenter.x + (longAxis.x * lengthMm) / 2,
    y: planeCenter.y + (longAxis.y * lengthMm) / 2,
  };
  const planeWidest = [
    {
      x: planeCenter.x - (widthAxis.x * widthMm) / 2,
      y: planeCenter.y - (widthAxis.y * widthMm) / 2,
    },
    {
      x: planeCenter.x + (widthAxis.x * widthMm) / 2,
      y: planeCenter.y + (widthAxis.y * widthMm) / 2,
    },
  ];
  const heelPoint = invertHomographyPoint(TRACKING_HOMOGRAPHY, planeHeel);
  const toePoint = invertHomographyPoint(TRACKING_HOMOGRAPHY, planeToe);
  const widestPoints = planeWidest.map((point) => invertHomographyPoint(TRACKING_HOMOGRAPHY, point));
  const lengthPx = Math.hypot(toePoint.x - heelPoint.x, toePoint.y - heelPoint.y);
  const widthPx = Math.hypot(
    widestPoints[1].x - widestPoints[0].x,
    widestPoints[1].y - widestPoints[0].y
  );

  return {
    detected: true,
    lengthPx,
    widthPx,
    contourPoints: [heelPoint, widestPoints[0], toePoint, widestPoints[1]],
    heelPoint,
    toePoint,
    widestPoints,
    geometryConfidence: 0.9,
    shapeSignature: [0.22, 0.28, 0.34, 0.38, 0.39, 0.4, 0.4, 0.38, 0.3, 0.12],
  };
}

function addStableWindow(tracker, startTimestamp = 0) {
  const lengths = [260, 261, 259, 260.5, 259.5, 260.2, 260];
  const widths = [100, 100.8, 99.4, 100.5, 99.7, 100.2, 100];
  const scales = [2, 2.04, 1.96, 2.02, 1.98, 2.03, 1.97];
  const angles = [90, 91, 89, 90.5, 89.5, 90.2, 90];
  let update = null;

  for (let index = 0; index < TRACK.FOOT_TRACK_TARGET_SAMPLES; index++) {
    update = tracker.update(
      createTrackedFoot({
        lengthMm: lengths[index],
        widthMm: widths[index],
        angleDeg: angles[index],
      }),
      { ...TRACKING_CALIBRATION, ppm: scales[index] },
      startTimestamp + index * FRAME_MS
    );
    assert.equal(update.status.sampleCount, index + 1, `sample ${index + 1} should be accepted`);
  }

  return update;
}

function testSevenFrameFootTracking() {
  const tracker = new FootTracker();
  const update = addStableWindow(tracker);

  assert.equal(update.status.isStable, true, 'a full window of consistent observations should be stable');
  assert.equal(update.status.phase, 'stable');
  assert.ok(update.measurement, 'stable tracking should produce a measurement');
  assert.ok(Math.abs(update.measurement.lengthMm - 260) < 0.01);
  assert.ok(Math.abs(update.measurement.widthMm - 100) < 0.01);
}

function testOutlierAndMissHandling() {
  const tracker = new FootTracker();
  for (let index = 0; index < 3; index++) {
    tracker.update(createTrackedFoot(), TRACKING_CALIBRATION, index * 100);
  }

  const outlier = tracker.update(
    createTrackedFoot({ lengthMm: 330, widthMm: 130, relativeCenterMm: { x: -35, y: 60 } }),
    TRACKING_CALIBRATION,
    300
  );
  assert.equal(outlier.sampleAccepted, false, 'one mismatching contour should be ignored');
  assert.equal(outlier.status.sampleCount, 3, 'an outlier must not replace the good window');

  const recovered = tracker.update(createTrackedFoot(), TRACKING_CALIBRATION, 400);
  assert.equal(recovered.status.sampleCount, 4, 'tracking should resume after one outlier');

  for (let miss = 1; miss < TRACK.FOOT_TRACK_MAX_MISSES; miss++) {
    assert.equal(tracker.update(null, null, 400 + miss * 100).status.sampleCount, 4, 'a few failed frames keep the track');
  }
  assert.equal(
    tracker.update(null, null, 400 + TRACK.FOOT_TRACK_MAX_MISSES * 100).status.sampleCount,
    0,
    'FOOT_TRACK_MAX_MISSES processed misses in a row should reset the track'
  );
}

function testCoherentMovementRebasesTrack() {
  const tracker = new FootTracker();
  const stable = addStableWindow(tracker);
  assert.equal(stable.status.isStable, true);

  const movedFoot = {
    lengthMm: 310,
    widthMm: 118,
    relativeCenterMm: { x: -40, y: 55 },
  };
  const first = tracker.update(createTrackedFoot(movedFoot), TRACKING_CALIBRATION, 1000);
  assert.equal(first.status.isStable, false, 'movement must invalidate a previous stable result');
  assert.equal(first.status.sampleCount, TRACK.FOOT_TRACK_TARGET_SAMPLES, 'one mismatch should not discard the good history');

  const duplicate = tracker.update(createTrackedFoot(movedFoot), TRACKING_CALIBRATION, 1000);
  assert.equal(duplicate.sampleAccepted, false, 'a duplicate camera frame must not advance rebase');
  assert.equal(duplicate.status.sampleCount, TRACK.FOOT_TRACK_TARGET_SAMPLES);

  const second = tracker.update(createTrackedFoot(movedFoot), TRACKING_CALIBRATION, 1100);
  assert.equal(second.status.sampleCount, 2, 'two coherent mismatches should start a new track');
  assert.equal(second.status.isStable, false);
  assert.equal(second.measurement, null);
}

function testTimingGapAndManualReset() {
  const tracker = new FootTracker();
  tracker.update(createTrackedFoot(), TRACKING_CALIBRATION, 0);
  const tooSoon = tracker.update(createTrackedFoot(), TRACKING_CALIBRATION, 40);
  assert.equal(tooSoon.sampleAccepted, false, 'samples closer than 80 ms should be skipped');
  assert.equal(tooSoon.status.sampleCount, 1);

  const afterGap = tracker.update(createTrackedFoot(), TRACKING_CALIBRATION, TRACK.FOOT_TRACK_MAX_GAP_MS + 500);
  assert.equal(afterGap.status.sampleCount, 1, 'a long interruption should start a fresh track');

  tracker.reset();
  assert.equal(tracker.getStatus().sampleCount, 0, 'manual reset should clear all samples');
}

function testNoisyWindowWaitsForConsistency() {
  const tracker = new FootTracker();
  const noisyLengths = [240, 245, 250, 255, 260, 265, 270];
  let update = null;
  for (let index = 0; index < noisyLengths.length; index++) {
    update = tracker.update(
      createTrackedFoot({ lengthMm: noisyLengths[index] }),
      TRACKING_CALIBRATION,
      index * FRAME_MS
    );
  }

  assert.equal(update.status.sampleCount, TRACK.FOOT_TRACK_TARGET_SAMPLES);
  assert.equal(update.status.phase, 'stabilizing');
  assert.equal(update.status.isStable, false, 'a window of inconsistent samples must not be ready');
  assert.equal(update.measurement, null);

  for (let index = 0; index < TRACK.FOOT_TRACK_TARGET_SAMPLES; index++) {
    update = tracker.update(createTrackedFoot(), TRACKING_CALIBRATION, (noisyLengths.length + index) * FRAME_MS);
  }
  assert.equal(update.status.isStable, true, 'a clean rolling window should recover to stable');
}

function testMillimetreSpreadBlocksLock() {
  // 3.5% relative spread passes the old percentage gate (4.5%) but is
  // 9 mm on a 260 mm foot: almost two shoe sizes. It must not lock.
  const tracker = new FootTracker();
  const wobbly = [255.5, 264.5, 256, 264, 260, 255.5, 264.5];
  let update = null;
  for (let index = 0; index < wobbly.length; index++) {
    update = tracker.update(createTrackedFoot({ lengthMm: wobbly[index] }), TRACKING_CALIBRATION, index * FRAME_MS);
  }
  assert.equal(update.status.sampleCount, TRACK.FOOT_TRACK_TARGET_SAMPLES);
  assert.equal(update.status.isStable, false, 'a 9 mm frame-to-frame spread must not lock a size');

  const steady = new FootTracker();
  const locked = addStableWindow(steady);
  assert.equal(locked.status.isStable, true);
  assert.ok(locked.measurement.lengthRangeMm <= 2, 'stable window range is reported in mm');
  assert.ok(
    locked.measurement.lengthUncertaintyMm >= 1 && locked.measurement.lengthUncertaintyMm < 1.5,
    `uncertainty ${locked.measurement.lengthUncertaintyMm} should be systematic budget + small random part`
  );
}

function testShoeSizeCoversFoot() {
  // Covering rule: never hand out a size listed for a shorter foot.
  assert.equal(findShoeSizeEntry(255).lengthMm, 255);
  assert.equal(findShoeSizeEntry(255.9).lengthMm, 255, 'within the 1 mm grace keeps the size');
  assert.equal(findShoeSizeEntry(256.5).lengthMm, 260, 'longer than size + grace goes up a size');
  assert.equal(findShoeSizeEntry(252.6).lengthMm, 255, 'closest-size rounding down is not used');
  assert.equal(findShoeSizeEntry(212).lengthMm, 215, 'just below the table maps to the smallest size');
  assert.equal(findShoeSizeEntry(205), null, 'far below the table is unsupported');
  assert.equal(findShoeSizeEntry(317), null, 'above the table is unsupported');

  const middle = recommendShoeSize(253, 1.0);
  assert.equal(middle.fit, 'exact');
  assert.equal(middle.alternative, null);

  const nearUpper = recommendShoeSize(255.5, 1.0);
  assert.equal(nearUpper.lengthMm, 255);
  assert.equal(nearUpper.fit, 'between-sizes', 'a foot near the boundary gets both sizes');
  assert.equal(nearUpper.alternative.lengthMm, 260);

  const nearLower = recommendShoeSize(251.5, 1.0);
  assert.equal(nearLower.lengthMm, 255);
  assert.equal(nearLower.alternative.lengthMm, 250);

  const result = buildMeasurementResultFromMillimeters(255.5, 100, 2, {
    confidence: 0.9,
    quality: 'high',
    calibrationMode: 'homography',
    homographyValid: true,
    lengthUncertaintyMm: 1.2,
  });
  assert.equal(result.lengthUncertaintyMm, 1.2);
  assert.equal(result.shoeSize.fit, 'between-sizes');
}

function createCardResult(corners, overrides = {}) {
  const homography = createCardHomography(corners);
  const top = Math.hypot(corners[1].x - corners[0].x, corners[1].y - corners[0].y);
  const left = Math.hypot(corners[3].x - corners[0].x, corners[3].y - corners[0].y);
  return {
    detected: true,
    confidence: 0.9,
    widthPx: top,
    heightPx: left,
    corners,
    ppm: (Math.max(top, left) / 85.6 + Math.min(top, left) / 53.98) / 2,
    homography,
    measurementReady: Boolean(homography),
    quality: 'high',
    issue: null,
    edgeConsistency: 0.95,
    perspectiveScore: 0.95,
    areaRatio: 0.06,
    ...overrides,
  };
}

function shiftPoints(points, x, y) {
  return points.map((point) => ({ x: point.x + x, y: point.y + y }));
}

function scalePoints(points, amount) {
  const center = points.reduce(
    (sum, point) => ({ x: sum.x + point.x / points.length, y: sum.y + point.y / points.length }),
    { x: 0, y: 0 }
  );
  return points.map((point) => ({
    x: center.x + (point.x - center.x) * amount,
    y: center.y + (point.y - center.y) * amount,
  }));
}

function testCardTrackingRejectsCameraMovement() {
  const tracker = new CardTracker();
  let status = null;
  for (let index = 0; index < 3; index++) {
    status = tracker.update(
      createCardResult(shiftPoints(TRACKING_CARD_CORNERS, index * 0.5, index * 0.25)),
      WIDTH,
      HEIGHT,
      index * 100
    );
  }
  assert.equal(status.isStable, true, 'three consistent card frames should be stable');

  status = tracker.update(
    createCardResult(shiftPoints(TRACKING_CARD_CORNERS, 55, -28)),
    WIDTH,
    HEIGHT,
    300
  );
  assert.equal(status.isStable, false, 'camera/card translation must invalidate card stability');
  assert.equal(status.sampleCount, 1);
  assert.equal(status.resetRequired, true);

  tracker.reset();
  tracker.update(createCardResult(TRACKING_CARD_CORNERS), WIDTH, HEIGHT, 0);
  tracker.update(createCardResult(TRACKING_CARD_CORNERS), WIDTH, HEIGHT, 100);
  tracker.update(createCardResult(TRACKING_CARD_CORNERS), WIDTH, HEIGHT, 200);
  status = tracker.update(
    createCardResult(scalePoints(TRACKING_CARD_CORNERS, 1.24)),
    WIDTH,
    HEIGHT,
    300
  );
  assert.equal(status.isStable, false, 'camera zoom/scale change must invalidate card stability');
  assert.equal(status.resetRequired, true);
  assert.equal(status.sampleCount, 1);

  tracker.reset();
  for (let index = 0; index < 3; index++) {
    status = tracker.update(
      createCardResult(shiftPoints(TRACKING_CARD_CORNERS, index * 10, 0)),
      WIDTH,
      HEIGHT,
      index * 100
    );
  }
  assert.equal(status.isStable, true, 'small motion within one window may stabilize');
  status = tracker.update(
    createCardResult(shiftPoints(TRACKING_CARD_CORNERS, 30, 0)),
    WIDTH,
    HEIGHT,
    300
  );
  assert.equal(status.resetRequired, true, 'cumulative camera drift must reset the anchor');
  assert.equal(status.sampleCount, 1);

  tracker.reset();
  status = tracker.update(createCardResult(TRACKING_CARD_CORNERS), WIDTH, HEIGHT, 0);
  status = tracker.update(createCardResult(TRACKING_CARD_CORNERS), WIDTH, HEIGHT, 0);
  assert.equal(status.sampleCount, 1, 'duplicate timestamps must not count as multiple card frames');

  tracker.reset();
  const invalidCard = createCardResult(TRACKING_CARD_CORNERS, {
    measurementReady: false,
    quality: 'low',
    issue: 'too-small',
  });
  tracker.update(invalidCard, WIDTH, HEIGHT, 0);
  tracker.update(invalidCard, WIDTH, HEIGHT, 100);
  status = tracker.update(invalidCard, WIDTH, HEIGHT, 200);
  assert.equal(status.isStable, true, 'a stable invalid card may support only a fallback preview');
  assert.equal(status.issue, 'too-small');
  status = tracker.update(createCardResult(TRACKING_CARD_CORNERS), WIDTH, HEIGHT, 300);
  assert.equal(status.resetRequired, true, 'invalid card frames must not pre-validate a good card');
  assert.equal(status.sampleCount, 1);
  assert.equal(status.isStable, false);

  for (let miss = 1; miss < TRACK.CARD_TRACK_MAX_MISSES; miss++) {
    assert.equal(tracker.update(null, WIDTH, HEIGHT, 300 + miss * 100).sampleCount, 1, 'a few failed card frames keep the track');
  }
  status = tracker.update(null, WIDTH, HEIGHT, 300 + TRACK.CARD_TRACK_MAX_MISSES * 100);
  assert.equal(status.sampleCount, 0, 'CARD_TRACK_MAX_MISSES card misses in a row should clear the track');
  assert.equal(status.resetRequired, true);
}

function testFallbackAndCaptureGate() {
  const malformedTracker = new FootTracker();
  const malformed = malformedTracker.update(createTrackedFoot(), {
    mode: 'homography',
    ppm: 2,
    confidence: 0.95,
    homography: null,
    fallbackReference: TRACKING_REFERENCE,
  }, 0);
  assert.equal(malformed.status.sampleCount, 0, 'a homography-labelled sample must contain a homography');

  const fallbackTracker = new FootTracker();
  const fallbackCalibration = {
    mode: 'ppm-fallback',
    ppm: 2,
    confidence: 0.95,
    homography: null,
    fallbackReference: TRACKING_REFERENCE,
  };
  let update = null;
  for (let index = 0; index < 7; index++) {
    update = fallbackTracker.update(createTrackedFoot(), fallbackCalibration, index * FRAME_MS);
  }
  assert.equal(update.status.isStable, true, 'PPM fallback may stabilize for preview');
  assert.ok(update.measurement);
  assert.equal(update.measurement.calibrationMode, 'ppm-fallback');
  assert.equal(update.measurement.quality, 'low');
  assert.ok(update.measurement.confidence <= 0.45);

  const fallbackResult = buildMeasurementResult(520, 200, 2);
  assert.ok(fallbackResult);
  assert.equal(fallbackResult.homographyValid, false);
  assert.equal(fallbackResult.shoeSize, null, 'fallback must not show a shoe recommendation');
  assert.equal(canCaptureMeasurement({
    cameraReady: true,
    cardStable: true,
    footDetected: true,
    homographyValid: false,
    trackingReady: true,
    measurement: fallbackResult,
  }), false, 'PPM fallback must never pass the capture gate');

  const trusted = buildMeasurementResultFromMillimeters(260, 100, 2, {
    confidence: 0.88,
    quality: 'high',
    calibrationMode: 'homography',
    homographyValid: true,
    warnings: [],
  });
  assert.ok(trusted?.shoeSize);
  const outsideShoeTable = buildMeasurementResultFromMillimeters(180, 70, 2, {
    confidence: 0.88,
    quality: 'high',
    calibrationMode: 'homography',
    homographyValid: true,
    warnings: [],
  });
  assert.ok(outsideShoeTable);
  assert.equal(outsideShoeTable.shoeSize, null, 'out-of-range feet must not be clamped to a shoe size');
  assert.ok(outsideShoeTable.warnings.length > 0);
  const validGate = {
    cameraReady: true,
    cardStable: true,
    footDetected: true,
    homographyValid: true,
    trackingReady: true,
    measurement: trusted,
  };
  assert.equal(canCaptureMeasurement(validGate), true, 'trusted homography result should be capturable');
  assert.equal(canCaptureMeasurement({ ...validGate, trackingReady: false }), false);
  assert.equal(canCaptureMeasurement({ ...validGate, homographyValid: false }), false);
  assert.equal(canCaptureMeasurement({ ...validGate, cardStable: false }), false);
  assert.equal(canCaptureMeasurement({ ...validGate, cameraReady: false }), false);
}

function testObjectCoverMapping() {
  for (const [displayWidth, displayHeight] of [[390, 844], [844, 390]]) {
    const guides = calculateDisplayGuideRects(displayWidth, displayHeight);
    assert.ok(guides);
    const landscapeAspect =
      (guides.cardLandscape.width * displayWidth) /
      (guides.cardLandscape.height * displayHeight);
    const portraitAspect =
      (guides.cardPortrait.width * displayWidth) /
      (guides.cardPortrait.height * displayHeight);
    assertNear(landscapeAspect, 85.6 / 53.98, 1e-9, 'landscape guide aspect');
    assertNear(portraitAspect, 53.98 / 85.6, 1e-9, 'portrait guide aspect');
    assertNear(
      guides.card.width * displayWidth,
      guides.card.height * displayHeight,
      1e-9,
      'card orientation zone should be square in display pixels'
    );
  }

  const landscapeSource = calculateObjectCoverGeometry(1920, 1080, 400, 600);
  assert.ok(landscapeSource);
  assertNear(landscapeSource.scale, 600 / 1080, 1e-9, 'landscape object-cover scale');
  assertNear(landscapeSource.offsetX, -333.33333333333337, 1e-6, 'landscape crop x');
  assert.deepEqual(sourcePointToDisplay(landscapeSource, { x: 960, y: 540 }), { x: 200, y: 300 });
  const visible = displayRectToSource(landscapeSource, { x: 0, y: 0, width: 1, height: 1 });
  assertNear(visible.x, 600, 1e-6, 'visible source x');
  assertNear(visible.y, 0, 1e-6, 'visible source y');
  assertNear(visible.width, 720, 1e-6, 'visible source width');
  assertNear(visible.height, 1080, 1e-6, 'visible source height');

  const portraitSource = calculateObjectCoverGeometry(1080, 1920, 400, 600);
  assert.ok(portraitSource);
  const portraitVisible = displayRectToSource(portraitSource, { x: 0, y: 0, width: 1, height: 1 });
  assertNear(portraitVisible.x, 0, 1e-6, 'portrait visible x');
  assertNear(portraitVisible.y, 150, 1e-6, 'portrait crop y');
  assertNear(portraitVisible.width, 1080, 1e-6, 'portrait visible width');
  assertNear(portraitVisible.height, 1620, 1e-6, 'portrait visible height');
  assert.equal(calculateObjectCoverGeometry(0, 1080, 400, 600), null);
}

function testMediaStreamCleanupAndCameraErrors() {
  const stops = [0, 0, 0];
  stopMediaStream({
    getTracks: () => stops.map((_, index) => ({ stop: () => { stops[index]++; } })),
  });
  assert.deepEqual(stops, [1, 1, 1], 'every MediaStream track must be stopped');
  const resilientStops = [0, 0, 0];
  assert.doesNotThrow(() => stopMediaStream({
    getTracks: () => resilientStops.map((_, index) => ({
      stop: () => {
        resilientStops[index]++;
        if (index === 1) throw new Error('simulated track stop failure');
      },
    })),
  }));
  assert.deepEqual(resilientStops, [1, 1, 1], 'cleanup must continue after one track throws');
  assert.doesNotThrow(() => stopMediaStream(null));

  const cases = [
    ['NotAllowedError', 'permission-denied'],
    ['SecurityError', 'permission-denied'],
    ['NotFoundError', 'not-found'],
    ['OverconstrainedError', 'not-found'],
    ['NotReadableError', 'in-use'],
    ['TrackStartError', 'in-use'],
    ['AbortError', 'in-use'],
    ['TypeError', 'unsupported'],
    ['UnexpectedError', 'unknown'],
  ];
  for (const [name, expectedCode] of cases) {
    assert.equal(classifyCameraError({ name }).code, expectedCode, `${name} classification`);
  }
  assert.equal(classifyCameraError({ name: 'NotAllowedError' }, false).code, 'insecure-context');
  const metadataTimeout = new CameraSetupError('metadata-timeout', 'timeout');
  assert.deepEqual(classifyCameraError(metadataTimeout), {
    code: 'metadata-timeout',
    message: 'timeout',
  });
}

function testSegmenterResultCleanup() {
  let closeCount = 0;
  const wasmOwned = new Float32Array([0.1, 0.8, 0.2, 0.9]);
  const copied = copyFootMaskAndClose({
    confidenceMasks: [
      { width: 2, height: 2, getAsFloat32Array: () => new Float32Array(4) },
      { width: 2, height: 2, getAsFloat32Array: () => wasmOwned },
    ],
    close: () => { closeCount++; },
  });
  assert.ok(copied);
  wasmOwned[0] = 1;
  assertNear(copied.data[0], 0.1, 1e-6, 'segmenter result must be copied before close');
  assert.equal(closeCount, 1, 'successful result must close once');

  closeCount = 0;
  assert.equal(copyFootMaskAndClose({ confidenceMasks: [], close: () => { closeCount++; } }), null);
  assert.equal(closeCount, 1, 'missing foot mask must still close result');

  closeCount = 0;
  assert.throws(() => copyFootMaskAndClose({
    confidenceMasks: [
      { width: 1, height: 1, getAsFloat32Array: () => new Float32Array(1) },
      { width: 1, height: 1, getAsFloat32Array: () => { throw new Error('WASM read failed'); } },
    ],
    close: () => { closeCount++; },
  }), /WASM read failed/);
  assert.equal(closeCount, 1, 'throwing mask read must still close result');
}

function testFrameProcessingBackpressure() {
  const gate = new FrameProcessingGate();
  assert.equal(gate.tryStart(0), true);
  assert.equal(gate.isBusy(), true);
  assert.equal(gate.tryStart(100), false, 'processing lock must reject overlapping inference');
  gate.finish(200);
  assert.equal(gate.isBusy(), false);
  assert.equal(gate.getRecommendedIntervalMs(), 240, 'slow work should increase interval to cap');
  assert.equal(gate.tryStart(200), false, 'adaptive cadence should delay the next frame');
  assert.equal(gate.tryStart(240), true);
  gate.finish(20);
  assert.ok(gate.getRecommendedIntervalMs() > 80, 'slow EWMA should keep backpressure active');
  gate.reset();
  assert.equal(gate.getRecommendedIntervalMs(), 80);
  assert.equal(gate.isBusy(), false);
}

testLandscapeCardAndFoot();
testPortraitCardScale();
testRotatedCard();
testPerspectiveCardDetection();
testWrongAspectRectangleRejected();
testReferenceCardMeasurementGates();
testBlankFrame();
testLandscapePortraitAndPerspectiveHomography();
testRotatedFootAndPerpendicularWidth();
testPerspectiveCorrectedFootFixture();
testLetterboxGeometryAndModelMask();
testCardCornerSubpixelAccuracy();
testFaintCardBackOnTiles();
testModelMaskSubpixelUpsampling();
testMaskTemporalFilterStabilizesContour();
testCameraConstrainedHomography();
testTiltPriorStabilizesCornerNoise();
testWhiteCardBackOnCreamTile();
testNoCardFrameIsFast();
testWallMeasurementWithParallax();
testValidationStats();
testBundledFootModelAssets();
testSevenFrameFootTracking();
testOutlierAndMissHandling();
testCoherentMovementRebasesTrack();
testTimingGapAndManualReset();
testNoisyWindowWaitsForConsistency();
testMillimetreSpreadBlocksLock();
testShoeSizeCoversFoot();
testCardTrackingRejectsCameraMovement();
testFallbackAndCaptureGate();
testObjectCoverMapping();
testMediaStreamCleanupAndCameraErrors();
testSegmenterResultCleanup();
testFrameProcessingBackpressure();

const syntheticLengthMae = syntheticLengthErrors.reduce((sum, value) => sum + value, 0) /
  syntheticLengthErrors.length;
const syntheticWidthMae = syntheticWidthErrors.reduce((sum, value) => sum + value, 0) /
  syntheticWidthErrors.length;
console.log(`Synthetic fixture length MAE: ${syntheticLengthMae.toFixed(3)} mm`);
console.log(`Synthetic fixture width MAE: ${syntheticWidthMae.toFixed(3)} mm`);
console.log('Synthetic detection, calibration, cleanup, and tracking smoke tests passed.');
