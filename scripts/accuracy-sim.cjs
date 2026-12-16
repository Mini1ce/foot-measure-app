/* eslint-disable @typescript-eslint/no-require-imports -- CommonJS harness, same loader as detection-smoke. */
/**
 * End-to-end accuracy simulation in millimetres.
 *
 * Renders a phone-camera view of a 3D scene (floor, optional wall, ID-1 card,
 * a foot whose outline sits above the floor, and a leg rising to the camera),
 * then runs the real card detector, model-mask contour, geometry, and the
 * seven-frame tracker. The segmentation network is replaced by the rendered
 * silhouette (area coverage on the 384 letterbox grid), so this measures
 * camera geometry, calibration, and measurement logic, not FootNet quality.
 *
 *   node scripts/accuracy-sim.cjs            # full report
 *   node scripts/accuracy-sim.cjs --check    # exit 1 when a tolerance fails
 */
const fs = require('node:fs');
const Module = require('node:module');
const path = require('node:path');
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

const { analysisFrameSize, analyzeFrame, buildFrameCalibration, computeFrameRois } = require('../src/lib/pipeline/analyzeFrame.ts');
const { CardTracker } = require('../src/lib/tracking/cardTracker.ts');
const { FootTracker } = require('../src/lib/tracking/footTracker.ts');
const { calculateLetterboxPlacement } = require('../src/lib/mediapipe/footSegmenter.ts');
const { CARD_WIDTH_MM, CARD_HEIGHT_MM } = require('../src/constants/index.ts');

// --hd: render the phone frame at 1080x1920 (the app's camera request)
// instead of 720x1280. Focal lengths below are given at 720 wide and scale.
const SIM_SCALE = process.argv.includes('--hd') ? 1.5 : 1;
const IMAGE_WIDTH = 720 * SIM_SCALE;
const IMAGE_HEIGHT = 1280 * SIM_SCALE;
const DISPLAY_WIDTH = 360;
const DISPLAY_HEIGHT = 480;
const MODEL_SIZE = 384;

// ─── Scene geometry (world millimetres: floor z=0, +y toward the toes) ─────

function clamp(value, minimum, maximum) {
  return Math.max(minimum, Math.min(maximum, value));
}

function lerp(a, b, amount) {
  return a + (b - a) * amount;
}

function piecewise(points, t) {
  if (t <= points[0][0]) return points[0][1];
  for (let index = 1; index < points.length; index++) {
    if (t <= points[index][0]) {
      const [t0, v0] = points[index - 1];
      const [t1, v1] = points[index];
      return lerp(v0, v1, (t - t0) / (t1 - t0));
    }
  }
  return points[points.length - 1][1];
}

/** Foot whose maximum horizontal extent is exactly length x width. */
function createFoot({ lengthMm, widthMm, heelY = 0, centerX = 0 }) {
  const halfWidth = (t) => {
    if (t < 0 || t > 1) return 0;
    if (t < 0.12) return 0.31 * widthMm * Math.sqrt(Math.max(0, 1 - ((0.12 - t) / 0.12) ** 2));
    if (t < 0.4) return lerp(0.31, 0.4, (t - 0.12) / 0.28) * widthMm;
    if (t < 0.7) return lerp(0.4, 0.5, (t - 0.4) / 0.3) * widthMm;
    if (t < 0.8) return 0.5 * widthMm;
    return 0.5 * widthMm * Math.sqrt(Math.max(0, 1 - ((t - 0.8) / 0.2) ** 2));
  };
  // Toe tip shifts medially (to -x) like a real big toe.
  const midline = (t) => (t > 0.6 ? -0.08 * widthMm * ((t - 0.6) / 0.4) : 0);
  // Height of the outline (where the foot is widest) and of the dorsum.
  const edgeHeight = (t) => piecewise([[0, 32], [0.15, 30], [0.4, 24], [0.75, 18], [0.92, 12], [1, 11]], t);
  const topHeight = (t) => piecewise([[0, 55], [0.2, 70], [0.4, 78], [0.65, 50], [0.85, 32], [1, 20]], t);
  // What a ruler held square to the foot reads: the widest extent, which the
  // medially curving forefoot makes about 2% more than widthMm.
  let maxX = -Infinity;
  let minX = Infinity;
  for (let t = 0; t <= 1; t += 0.001) {
    maxX = Math.max(maxX, midline(t) + halfWidth(t));
    minX = Math.min(minX, midline(t) - halfWidth(t));
  }
  return {
    lengthMm,
    widthMm,
    rulerWidthMm: maxX - minX,
    heelY,
    centerX,
    maxHeight: 80,
    bbox: {
      minX: centerX - widthMm * 0.6,
      maxX: centerX + widthMm * 0.6,
      minY: heelY,
      maxY: heelY + lengthMm,
    },
    /** Height of the solid at (x, y), or -1 outside the footprint. */
    heightAt(x, y) {
      const t = (y - heelY) / lengthMm;
      if (t < 0 || t > 1) return -1;
      const hw = halfWidth(t);
      if (hw <= 0) return -1;
      const dx = Math.abs(x - centerX - midline(t));
      if (dx > hw) return -1;
      const across = 1 - (dx / hw) ** 2;
      const height = edgeHeight(t) + (topHeight(t) - edgeHeight(t)) * Math.sqrt(across);
      // Rounded toe front (side view: radius 10 mm centred 10 mm up), so the
      // forward-most point is about 10 mm above the floor, as on a real toe.
      const fromTip = (1 - t) * lengthMm;
      return fromTip < 10 ? Math.min(height, 10 + Math.sqrt(100 - (10 - fromTip) ** 2)) : height;
    },
  };
}

/** Vertical leg as stacked cylinders; the calf sits slightly behind the ankle. */
function createLeg(foot) {
  const ankleY = foot.heelY + foot.lengthMm * 0.17;
  const x = foot.centerX;
  return [
    { z0: 40, z1: 150, r: 34, x, y: ankleY },
    { z0: 150, z1: 260, r: 42, x, y: ankleY - 4 },
    { z0: 260, z1: 380, r: 54, x, y: ankleY - 10 },
    { z0: 380, z1: 470, r: 46, x, y: ankleY - 6 },
    { z0: 470, z1: 560, r: 52, x, y: ankleY },
    { z0: 560, z1: 2000, r: 72, x, y: ankleY + 10 },
  ];
}

// ─── Camera ────────────────────────────────────────────────────────────────

function normalize(v) {
  const length = Math.hypot(v[0], v[1], v[2]);
  return [v[0] / length, v[1] / length, v[2] / length];
}

function rotate(v, axis, angle) {
  const [kx, ky, kz] = axis;
  const cos = Math.cos(angle);
  const sin = Math.sin(angle);
  const dot = kx * v[0] + ky * v[1] + kz * v[2];
  const cross = [ky * v[2] - kz * v[1], kz * v[0] - kx * v[2], kx * v[1] - ky * v[0]];
  return [0, 1, 2].map((i) => v[i] * cos + cross[i] * sin + axis[i] * dot * (1 - cos));
}

/**
 * Straight-down camera (image up = +y toward the toes), then pitched (top of
 * phone toward/away from the toes) and rolled. Positive pitch looks forward.
 */
function createCamera({ x, y, height, focal, pitchDeg = 0, rollDeg = 0 }) {
  let right = [1, 0, 0];
  let down = [0, -1, 0];
  let forward = [0, 0, -1];
  const pitch = (pitchDeg * Math.PI) / 180;
  const roll = (rollDeg * Math.PI) / 180;
  down = rotate(down, right, pitch);
  forward = rotate(forward, right, pitch);
  right = rotate(right, down, roll);
  forward = rotate(forward, down, roll);
  return {
    center: [x, y, height],
    focal,
    right: normalize(right),
    down: normalize(down),
    forward: normalize(forward),
    project([px, py, pz]) {
      const d = [px - this.center[0], py - this.center[1], pz - this.center[2]];
      const zc = d[0] * this.forward[0] + d[1] * this.forward[1] + d[2] * this.forward[2];
      const xc = d[0] * this.right[0] + d[1] * this.right[1] + d[2] * this.right[2];
      const yc = d[0] * this.down[0] + d[1] * this.down[1] + d[2] * this.down[2];
      return { u: (focal * xc) / zc + IMAGE_WIDTH / 2 - 0.5, v: (focal * yc) / zc + IMAGE_HEIGHT / 2 - 0.5 };
    },
    ray(u, v) {
      const xc = (u + 0.5 - IMAGE_WIDTH / 2) / focal;
      const yc = (v + 0.5 - IMAGE_HEIGHT / 2) / focal;
      return normalize([0, 1, 2].map((i) => this.right[i] * xc + this.down[i] * yc + this.forward[i]));
    },
  };
}

// ─── Ray casting ───────────────────────────────────────────────────────────

function hitFoot(origin, dir, foot) {
  if (dir[2] >= 0) return Infinity;
  // March from the top of the foot down to the floor in 0.25 mm height steps.
  const tTop = (origin[2] - foot.maxHeight) / -dir[2];
  const tFloor = origin[2] / -dir[2];
  const xTop = origin[0] + dir[0] * tTop;
  const yTop = origin[1] + dir[1] * tTop;
  const xFloor = origin[0] + dir[0] * tFloor;
  const yFloor = origin[1] + dir[1] * tFloor;
  const box = foot.bbox;
  if (Math.max(xTop, xFloor) < box.minX || Math.min(xTop, xFloor) > box.maxX) return Infinity;
  if (Math.max(yTop, yFloor) < box.minY || Math.min(yTop, yFloor) > box.maxY) return Infinity;
  for (let z = foot.maxHeight; z >= 0; z -= 0.25) {
    const t = (origin[2] - z) / -dir[2];
    const height = foot.heightAt(origin[0] + dir[0] * t, origin[1] + dir[1] * t);
    if (height >= z) return t;
  }
  return Infinity;
}

function hitLeg(origin, dir, leg) {
  let best = Infinity;
  for (const segment of leg) {
    const ox = origin[0] - segment.x;
    const oy = origin[1] - segment.y;
    const a = dir[0] * dir[0] + dir[1] * dir[1];
    const b = 2 * (ox * dir[0] + oy * dir[1]);
    const c = ox * ox + oy * oy - segment.r * segment.r;
    const discriminant = b * b - 4 * a * c;
    if (a < 1e-12 || discriminant < 0) continue;
    const root = Math.sqrt(discriminant);
    for (const t of [(-b - root) / (2 * a), (-b + root) / (2 * a)]) {
      if (t <= 0 || t >= best) continue;
      const z = origin[2] + dir[2] * t;
      if (z >= segment.z0 && z <= segment.z1) best = t;
    }
    // Cap of the segment seen from above.
    if (dir[2] < 0) {
      const t = (origin[2] - segment.z1) / -dir[2];
      if (t > 0 && t < best) {
        const px = origin[0] + dir[0] * t - segment.x;
        const py = origin[1] + dir[1] * t - segment.y;
        if (px * px + py * py <= segment.r * segment.r) best = t;
      }
    }
  }
  return best;
}

function surfaceColour(scene, x, y, z, isWall) {
  if (isWall) return scene.wallGrey;
  const { card } = scene;
  if (card && x >= card.x && x <= card.x + card.width && y >= card.y && y <= card.y + card.height) {
    if (card.style === 'back') {
      const v = (y - card.y) / card.height;
      // The stripe is near the edge away from the wall on a card back.
      return v > 0.62 && v < 0.8 ? 40 : scene.floorGrey + card.contrast;
    }
    return 70;
  }
  const tile = scene.tileMm;
  const gx = ((x % tile) + tile) % tile;
  const gy = ((y % tile) + tile) % tile;
  const floor = gx < 3 || gy < 3 ? scene.floorGrey - 28 : scene.floorGrey;
  return floor - toeShadowAt(scene, x, y);
}

/**
 * Soft contact shadow on the floor just beyond the toes (light from behind
 * the heel): darkest against the skin, fading to nothing `toeShadow.mm`
 * further out. Real photos often have this, and it is exactly what can pull
 * an edge finder outward.
 */
function toeShadowAt(scene, x, y) {
  const shadow = scene.toeShadow;
  const { foot } = scene;
  if (!shadow || y < foot.heelY + foot.lengthMm * 0.6 || y > foot.heelY + foot.lengthMm + shadow.mm) return 0;
  if (foot.heightAt(x, y) >= 0) return 0;
  for (let k = 0.25; k <= shadow.mm; k += 0.25) {
    if (foot.heightAt(x, y - k) >= 0) return shadow.darkness * (1 - k / shadow.mm);
  }
  return 0;
}

/** Trace one ray; returns { grey, skin: 'foot'|'leg'|null }. */
function trace(scene, camera, u, v) {
  const origin = camera.center;
  const dir = camera.ray(u, v);
  const tFoot = hitFoot(origin, dir, scene.foot);
  const tLeg = scene.leg ? hitLeg(origin, dir, scene.leg) : Infinity;
  let tSurface = Infinity;
  let isWall = false;
  if (dir[2] < 0) tSurface = origin[2] / -dir[2];
  if (scene.wallY !== null) {
    const yAtFloor = origin[1] + dir[1] * tSurface;
    if (yAtFloor < scene.wallY && dir[1] < 0) {
      tSurface = (scene.wallY - origin[1]) / dir[1];
      isWall = true;
    }
  }
  const nearest = Math.min(tFoot, tLeg, tSurface);
  if (nearest === Infinity) return { grey: 0, skin: null };
  if (nearest === tLeg) return { grey: scene.skinGrey - 12, skin: 'leg' };
  if (nearest === tFoot) return { grey: scene.skinGrey, skin: 'foot' };
  const p = [0, 1, 2].map((i) => origin[i] + dir[i] * nearest);
  return { grey: surfaceColour(scene, p[0], p[1], p[2], isWall), skin: null };
}

function renderFrame(scene, camera) {
  // One ray per pixel, then 4x4 supersampling wherever a neighbour differs, so
  // edges land at their true sub-pixel position like a real lens/sensor.
  const colourOf = ({ grey, skin }) => skin
    ? [clamp(grey + 40, 0, 255), grey, clamp(grey - 20, 0, 255)]
    : [grey, grey, grey];
  const base = new Float32Array(IMAGE_WIDTH * IMAGE_HEIGHT * 3);
  for (let v = 0; v < IMAGE_HEIGHT; v++) {
    for (let u = 0; u < IMAGE_WIDTH; u++) {
      const colour = colourOf(trace(scene, camera, u, v));
      base.set(colour, (v * IMAGE_WIDTH + u) * 3);
    }
  }
  const differs = (a, b) => Math.abs(base[a * 3] - base[b * 3]) + Math.abs(base[a * 3 + 1] - base[b * 3 + 1]) > 2;
  const output = new Float32Array(base);
  const n = 4;
  for (let v = 0; v < IMAGE_HEIGHT; v++) {
    for (let u = 0; u < IMAGE_WIDTH; u++) {
      const index = v * IMAGE_WIDTH + u;
      const edge = (u > 0 && differs(index, index - 1)) || (u < IMAGE_WIDTH - 1 && differs(index, index + 1)) ||
        (v > 0 && differs(index, index - IMAGE_WIDTH)) || (v < IMAGE_HEIGHT - 1 && differs(index, index + IMAGE_WIDTH));
      if (!edge) continue;
      const sum = [0, 0, 0];
      for (let sy = 0; sy < n; sy++) {
        for (let sx = 0; sx < n; sx++) {
          const colour = colourOf(trace(scene, camera, u - 0.5 + (sx + 0.5) / n, v - 0.5 + (sy + 0.5) / n));
          sum[0] += colour[0]; sum[1] += colour[1]; sum[2] += colour[2];
        }
      }
      output.set(sum.map((value) => value / (n * n)), index * 3);
    }
  }
  const frame = new cv.Mat(IMAGE_HEIGHT, IMAGE_WIDTH, cv.CV_8UC4);
  let seed = 12345;
  const random = () => ((seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff);
  for (let index = 0; index < IMAGE_WIDTH * IMAGE_HEIGHT; index++) {
    const noise = (random() - 0.5) * (scene.noise ?? 6);
    for (let channel = 0; channel < 3; channel++) {
      frame.data[index * 4 + channel] = clamp(Math.round(output[index * 3 + channel] + noise), 0, 255);
    }
    frame.data[index * 4 + 3] = 255;
  }
  const blurred = new cv.Mat();
  cv.GaussianBlur(frame, blurred, new cv.Size(3, 3), 0);
  frame.delete();
  return blurred;
}

/** Area-coverage probability mask on the model's 384 letterbox grid. */
function renderModelMask(scene, camera, roi, includeLeg) {
  const placement = calculateLetterboxPlacement(roi.width, roi.height, MODEL_SIZE);
  const data = new Float32Array(MODEL_SIZE * MODEL_SIZE);
  const samples = 3;
  const scaleX = roi.width / placement.width;
  const scaleY = roi.height / placement.height;
  for (let my = placement.y; my < placement.y + placement.height; my++) {
    for (let mx = placement.x; mx < placement.x + placement.width; mx++) {
      let covered = 0;
      for (let sy = 0; sy < samples; sy++) {
        for (let sx = 0; sx < samples; sx++) {
          const u = roi.x + (mx - placement.x + (sx + 0.5) / samples) * scaleX - 0.5;
          const v = roi.y + (my - placement.y + (sy + 0.5) / samples) * scaleY - 0.5;
          const { skin } = trace(scene, camera, u, v);
          if (skin === 'foot' || (includeLeg && skin === 'leg')) covered++;
        }
      }
      data[my * MODEL_SIZE + mx] = covered / (samples * samples);
    }
  }
  return { mask: { data, width: MODEL_SIZE, height: MODEL_SIZE }, placement };
}

/**
 * Per-frame model behaviour: the network's 0.5 crossing wanders by a fraction
 * of a model pixel between frames (jitter) and may sit consistently inside or
 * outside the true outline (bias). Modelled as a similarity warp of the
 * probability map about the foot centroid: translation for jitter, scale for
 * jitter and bias. `biasPx` moves the toe outward by that many model pixels.
 */
function perturbModelMask(mask, { dx = 0, dy = 0, scaleJitter = 0, biasPx = 0 }) {
  const { width, height, data } = mask;
  let sumX = 0;
  let sumY = 0;
  let sum = 0;
  let minY = height;
  let maxY = 0;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const value = data[y * width + x];
      if (value >= 0.5) {
        minY = Math.min(minY, y);
        maxY = Math.max(maxY, y);
      }
      sumX += value * x;
      sumY += value * y;
      sum += value;
    }
  }
  if (sum === 0) return mask;
  const cx = sumX / sum;
  const cy = sumY / sum;
  const halfLength = Math.max(1, (maxY - minY) / 2);
  const scale = 1 + scaleJitter + biasPx / halfLength;
  const out = new Float32Array(width * height);
  const sample = (x, y) => {
    if (x < 0 || y < 0 || x > width - 1 || y > height - 1) return 0;
    const x0 = Math.floor(x);
    const y0 = Math.floor(y);
    const x1 = Math.min(width - 1, x0 + 1);
    const y1 = Math.min(height - 1, y0 + 1);
    const fx = x - x0;
    const fy = y - y0;
    return (
      data[y0 * width + x0] * (1 - fx) * (1 - fy) +
      data[y0 * width + x1] * fx * (1 - fy) +
      data[y1 * width + x0] * (1 - fx) * fy +
      data[y1 * width + x1] * fx * fy
    );
  };
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      out[y * width + x] = sample(cx + (x - cx - dx) / scale, cy + (y - cy - dy) / scale);
    }
  }
  return { data: out, width, height };
}

// ─── Scenario layout ───────────────────────────────────────────────────────

/**
 * Place the camera so the scene matches the on-screen guides for an ideal
 * straight-down shot: wall line on the guides' bottom edge, foot centred in
 * the foot guide, card centred in the card guide. Perturbations are applied
 * afterwards to the camera only.
 */
function layoutScene(options) {
  const rois = computeFrameRois(IMAGE_WIDTH, IMAGE_HEIGHT, DISPLAY_WIDTH, DISPLAY_HEIGHT);
  const focal = (options.focalAssumedLayout ?? 985) * SIM_SCALE;
  const pxPerMm = (rois.cardGuide.width * 0.86) / CARD_WIDTH_MM;
  const height = focal / pxPerMm;
  const foot = createFoot({ lengthMm: options.lengthMm, widthMm: options.widthMm, heelY: 0, centerX: 0 });
  const footGuideCenterU = rois.footGuide.x + rois.footGuide.width / 2;
  const wallV = rois.footGuide.y + rois.footGuide.height - 4;
  const cameraX = foot.centerX - (footGuideCenterU - IMAGE_WIDTH / 2) / pxPerMm;
  const cameraY = (wallV + 0.5 - IMAGE_HEIGHT / 2) / pxPerMm; // wall (y=0) lands on wallV
  const cardGuideCenterU = rois.cardGuide.x + rois.cardGuide.width / 2;
  const cardCenterX = cameraX + (cardGuideCenterU - IMAGE_WIDTH / 2) / pxPerMm;
  const card = {
    x: cardCenterX - CARD_WIDTH_MM / 2,
    y: options.cardGap ?? 0,
    width: CARD_WIDTH_MM,
    height: CARD_HEIGHT_MM,
    style: options.cardStyle ?? 'front',
    contrast: options.cardContrast ?? 20,
  };
  const scene = {
    foot,
    leg: options.leg === false ? null : createLeg(foot),
    card,
    wallY: options.wall === false ? null : 0,
    floorGrey: 205,
    wallGrey: 175,
    skinGrey: 150,
    tileMm: 300,
    noise: options.noise ?? 6,
    toeShadow: options.toeShadow ?? null,
  };
  const camera = createCamera({
    x: cameraX + (options.offsetXmm ?? 0),
    y: cameraY + (options.offsetYmm ?? 0),
    height: height * (options.heightScale ?? 1),
    focal: (options.focal ?? 985) * SIM_SCALE,
    pitchDeg: options.pitchDeg ?? 0,
    rollDeg: options.rollDeg ?? 0,
  });
  if (options.pitchDeg || options.rollDeg) {
    // A user re-aims a tilted phone until the card sits in its guide: shift
    // the camera (keeping height and tilt) so the card centre lands there.
    const target = { u: cardGuideCenterU, v: rois.cardGuide.y + rois.cardGuide.height / 2 };
    for (let iteration = 0; iteration < 6; iteration++) {
      const seen = camera.project([card.x + card.width / 2, card.y + card.height / 2, 0]);
      camera.center[0] += (seen.u - target.u) / pxPerMm;
      camera.center[1] -= (seen.v - target.v) / pxPerMm;
    }
  }
  return { scene, camera, rois, nominalHeight: height };
}

/** Write an RGBA Mat as PNG (debug only). */
function writePng(file, mat) {
  const zlib = require('node:zlib');
  const width = mat.cols;
  const height = mat.rows;
  const raw = Buffer.alloc((width * 4 + 1) * height);
  for (let y = 0; y < height; y++) {
    raw[y * (width * 4 + 1)] = 0;
    Buffer.from(mat.data.buffer, mat.data.byteOffset + y * width * 4, width * 4).copy(raw, y * (width * 4 + 1) + 1);
  }
  const crcTable = Array.from({ length: 256 }, (_, n) => {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    return c >>> 0;
  });
  const crc = (buffer) => {
    let c = 0xffffffff;
    for (const byte of buffer) c = crcTable[(c ^ byte) & 0xff] ^ (c >>> 8);
    return (c ^ 0xffffffff) >>> 0;
  };
  const chunk = (type, data) => {
    const length = Buffer.alloc(4);
    length.writeUInt32BE(data.length);
    const body = Buffer.concat([Buffer.from(type), data]);
    const sum = Buffer.alloc(4);
    sum.writeUInt32BE(crc(body));
    return Buffer.concat([length, body, sum]);
  };
  const header = Buffer.alloc(13);
  header.writeUInt32BE(width, 0);
  header.writeUInt32BE(height, 4);
  header[8] = 8;
  header[9] = 6;
  fs.writeFileSync(file, Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    chunk('IHDR', header),
    chunk('IDAT', zlib.deflateSync(raw)),
    chunk('IEND', Buffer.alloc(0)),
  ]));
}

function dumpDebugImage(file, frame, rois, analysis) {
  const image = frame.clone();
  const green = new cv.Scalar(0, 200, 0, 255);
  const blue = new cv.Scalar(60, 60, 255, 255);
  const red = new cv.Scalar(255, 0, 0, 255);
  const rect = (roi, colour) => cv.rectangle(
    image,
    new cv.Point(Math.round(roi.x), Math.round(roi.y)),
    new cv.Point(Math.round(roi.x + roi.width), Math.round(roi.y + roi.height)),
    colour,
    2
  );
  rect(rois.footRoi, blue);
  if (rois.cardGuide) rect(rois.cardGuide, green);
  const corners = analysis.cardDetection.corners;
  if (corners) {
    for (let i = 0; i < 4; i++) {
      const a = corners[i];
      const b = corners[(i + 1) % 4];
      cv.line(image, new cv.Point(Math.round(a.x), Math.round(a.y)), new cv.Point(Math.round(b.x), Math.round(b.y)), green, 2);
    }
  }
  const points = analysis.footContour?.contourPoints ?? [];
  for (let i = 0; i < points.length; i++) {
    const a = points[i];
    const b = points[(i + 1) % points.length];
    cv.line(image, new cv.Point(Math.round(a.x), Math.round(a.y)), new cv.Point(Math.round(b.x), Math.round(b.y)), red, 2);
  }
  writePng(file, image);
  image.delete();
}

// --sensor: feed the camera's true tilt (as a phone's gravity sensor would,
// with a deliberate pitch error) instead of the "held level" prior.
const SENSOR_MODE = process.argv.includes('--sensor');
const SENSOR_ERROR_DEG = 1;
function sensorTiltPrior(camera, errorDeg) {
  // World "down" (0,0,-1) in camera axes: x right, y down, z forward.
  let down = [-camera.right[2], -camera.down[2], -camera.forward[2]];
  down = rotate(down, [1, 0, 0], (errorDeg * Math.PI) / 180);
  return { down: normalize(down), sigmaRad: (1.5 * Math.PI) / 180 };
}

function runScenario(options) {
  const { scene, camera, rois, nominalHeight } = layoutScene(options);
  const frame = renderFrame(scene, camera);
  let smallFrame = null;
  try {
    const { mask, placement } = renderModelMask(scene, camera, rois.footRoi, options.maskIncludesLeg ?? true);
    const temporal = options.maskJitterPx !== undefined || options.maskBiasPx !== undefined;
    let seed = options.seed ?? 777;
    const random = () => ((seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff);
    const frameCount = temporal ? (options.frames ?? 14) : 8;
    // As the app does: analyse a 720p-sized copy; the card is read on the
    // full-resolution frame. Results are mapped back to full-resolution pixels.
    const size = analysisFrameSize(IMAGE_WIDTH, IMAGE_HEIGHT);
    const down = size.scale > 1.05;
    const scaleRect = (r) => (r ? { x: r.x / size.scale, y: r.y / size.scale, width: r.width / size.scale, height: r.height / size.scale } : r);
    const analysisRois = down
      ? { footGuide: scaleRect(rois.footGuide), footRoi: scaleRect(rois.footRoi), cardGuide: scaleRect(rois.cardGuide) }
      : rois;
    if (down && !smallFrame) {
      smallFrame = new cv.Mat();
      cv.resize(frame, smallFrame, new cv.Size(size.width, size.height), 0, 0, cv.INTER_AREA);
    }
    const analyze = (frameMask) => analyzeFrame({
      src: down ? smallFrame : frame,
      frameWidth: size.width,
      frameHeight: size.height,
      rois: analysisRois,
      segmentation: { mask: frameMask, roi: analysisRois.footRoi, placement },
      refineToeEdge: options.refineToeEdge,
      tiltPrior: SENSOR_MODE ? sensorTiltPrior(camera, SENSOR_ERROR_DEG) : undefined,
      cardSource: down ? { image: frame, originX: 0, originY: 0, scale: size.scale } : null,
    });
    const staticAnalysis = temporal ? null : analyze(mask);
    const tracker = new FootTracker();
    const cardTracker = new CardTracker();
    let update = null;
    let calibration = null;
    let analysis = staticAnalysis;
    let framesToLock = null;
    for (let index = 0; index < frameCount; index++) {
      const timestamp = 1000 + index * 100;
      if (temporal) {
        const jitter = options.maskJitterPx ?? 0;
        analysis = analyze(perturbModelMask(mask, {
          dx: (random() - 0.5) * 2 * jitter,
          dy: (random() - 0.5) * 2 * jitter,
          scaleJitter: (random() - 0.5) * 2 * jitter * 0.004,
          biasPx: options.maskBiasPx ?? 0,
        }));
      }
      const cardTracking = cardTracker.update(analysis.cardDetection, size.width, size.height, timestamp);
      calibration = buildFrameCalibration(analysis.cardDetection, cardTracking, false, analysis.footOutsideGuide || analysis.heelHidden || analysis.noWall);
      update = tracker.update(analysis.footContour, calibration, timestamp);
      if (process.argv.includes('--verbose') && analysis.footContour?.toeRefinement) {
        console.log('  toe refinement', JSON.stringify(analysis.footContour.toeRefinement));
      }
      if (update.measurement && framesToLock === null) {
        framesToLock = index + 1;
        if (temporal) break;
      }
    }
    analysis.calibration = calibration;
    const dumpDir = process.argv.find((arg) => arg.startsWith('--dump='))?.slice(7);
    if (dumpDir) {
      fs.mkdirSync(dumpDir, { recursive: true });
      dumpDebugImage(path.join(dumpDir, options.name.replace(/[^a-z0-9]+/gi, '_') + '.png'), frame, rois, analysis);
    }
    const truth = { lengthMm: options.lengthMm, widthMm: createFoot(options).rulerWidthMm };
    const corners = analysis.cardDetection.corners?.map((point) => ({
      x: (point.x + 0.5) * size.scale - 0.5,
      y: (point.y + 0.5) * size.scale - 0.5,
    }));
    let cornerError = null;
    if (corners) {
      const c = scene.card;
      const truthCorners = [[c.x, c.y], [c.x + c.width, c.y], [c.x + c.width, c.y + c.height], [c.x, c.y + c.height]]
        .map(([x, y]) => camera.project([x, y, 0]));
      if (process.argv.includes('--verbose')) {
        console.log('  corner offsets', truthCorners.map((t) => {
          const q = corners.reduce((best, point) => Math.hypot(point.x - t.u, point.y - t.v) < Math.hypot(best.x - t.u, best.y - t.v) ? point : best);
          return `(${(q.x - t.u).toFixed(2)},${(q.y - t.v).toFixed(2)})`;
        }).join(' '));
        const { wallReferenceFromCard, estimateCameraCenter } = require('../src/lib/calculations/footGeometry.ts');
        const { nominalFocalPx } = require('../src/lib/pipeline/analyzeFrame.ts');
        const h = analysis.cardDetection.homography;
        const wall = wallReferenceFromCard(corners, h);
        const cam = estimateCameraCenter(h, IMAGE_WIDTH, IMAGE_HEIGHT, nominalFocalPx(IMAGE_WIDTH, IMAGE_HEIGHT));
        console.log('  wall plane', JSON.stringify(wall?.planeLine), 'normal', JSON.stringify(wall?.planeNormal));
        console.log('  camera est', JSON.stringify(cam), 'true', camera.center.map((v) => v.toFixed(1)).join(','), 'card origin', c.x.toFixed(1), c.y);
        const f = analysis.footContour;
        const floorAt = (pt) => { const d = camera.ray(pt.x, pt.y); const t = camera.center[2] / -d[2]; return [camera.center[0] + d[0] * t, camera.center[1] + d[1] * t].map((v) => v.toFixed(2)).join(','); };
        if (f?.detected) console.log('  world toe', floorAt(f.toePoint), 'heel', floorAt(f.heelPoint), 'width', floorAt(f.widestPoints[0]), floorAt(f.widestPoints[1]));
        if (f?.detected) console.log('  foot px', f.lengthPx.toFixed(1), f.widthPx.toFixed(1), 'heel', JSON.stringify(f.heelPoint), 'toe', JSON.stringify(f.toePoint));
      }
      cornerError = Math.max(...truthCorners.map((t) => Math.min(...corners.map((q) => Math.hypot(q.x - t.u, q.y - t.v)))));
    }
    const measurement = update?.measurement ?? null;
    return {
      options,
      framesToLock,
      cornerError,
      cameraHeight: camera.center[2],
      nominalHeight,
      card: analysis.cardDetection,
      foot: analysis.footContour,
      outsideGuide: analysis.footOutsideGuide,
      calibration: analysis.calibration,
      measurement,
      lengthError: measurement ? measurement.lengthMm - truth.lengthMm : null,
      widthError: measurement ? measurement.widthMm - truth.widthMm : null,
      reason: measurement
        ? null
        : !analysis.cardDetection.detected
          ? 'card not found'
          : !analysis.cardDetection.measurementReady
            ? `card ${analysis.cardDetection.issue}`
            : !analysis.footContour?.detected
              ? 'foot not found'
              : analysis.footOutsideGuide
                ? 'foot outside guide'
                : analysis.heelHidden
                  ? 'heel hidden'
                  : !analysis.calibration
                  ? 'no calibration'
                  : 'tracker rejected sample',
    };
  } finally {
    frame.delete();
    smallFrame?.delete();
  }
}

// ─── Scenario matrix ───────────────────────────────────────────────────────

function scenarios() {
  const list = [];
  const base = { lengthMm: 255, widthMm: 100 };
  list.push({ name: 'ideal straight-down', ...base });
  for (const [lengthMm, widthMm] of [[225, 88], [285, 110]]) {
    list.push({ name: `foot ${lengthMm}x${widthMm}`, lengthMm, widthMm });
  }
  for (const pitchDeg of [-8, 8]) list.push({ name: `pitch ${pitchDeg}°`, ...base, pitchDeg });
  for (const rollDeg of [-6, 6]) list.push({ name: `roll ${rollDeg}°`, ...base, rollDeg });
  for (const heightScale of [0.9, 1.12]) list.push({ name: `height x${heightScale}`, ...base, heightScale });
  for (const offsetYmm of [-30, 25]) list.push({ name: `camera ${offsetYmm > 0 ? 'toward toes' : 'toward heel'} ${Math.abs(offsetYmm)}mm`, ...base, offsetYmm });
  for (const focal of [900, 1100]) list.push({ name: `true focal ${focal}px`, ...base, focal });
  list.push({ name: 'card back on light floor', ...base, cardStyle: 'back', cardContrast: 18 });
  // The leg hides the heel from above; contact with the wall can't be seen,
  // so the frame must be refused rather than measured.
  list.push({ name: 'leg hides heel (refused)', ...base, maskIncludesLeg: false, expectReason: 'heel hidden' });
  list.push({ name: 'noisy sensor', ...base, noise: 24 });
  list.push({ name: 'combined tilt + low phone', ...base, pitchDeg: 6, rollDeg: -4, heightScale: 0.92, focal: 1050 });
  // Frame-to-frame model flicker: each frame gets its own mask wobble; the
  // tracker must still lock within the frame budget and the median must hold.
  list.push({ name: 'toe contact shadow', ...base, toeShadow: { mm: 3, darkness: 30 } });
  list.push({ name: 'dark toe shadow + bias', ...base, toeShadow: { mm: 4, darkness: 50 }, maskJitterPx: 0, maskBiasPx: 1 });
  list.push({ name: 'mask flicker ±1px', ...base, maskJitterPx: 1 });
  list.push({ name: 'mask flicker ±2px', ...base, maskJitterPx: 2, seed: 4242 });
  return list;
}

/**
 * Sensitivity to a model that is consistently too fat or too thin at the
 * toe: not a pass/fail scenario (no geometry can undo a biased network),
 * but it shows how many millimetres one model pixel of bias costs, which is
 * the target the real-data validation loop must hold the model to.
 */
function biasScenarios() {
  const base = { lengthMm: 255, widthMm: 100, maskJitterPx: 0 };
  return [-2, -1, 1, 2].map((maskBiasPx) => ({ name: `model bias ${maskBiasPx > 0 ? '+' : ''}${maskBiasPx}px`, ...base, maskBiasPx }));
  return list;
}

function format(value) {
  return value === null ? '   —  ' : `${value >= 0 ? '+' : ''}${value.toFixed(1).padStart(5)}`;
}

function main() {
  const check = process.argv.includes('--check');
  const only = process.argv.find((arg) => arg.startsWith('--only='))?.slice(7);
  const results = [];
  for (const scenario of scenarios()) {
    if (only && !scenario.name.includes(only)) continue;
    const started = Date.now();
    const result = runScenario(scenario);
    results.push(result);
    console.log(
      `${scenario.name.padEnd(28)} length ${format(result.lengthError)} mm  width ${format(result.widthError)} mm` +
        `  camera ${result.cameraHeight.toFixed(0)}mm` +
        (result.cornerError !== null ? `  card±${result.cornerError.toFixed(2)}px` : '') +
        (result.framesToLock && result.options.maskJitterPx !== undefined ? `  lock@${result.framesToLock}f` : '') +
        (result.reason ? `  ✗ ${result.reason}` : '') +
        `  (${((Date.now() - started) / 1000).toFixed(1)}s)`
    );
  }
  const expected = results.filter((result) => result.options.expectReason);
  const measured = results.filter((result) => result.measurement && !result.options.expectReason);
  const lengthErrors = measured.map((result) => Math.abs(result.lengthError));
  const widthErrors = measured.map((result) => Math.abs(result.widthError));
  const mean = (values) => values.reduce((sum, value) => sum + value, 0) / Math.max(1, values.length);
  console.log(
    `\nmeasured ${measured.length}/${results.length}` +
      `  length MAE ${mean(lengthErrors).toFixed(2)} max ${Math.max(0, ...lengthErrors).toFixed(2)} mm` +
      `  width MAE ${mean(widthErrors).toFixed(2)} max ${Math.max(0, ...widthErrors).toFixed(2)} mm`
  );
  if (process.argv.includes('--bias')) {
    console.log('\nModel bias sensitivity (informational):');
    for (const scenario of biasScenarios()) {
      const result = runScenario(scenario);
      console.log(`${scenario.name.padEnd(28)} length ${format(result.lengthError)} mm  width ${format(result.widthError)} mm` +
        (result.reason ? `  ✗ ${result.reason}` : ''));
    }
  }
  if (check) {
    const failures = [];
    const slow = measured.filter((result) => result.options.maskJitterPx !== undefined && result.framesToLock > 12);
    if (slow.length > 0) failures.push(`flicker scenarios took too long to lock: ${slow.map((r) => r.options.name).join(', ')}`);
    if (measured.length !== results.length - expected.length) failures.push('every scenario must produce a measurement');
    const wrong = expected.filter((result) => result.reason !== result.options.expectReason);
    if (wrong.length > 0) failures.push(`expected refusals did not happen: ${wrong.map((r) => `${r.options.name} (${r.reason ?? 'measured'})`).join(', ')}`);
    if (Math.max(0, ...lengthErrors) > 3) failures.push('length error above 3 mm');
    if (Math.max(0, ...widthErrors) > 4) failures.push('width error above 4 mm');
    if (failures.length > 0) {
      console.error(`FAILED: ${failures.join('; ')}`);
      process.exit(1);
    }
    console.log('Accuracy simulation within tolerance.');
  }
}

if (require.main === module) main();
module.exports = { layoutScene, renderFrame, renderModelMask, runScenario, scenarios, writePng };
