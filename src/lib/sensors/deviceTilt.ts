/**
 * Phone tilt from the orientation sensor, as a prior for the card pose.
 *
 * A length is extrapolated about 250 mm from a 54 mm card, so a camera tilt
 * of 1° changes it by roughly 2 mm, while the card's own foreshortening only
 * pins the tilt to a few degrees (a 2 px corner error reads as 3-5°). The
 * gravity direction from the phone is far more precise. Without a reading
 * (desktop, permission denied) the pipeline falls back to a weak "held
 * level" prior.
 *
 * Axes (W3C DeviceOrientation): device x to the right of the screen, y to
 * its top, z out of the screen; beta about x, gamma about y. For the rear
 * camera in a portrait frame the camera axes are x = device x,
 * y = -device y (image down), z = -device z (looking out of the back).
 */
import type { CameraTiltPrior } from '@/lib/calculations/homography';

/** Sensor + camera-mounting uncertainty (1 sigma). */
const SENSOR_TILT_SIGMA_DEG = 1.5;
/**
 * A reading older than this is not used. Phones that take 1-3 s per frame
 * block the page, and the browser then delivers motion events about once a
 * second, so a tighter limit discarded every reading. The scan needs the
 * phone held still anyway, so gravity barely changes within this window.
 */
const MAX_READING_AGE_MS = 3000;
/** Exponential smoothing of hand tremor. */
const SMOOTHING = 0.35;

/** Low-pass weight per accelerometer event: gravity, not hand movement. */
const GRAVITY_SMOOTHING = 0.12;

type TiltSource = 'orientation' | 'motion';

interface TiltReading {
  /** Unit floor direction in camera axes (x right, y image-down, z forward). */
  down: [number, number, number];
  at: number;
  source: TiltSource;
}

let latest: TiltReading | null = null;
let listening = false;
/** Diagnostics for the dev upload: what the browser actually delivered. */
const diag = { enableCalls: 0, enabled: '', orientationEvents: 0, orientationNull: 0, motionEvents: 0, motionRejected: 0, last: '' };
/** When the orientation sensor last gave usable angles (0 = never). */
let lastOrientationAt = 0;

function normalized(v: [number, number, number]): [number, number, number] | null {
  const length = Math.hypot(v[0], v[1], v[2]);
  return length > 1e-6 ? [v[0] / length, v[1] / length, v[2] / length] : null;
}

function store(down: [number, number, number], source: TiltSource, smoothing: number): void {
  const now = performance.now();
  const previous = latest && latest.source === source && now - latest.at < MAX_READING_AGE_MS ? latest.down : null;
  const mixed = previous
    ? normalized([
        previous[0] + (down[0] - previous[0]) * smoothing,
        previous[1] + (down[1] - previous[1]) * smoothing,
        previous[2] + (down[2] - previous[2]) * smoothing,
      ])
    : down;
  if (mixed) latest = { down: mixed, at: now, source };
}

function handleOrientation(event: DeviceOrientationEvent): void {
  diag.orientationEvents++;
  const { beta, gamma } = event;
  if (beta === null || gamma === null) diag.orientationNull++;
  // Phones without a gyroscope fire this event with null angles.
  if (beta === null || gamma === null || !Number.isFinite(beta) || !Number.isFinite(gamma)) return;
  // Only a roughly face-up phone is meaningful here.
  if (Math.abs(beta) > 80) return;
  lastOrientationAt = performance.now();
  store(tiltPriorFromAngles(beta, gamma).down as [number, number, number], 'orientation', SMOOTHING);
}

/**
 * Gravity from the accelerometer, which every phone has: the fallback when
 * the orientation event gives nothing (no gyroscope, common on budget
 * Android phones). At rest the reading is the reaction to gravity, so the
 * floor direction is its negative.
 */
function handleMotion(event: DeviceMotionEvent): void {
  diag.motionEvents++;
  const a = event.accelerationIncludingGravity;
  if (a) diag.last = `${a.x?.toFixed(1)},${a.y?.toFixed(1)},${a.z?.toFixed(1)}`;
  // A live orientation sensor is smoother; but some phones send it once and
  // then stop, so only a recent orientation reading takes precedence.
  if (performance.now() - lastOrientationAt < MAX_READING_AGE_MS) return;
  if (!a || a.x === null || a.y === null || a.z === null) return;
  const g = Math.hypot(a.x, a.y, a.z);
  // Shaking or free fall: not a gravity reading.
  if (!(g > 7.8 && g < 11.8)) {
    diag.motionRejected++;
    return;
  }
  // Android reports the reaction to gravity (+z with the screen up), iOS
  // the opposite, and browsers can't be told apart reliably (Android Chrome
  // now has iOS's requestPermission too). The camera must look at the
  // floor, i.e. the screen faces up, so the sign of z settles it.
  // Device floor direction is -sign·a; camera axes are (x, -y, -z).
  const sign = a.z >= 0 ? 1 : -1;
  const down = normalized([-sign * a.x, sign * a.y, sign * a.z]);
  if (!down || down[2] < Math.cos((80 * Math.PI) / 180)) return;
  store(down, 'motion', GRAVITY_SMOOTHING);
}

/** One-line sensor report for the dev upload. */
export function tiltDiagnostics(): string {
  const secure = typeof window !== 'undefined' ? window.isSecureContext : false;
  const angle = typeof screen !== 'undefined' ? screen.orientation?.angle ?? 'n/a' : 'n/a';
  const age = latest ? `${Math.round(performance.now() - latest.at)}ms` : 'never';
  return `secure:${secure} calls:${diag.enableCalls} enabled:${diag.enabled || '-'} orient:${diag.orientationEvents}(null ${diag.orientationNull}) motion:${diag.motionEvents}(rej ${diag.motionRejected}) last:${diag.last || '-'} age:${age} screen:${angle}`;
}

/** Which sensor the latest fresh reading came from, for diagnostics. */
export function tiltSourceNow(): TiltSource | 'none' {
  return latest && performance.now() - latest.at <= MAX_READING_AGE_MS ? latest.source : 'none';
}

/**
 * Start listening. Call from a user gesture: iOS asks for permission there
 * and refuses the request anywhere else. Resolves false when unavailable.
 */
export async function enableDeviceTilt(): Promise<boolean> {
  if (typeof window === 'undefined') return false;
  diag.enableCalls++;
  const w = window as unknown as {
    DeviceOrientationEvent?: { requestPermission?: () => Promise<string> };
    DeviceMotionEvent?: { requestPermission?: () => Promise<string> };
  };
  const ios = typeof w.DeviceOrientationEvent?.requestPermission === 'function'
    || typeof w.DeviceMotionEvent?.requestPermission === 'function';
  let any = false;
  if (w.DeviceOrientationEvent) {
    let granted = true;
    if (typeof w.DeviceOrientationEvent.requestPermission === 'function') {
      try {
        granted = (await w.DeviceOrientationEvent.requestPermission()) === 'granted';
      } catch {
        granted = false;
      }
    }
    if (granted) {
      if (!listening) window.addEventListener('deviceorientation', handleOrientation);
      any = true;
    }
  }
  if (w.DeviceMotionEvent) {
    let granted = true;
    if (typeof w.DeviceMotionEvent.requestPermission === 'function') {
      try {
        granted = (await w.DeviceMotionEvent.requestPermission()) === 'granted';
      } catch {
        granted = false;
      }
    }
    if (granted) {
      if (!listening) window.addEventListener('devicemotion', handleMotion);
      any = true;
    }
  }
  listening = listening || any;
  diag.enabled = `${any ? 'yes' : 'no'}${ios ? ' perm' : ''} orient:${!!w.DeviceOrientationEvent} motion:${!!w.DeviceMotionEvent}`;
  return any;
}

/** Floor direction in camera coordinates for a portrait rear-camera frame. */
export function tiltPriorFromAngles(betaDeg: number, gammaDeg: number): CameraTiltPrior {
  const beta = (betaDeg * Math.PI) / 180;
  const gamma = (gammaDeg * Math.PI) / 180;
  return {
    down: [Math.cos(beta) * Math.sin(gamma), Math.sin(beta), Math.cos(beta) * Math.cos(gamma)],
    sigmaRad: (SENSOR_TILT_SIGMA_DEG * Math.PI) / 180,
  };
}

/** Angle between the camera axis and straight down, in degrees. */
export function tiltFromVerticalDeg(prior: CameraTiltPrior): number {
  return (Math.acos(Math.max(-1, Math.min(1, prior.down[2]))) * 180) / Math.PI;
}

/**
 * The current tilt prior for a frame, or undefined when there is no fresh
 * reading or the frame is not the portrait orientation the axes assume.
 */
export function currentTiltPrior(frameWidth: number, frameHeight: number): CameraTiltPrior | undefined {
  if (!latest || performance.now() - latest.at > MAX_READING_AGE_MS) return undefined;
  if (frameWidth > frameHeight) return undefined;
  const angle = typeof screen !== 'undefined' ? screen.orientation?.angle ?? 0 : 0;
  if (angle !== 0) return undefined;
  return { down: [...latest.down], sigmaRad: (SENSOR_TILT_SIGMA_DEG * Math.PI) / 180 };
}
