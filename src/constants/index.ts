// ─── Application constants ──────────────────────────────────────────────────

// Standard ISO/IEC 7810 ID-1 card dimensions (credit card, ID card)
export const CARD_WIDTH_MM = 85.60;
export const CARD_HEIGHT_MM = 53.98;
export const CARD_ASPECT_RATIO = CARD_WIDTH_MM / CARD_HEIGHT_MM; // ~1.586

// Detection thresholds
export const CARD_MIN_AREA_RATIO = 0.005; // card must be at least 0.5% of frame area
export const CARD_MAX_AREA_RATIO = 0.60;  // card can't be more than 60% of frame
export const CARD_MIN_MEASUREMENT_AREA_RATIO = 0.012;
export const CARD_MAX_MEASUREMENT_AREA_RATIO = 0.18;
export const CARD_CONFIDENCE_THRESHOLD = 0.64;
export const CARD_MIN_EDGE_CONSISTENCY = 0.68;
export const CARD_MIN_PERSPECTIVE_SCORE = 0.62;
// Phones without a GPU analyse a frame every 1-5 s, so the trackers count
// good frames and tolerate slow or failed ones in between; the agreement
// checks (6 mm length range etc.) are what keep the result accurate.
export const CARD_TRACK_TARGET_SAMPLES = 2;
/**
 * Live video follows the accepted card outline between frames and runs the
 * full card search on every Nth frame (a phone spends most of a frame on the
 * search; following also keeps the outline from jumping).
 */
export const CARD_FULL_SEARCH_EVERY = 4;
/** How long a measurement that passed every gate stays saveable (ms). */
export const CAPTURE_HOLD_MS = 4000;
/** Saved on its own this long after a result passes every gate (ms); shorter than CAPTURE_HOLD_MS. */
export const AUTO_SAVE_DELAY_MS = 800;
export const CARD_TRACK_MIN_SAMPLE_INTERVAL_MS = 80;
export const CARD_TRACK_MAX_GAP_MS = 8000;
export const CARD_TRACK_MAX_MISSES = 4;
export const CARD_TRACK_MAX_CENTER_SHIFT_RATIO = 0.035;
/** How far the whole card may move in the picture between two checks (hand drift). */
export const CARD_TRACK_MAX_MOVE_RATIO = 0.08;
export const CARD_TRACK_MAX_SCALE_SHIFT = 0.08;
export const CARD_TRACK_MAX_ANGLE_SHIFT_RAD = (8 * Math.PI) / 180;

// Foot search limits
export const FOOT_MAX_CARD_DISTANCE_MM = 500;

// Custom FootNet segmenter deployment contract.
export const FOOT_SEGMENTER_MODEL_PATH = '/models/foot_segmenter_fp16_metadata.tflite';
export const FOOT_SEGMENTER_WASM_PATH = '/mediapipe/wasm';
export const FOOT_SEGMENTER_IMAGE_SIZE = 384;
export const FOOT_SEGMENTER_THRESHOLD = 0.5;

// Frame processing settings
export const PROCESS_MIN_INTERVAL_MS = 80;
export const PROCESS_MAX_INTERVAL_MS = 240;
export const PROCESS_TIME_SAFETY_FACTOR = 1.35;

// Placement zones are normalized display coordinates and are mapped back
// through the video's object-cover crop before detection/inference.
// Both guides end on the same line: the wall the heel and the card touch.
// The card guide keeps a margin from the screen edge so a card that looks
// larger (phone held lower) is not cut off by the frame.
export const FOOT_GUIDE_RECT = { x: 90 / 640, y: 50 / 480, width: 330 / 640, height: 400 / 480 };
export const CARD_GUIDE_LAYOUT = {
  x: 440 / 640,
  bottom: 30 / 480,
  width: 155 / 640,
} as const;

// Temporal foot tracking: seven consistent observations, at least 80 ms apart.
// Phone frames scatter about 3 mm (1 sigma) around their median; the median of
// seven is about 15% closer to it than the median of five, for about two more
// frames (0.6 s) of holding still.
export const FOOT_TRACK_TARGET_SAMPLES = 7;
export const FOOT_TRACK_MIN_SAMPLE_INTERVAL_MS = 80;
export const FOOT_TRACK_MIN_DURATION_MS = 480;
export const FOOT_TRACK_MAX_GAP_MS = 8000;
export const FOOT_TRACK_MAX_MISSES = 6;
export const FOOT_TRACK_RESET_AFTER_OUTLIERS = 2;
// Lock a result only when the frames agree in millimetres, not just in
// percent: a 4.5% spread is 11 mm on an adult foot, two full shoe sizes.
// Trimmed range = spread of the window after dropping one extreme per side.
export const FOOT_TRACK_MAX_LENGTH_RANGE_MM = 5;
export const FOOT_TRACK_MAX_WIDTH_RANGE_MM = 9;

// Measurement uncertainty (1 sigma) used to flag "between two sizes".
// The systematic part covers what frame-to-frame agreement cannot show
// (mask bias at the toe, card printing, parallax model); the simulator
// stays well inside it and real validation data should be used to tune it.
export const LENGTH_SYSTEMATIC_SIGMA_MM = 1.0;
// A foot may be this much longer than a size's listed foot length and still
// get that size; beyond it the next size up is recommended.
export const SHOE_SIZE_LENGTH_GRACE_MM = 1.0;

// Without a gravity reading the camera is assumed to be held roughly level
// (the app asks for a straight-down shot), within this 1-sigma tilt. The
// card's own foreshortening is too weak a tilt cue to extrapolate 250 mm.
export const CAMERA_LEVEL_PRIOR_SIGMA_DEG = 3;
/**
 * The same assumption when the whole card outline is fitted at once: about
 * 140 edge points show the tilt far better than four corners do. On frames
 * with a gravity reading, people held the phone 4-11 degrees off level, and
 * the outline alone agreed with the sensor within about 1 degree on most.
 */
export const CARD_POSE_LEVEL_SIGMA_DEG = 6;
/** Whole-card outlines scoring less than this are not trusted (see cardPose.ts). */
export const CARD_POSE_MIN_SCORE = 0.8;

/**
 * Heel-against-wall length runs from the wall line to the toe, so it is only
 * right if the heel really touches the wall. When the visible outline stops
 * more than this short of the wall line (a raised knee or the shin covering
 * the heel), contact can't be confirmed and the frame is not measured.
 * Real phone frames with the heel at the wall: 0–6.3 mm; a hidden heel that
 * read 26 mm short: 16.7 mm.
 */
export const HEEL_VISIBLE_MAX_GAP_MM = 10;
// With a gravity reading, frames from a phone tilted further than this are
// not measured (the user is asked to hold it level). The simulation with a
// sensor reading measures within 1 mm at 12° pitch or roll; people hold a
// phone 8-11° off level without noticing, which an 8° limit kept refusing.
export const MAX_CAMERA_TILT_DEG = 12;
// Card corners must fit a pinhole camera within this RMS (px at 720 wide).
export const CARD_CAMERA_FIT_MAX_RMS_PX = 1.2;
/**
 * Short side of the frame the live pipeline analyses. The camera is asked
 * for 1080p; the foot is segmented and traced on a 720p-sized copy (the cost
 * the phone was tuned for) while the card is read at full resolution.
 */
export const ANALYSIS_SHORT_SIDE_PX = 720;

// Shoe size lookup table: [foot length in mm, EU, US Men, US Women, UK]
export interface ShoeSizeEntry {
  lengthMm: number;
  eu: string;
  usMen: string;
  usWomen: string;
  uk: string;
}

export const SHOE_SIZE_TABLE: ShoeSizeEntry[] = [
  { lengthMm: 215, eu: '34',   usMen: '3',    usWomen: '4.5', uk: '2' },
  { lengthMm: 220, eu: '35',   usMen: '3.5',  usWomen: '5',   uk: '2.5' },
  { lengthMm: 225, eu: '36',   usMen: '4',    usWomen: '5.5', uk: '3' },
  { lengthMm: 230, eu: '37',   usMen: '4.5',  usWomen: '6',   uk: '3.5' },
  { lengthMm: 235, eu: '37',   usMen: '5',    usWomen: '6.5', uk: '4' },
  { lengthMm: 240, eu: '38',   usMen: '5.5',  usWomen: '7',   uk: '4.5' },
  { lengthMm: 245, eu: '39',   usMen: '6',    usWomen: '7.5', uk: '5' },
  { lengthMm: 250, eu: '39',   usMen: '6.5',  usWomen: '8',   uk: '5.5' },
  { lengthMm: 255, eu: '40',   usMen: '7',    usWomen: '8.5', uk: '6' },
  { lengthMm: 260, eu: '41',   usMen: '7.5',  usWomen: '9',   uk: '6.5' },
  { lengthMm: 265, eu: '42',   usMen: '8',    usWomen: '9.5', uk: '7' },
  { lengthMm: 270, eu: '42',   usMen: '8.5',  usWomen: '10',  uk: '7.5' },
  { lengthMm: 275, eu: '43',   usMen: '9',    usWomen: '10.5',uk: '8' },
  { lengthMm: 280, eu: '44',   usMen: '9.5',  usWomen: '11',  uk: '8.5' },
  { lengthMm: 285, eu: '44',   usMen: '10',   usWomen: '11.5',uk: '9' },
  { lengthMm: 290, eu: '45',   usMen: '10.5', usWomen: '12',  uk: '9.5' },
  { lengthMm: 295, eu: '46',   usMen: '11',   usWomen: '12.5',uk: '10' },
  { lengthMm: 300, eu: '47',   usMen: '11.5', usWomen: '13',  uk: '10.5' },
  { lengthMm: 305, eu: '48',   usMen: '12',   usWomen: '13.5',uk: '11' },
  { lengthMm: 310, eu: '48',   usMen: '12.5', usWomen: '14',  uk: '11.5' },
  { lengthMm: 315, eu: '49',   usMen: '13',   usWomen: '14.5',uk: '12' },
];

// ─── Photo mode (/measure): aim, shoot a burst, analyse the stills ─────────

/** No hint about what is wrong before this (ms after the camera is ready). */
export const CAPTURE_HINT_AFTER_MS = 2000;
/** The "shoot it myself" button appears this long after the camera is ready. */
export const CAPTURE_MANUAL_BUTTON_AFTER_MS = 5000;
/** The phone must be still, with everything in place, for this long. */
export const CAPTURE_STEADY_MS = 500;
/**
 * With everything else in place this long, shoot without waiting for a still
 * phone: the stills are picked by sharpness and have to agree anyway.
 */
export const CAPTURE_READY_WAIT_MS = 2000;
/** A manual shot waits this long for a still phone, then shoots anyway. */
export const CAPTURE_MANUAL_WAIT_MS = 2500;
/** A foot or card check stays valid this long while newer checks run. */
export const CAPTURE_CHECK_VALID_MS = 2500;
/** Pause between two aim checks: at least this, so the page stays responsive. */
export const CAPTURE_AIM_MIN_INTERVAL_MS = 250;
/** Movement between two video samples (share of the frame width) that still counts as still. */
export const CAPTURE_MAX_MOTION = 0.006;
export const CAPTURE_BURST_FRAMES = 7;
/**
 * 1-sigma length error the stills of one burst share, so their agreement
 * cannot show it: a card or heel not quite at the wall, a soft wall, tilt.
 * On 33 simulated bursts from real frames (a foot of 266 mm), 22 were within 5 mm.
 */
export const CAPTURE_SETUP_SIGMA_MM = 2.5;
/**
 * Stills look this much further down than the foot guide (share of its
 * height), and keep this much outline past the card's edge, so that a heel
 * reaching past the card is seen and not cut off.
 */
export const CAPTURE_HEEL_ROOM = 0.12;
export const CAPTURE_HEEL_ROOM_MM = 48;
/**
 * Without a wall the heel is where the picture shows it, up to this far from
 * the card's edge. (7 real frames: average length error 10.4 -> 3.0 mm.)
 */
export const CAPTURE_HEEL_SEARCH_MM = 30;
/**
 * Without a wall the length needs a heel that is really seen. Its curve must
 * show over this much of the foot, and end no further than this in front of
 * the card's edge. (8 real frames without a wall: 17-31 mm, at most 2 mm in
 * front. A calf over the heel, 2026-12-29: 4 mm, 11 mm in front, and a 26 cm
 * foot read as 21 cm.)
 */
export const CAPTURE_HEEL_MIN_SEEN_MM = 8;
export const CAPTURE_HEEL_MAX_AHEAD_MM = 12;
/**
 * Without a wall, how far round the heel the picture should show it (degrees
 * from the side of the foot; 90 is its very end). The calf often covers the
 * rest, and the end is then a guess. 23 real photos, two people: past this
 * the length was 2.8 mm off on average and 5.4 at worst, short of it 4.1 and
 * 7.3. So the camera waits this long for a better view, then makes do.
 */
export const CAPTURE_HEEL_GOOD_TURN_DEG = 57;
export const CAPTURE_HEEL_WAIT_MS = 5000;
/**
 * With a wall behind the card, both the card's edge and the heel seen in the
 * picture tell where the heel is, and each is a few mm off. The heel counts
 * for this share, up to this far from the card's edge.
 */
export const CAPTURE_HEEL_WALL_SHARE = 0.5;
export const CAPTURE_HEEL_WALL_MAX_MM = 12;
/**
 * A heel seen this far past the card's edge means open floor, whatever the
 * colours behind the card suggest: a wall would have stopped it. Parquet with
 * a window's glare read as a wall in 10 scans, 2026-12-31: the heel showed
 * 18-30 mm past in 5 of them. In 50 photos with a wall: at most 14 mm (a soft
 * seat).
 */
export const CAPTURE_HEEL_PAST_WALL_MM = 15;
/** A heel seen this far past the card is not held by the wall (soft skirting, a gap). */
export const CAPTURE_HEEL_INTO_WALL_MM = 6;
/**
 * With the heel at a wall, lengths along the foot's own line still read this
 * much long. On open floor they need no correction: one person read +1.6 mm
 * and another, on another phone, -2.1 mm (2027-01-02). The 51 photos with a
 * wall are all of the first person, who reads +4.1 mm there, so part of that
 * is theirs; fitting all of it would make other feet read short. Check it on
 * other feet at a hard wall.
 */
export const CAPTURE_WALL_EXTRA_MM = 3;
/** 1-sigma length error added when the heel is not held by a wall at the card's edge. */
export const CAPTURE_FREE_HEEL_SIGMA_MM = 4;
export const CAPTURE_BURST_INTERVAL_MS = 90;
/** Frames blurrier than this share of the sharpest one are not analysed. */
export const CAPTURE_MIN_RELATIVE_SHARPNESS = 0.6;
/**
 * Card edge and heel end against the blue line, as a share of the foot
 * guide's height. Real saved frames: card edge within 0.08 of the line in 90%
 * of them, foot outline reaching 0.88 or lower in 95%.
 */
export const CAPTURE_LINE_TOLERANCE = 0.08;
export const CAPTURE_HEEL_MIN_POSITION = 0.85;
/** Stills must agree: at least this many, within this length range. */
export const CAPTURE_MIN_AGREEING = 4;
export const CAPTURE_AGREE_RANGE_MM = 5;
/** A still this far from the agreed length means the card outline is ambiguous: no answer, retake. */
export const CAPTURE_RIVAL_MM = 8;
/**
 * Each still searches the card in a slightly different area (fraction added
 * per side). On real photos a wrong outline often holds only for one search
 * area, so it no longer repeats in every still and outvotes the right one.
 */
export const CAPTURE_CARD_GUIDE_CHANGES = [0, 0.03, -0.03, 0.06, -0.05, 0.015, -0.015];
/**
 * Corners placed by finger may miss a true card view by this much (px at 720
 * wide). Looser than CARD_CAMERA_FIT_MAX_RMS_PX: the camera fit averages the
 * finger error out, but an outline that is not card-shaped is still refused.
 */
export const CAPTURE_MANUAL_CARD_MAX_RMS_PX = 5;
