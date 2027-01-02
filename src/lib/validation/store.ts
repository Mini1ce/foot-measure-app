/**
 * On-device storage for validation sessions (IndexedDB). Nothing is uploaded:
 * records leave the browser only when the user exports them.
 */
import type { FootROI, Point } from '@/types';

export type FootSide = 'left' | 'right';

export interface ValidationCapture {
  /** Lossless PNG data URL of the full camera frame at capture time. */
  frameImage: string;
  frameWidth: number;
  frameHeight: number;
  /** Foot outline and measurement points in frame pixels. */
  contourPoints: Point[];
  heelPoint: Point | null;
  toePoint: Point | null;
  widestPoints: [Point, Point] | null;
  cardCorners: Point[] | null;
  /** Image-to-millimetre homography used for this frame. */
  homography: number[] | null;
  /** Foot search ROI fed to the segmenter, and the card guide (frame pixels). */
  footRoi: FootROI | null;
  cardGuide: FootROI | null;
  /** Photo mode only: how the result came about, for tuning. */
  photo?: PhotoCaptureInfo;
}

export interface PhotoCaptureInfo {
  trigger: 'auto' | 'manual';
  /**
   * Every analysed still: its length (from the card's wall-side edge) and
   * width, or why it was not used, and where its heel ends past that edge.
   */
  stills: {
    lengthMm: number | null;
    widthMm: number | null;
    issue: string | null;
    heelMm?: number | null;
    heelUnsure?: boolean;
  }[];
  /** What the user moved on the review screen. */
  moved: ('card' | 'toe' | 'sides')[];
  /** The app's own answer before any correction (frame pixels, millimetres). */
  autoCardCorners: Point[] | null;
  autoToe: Point | null;
  autoLengthMm: number | null;
  autoWidthMm: number | null;
  /** The toe edge the shown length runs to (frame pixels). */
  toe: Point | null;
  /** The heel edge it runs from, as seen in the picture (frame pixels). */
  heel?: Point | null;
  /** The user's answer before the scan; null when not asked. */
  heelAtWall?: boolean | null;
  tiltDown: [number, number, number] | null;
}

export interface ValidationRecord {
  id: string;
  createdAt: number;
  measuredLengthMm: number;
  measuredWidthMm: number;
  confidence: number;
  quality: string;
  trueLengthMm: number;
  trueWidthMm: number | null;
  footSide: FootSide;
  /** Free-text: participant code, floor type, phone, lighting. No names. */
  note: string;
  userAgent: string;
  capture: ValidationCapture | null;
}

const DATABASE_NAME = 'foot-measure-validation';
const STORE_NAME = 'records';
const DATABASE_VERSION = 1;

function openDatabase(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === 'undefined') {
      reject(new Error('IndexedDB is not available in this browser'));
      return;
    }
    const request = indexedDB.open(DATABASE_NAME, DATABASE_VERSION);
    request.onupgradeneeded = () => {
      const database = request.result;
      if (!database.objectStoreNames.contains(STORE_NAME)) {
        database.createObjectStore(STORE_NAME, { keyPath: 'id' });
      }
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error ?? new Error('Could not open validation storage'));
  });
}

function runTransaction<T>(
  mode: IDBTransactionMode,
  action: (store: IDBObjectStore) => IDBRequest<T>
): Promise<T> {
  return openDatabase().then(
    (database) =>
      new Promise<T>((resolve, reject) => {
        const transaction = database.transaction(STORE_NAME, mode);
        const request = action(transaction.objectStore(STORE_NAME));
        transaction.oncomplete = () => {
          database.close();
          resolve(request.result);
        };
        transaction.onerror = () => {
          database.close();
          reject(transaction.error ?? new Error('Validation storage failed'));
        };
        transaction.onabort = transaction.onerror;
      })
  );
}

export function createRecordId(): string {
  if (typeof crypto !== 'undefined' && 'randomUUID' in crypto) return crypto.randomUUID();
  return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

export async function saveValidationRecord(record: ValidationRecord): Promise<void> {
  await runTransaction('readwrite', (store) => store.put(record));
}

export async function listValidationRecords(): Promise<ValidationRecord[]> {
  const records = await runTransaction<ValidationRecord[]>('readonly', (store) => store.getAll());
  return records.sort((first, second) => second.createdAt - first.createdAt);
}

export async function deleteValidationRecord(id: string): Promise<void> {
  await runTransaction('readwrite', (store) => store.delete(id));
}

export async function clearValidationRecords(): Promise<void> {
  await runTransaction('readwrite', (store) => store.clear());
}
