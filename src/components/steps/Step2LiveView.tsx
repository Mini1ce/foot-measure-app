'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import {
  CardDetectionResult,
  CardTrackingStatus,
  FootContourResult,
  FootTrackingStatus,
  MeasurementResult,
  MeasurementReadiness,
} from '@/types';
import { CameraView } from '@/components/camera/CameraView';
import { FootSideToggle } from '@/components/ui/FootSideToggle';
import type { FootSide } from '@/lib/validation/store';
import { AUTO_SAVE_DELAY_MS, CAPTURE_HOLD_MS } from '@/constants';
import { ConfidenceBar } from '@/components/ui/ConfidenceBar';
import { canCaptureMeasurement } from '@/lib/calculations/measurementPolicy';
import { playSuccessFeedback } from '@/lib/ui/feedback';

interface Step2LiveViewProps {
  videoRef: React.RefObject<HTMLVideoElement | null>;
  cameraActive: boolean;
  cameraStarting: boolean;
  cardDetection: CardDetectionResult | null;
  cardTracking: CardTrackingStatus;
  footContour: FootContourResult | null;
  trackingStatus: FootTrackingStatus;
  onProcessFrame: (video: HTMLVideoElement, canvas: HTMLCanvasElement) => void;
  onCapture: (measurement: MeasurementResult) => void;
  onFlipCamera?: () => void;
  /** Phone flashlight; omitted when the camera has none. */
  onToggleTorch?: () => void;
  torchOn?: boolean;
  /** Dev testing: send the current raw frame to the computer for replay. */
  /** Resolves to null on success, else the error message. */
  onSendDebugFrame?: () => Promise<string | null>;
  /** Public-site tester tool (?debug=1): the current frame as a file to share. */
  onPrepareDebugFile?: () => Promise<File>;
  latestMeasurement: MeasurementResult | null;
  opencvReady: boolean;
  footSegmenterReady: boolean;
  readiness: MeasurementReadiness;
  footSide: FootSide;
  onFootSideChange: (side: FootSide) => void;
}

export function Step2LiveView({
  videoRef,
  cameraActive,
  cameraStarting,
  cardDetection,
  cardTracking,
  footContour,
  trackingStatus,
  onProcessFrame,
  onCapture,
  onFlipCamera,
  onToggleTorch,
  torchOn = false,
  onSendDebugFrame,
  onPrepareDebugFile,
  latestMeasurement,
  opencvReady,
  footSegmenterReady,
  readiness,
  footSide,
  onFootSideChange,
}: Step2LiveViewProps) {
  const [debugState, setDebugState] = useState<'idle' | 'sending' | 'sent' | 'failed'>('idle');
  const [debugCount, setDebugCount] = useState(0);
  const [debugError, setDebugError] = useState<string | null>(null);
  const [debugFile, setDebugFile] = useState<File | null>(null);
  const canCapture = canCaptureMeasurement({
    cameraReady: cameraActive && readiness.cameraReady,
    cardStable: readiness.cardStable,
    footDetected: readiness.footDetected,
    homographyValid: readiness.homographyValid,
    trackingReady: readiness.trackingReady,
    measurement: latestMeasurement,
  });

  // Keep the last measurement that passed every gate saveable for a few
  // seconds. On a phone a frame takes about a second, and one unsteady frame
  // used to grey the button out right after the result appeared.
  const [held, setHeld] = useState<MeasurementResult | null>(null);
  if (canCapture && latestMeasurement && held !== latestMeasurement) setHeld(latestMeasurement);
  useEffect(() => {
    if (!held) return;
    const timer = setTimeout(() => setHeld(null), CAPTURE_HOLD_MS);
    return () => clearTimeout(timer);
  }, [held]);
  const saveable = canCapture && latestMeasurement ? latestMeasurement : held;
  // A scale from the card's size alone (no full card outline yet) is only a
  // rough guess and cannot be saved: do not show it as a result.
  const shown = saveable ?? (latestMeasurement?.calibrationMode === 'homography' ? latestMeasurement : null);

  const finish = useCallback((measurement: MeasurementResult) => {
    playSuccessFeedback();
    onCapture(measurement);
  }, [onCapture]);
  const handleCapture = useCallback(() => {
    if (saveable) finish(saveable);
  }, [saveable, finish]);

  // Save on its own a moment after the result passes every gate, so the
  // user can keep both hands steady and never has to find the button.
  const saveableRef = useRef<MeasurementResult | null>(null);
  useEffect(() => {
    saveableRef.current = saveable;
  });
  const ready = !!saveable;
  useEffect(() => {
    if (!ready) return;
    const timer = setTimeout(() => {
      if (saveableRef.current) finish(saveableRef.current);
    }, AUTO_SAVE_DELAY_MS);
    return () => clearTimeout(timer);
  }, [ready, finish]);

  const trackingLabel =
    trackingStatus.phase === 'stable'
      ? 'นิ่งแล้ว — พร้อม'
      : trackingStatus.phase === 'stabilizing'
        ? 'อยู่นิ่ง — กำลังตรวจความสม่ำเสมอ'
        : trackingStatus.sampleCount > 0
          ? `เก็บตัวอย่าง ${trackingStatus.sampleCount}/${trackingStatus.targetSamples}`
          : footContour?.detected && !readiness.cardStable
            ? 'รอยืนยันบัตรอ้างอิง'
            : 'กำลังค้นหา…';

  // One short instruction at a time, in plain words.
  const guidanceMessages: Record<string, string> = {
    'low-light': onToggleTorch && !torchOn ? 'แสงน้อยไป กดปุ่มไฟแฟลชมุมขวาบน หรือเปิดไฟห้อง' : 'แสงน้อยไป เปิดไฟเพิ่ม',
    'card-not-found': 'ไม่เห็นบัตร วางบัตรในกรอบสีเขียวให้เห็นครบ 4 มุม',
    'card-too-small': 'บัตรเล็กไป ลดมือถือลงอีกนิด',
    'card-too-large': 'ใกล้ไป ยกมือถือขึ้นอีกนิด',
    'camera-tilted': 'ถือมือถือให้ตรง มองลงที่พื้น',
    'card-occluded': 'มีอะไรบังบัตรอยู่ เอานิ้วหรือเท้าออกจากบัตร',
    'card-wrong-shape': 'ยังจับขอบบัตรไม่ได้ ดันบัตรแนบผนัง หรือขยับมือถือเล็กน้อย',
    'card-outside-guide': 'วางบัตรในกรอบสีเขียว ชิดผนัง',
    'homography-failed': 'ยังอ่านบัตรไม่ได้ วางบัตรให้ราบ แล้วถือมือถือให้ตรง',
    'card-unstable': 'ถือนิ่งๆ กำลังตรวจบัตร',
    'foot-not-found': 'วางเท้าในกรอบ ให้เห็นตั้งแต่ส้นถึงปลายนิ้ว',
    'foot-outside-guide': 'เท้าชิดขอบกรอบเกินไป ขยับเท้าให้อยู่กลางกรอบ',
    'heel-hidden': 'ขาบังส้นเท้า ยืดขาออกเล็กน้อย',
    'no-wall': 'ไม่พบผนังหลังบัตร ให้ส้นเท้าและบัตรชิดผนังหรือขอบตู้',
    'hold-still': 'ถือนิ่งๆ กำลังวัด',
    'ppm-fallback': 'ถือมือถือให้ตรงขึ้นอีกนิด',
  };
  // Waiting states, not problems: shown as progress rather than a warning.
  const progressCodes = new Set(['card-unstable', 'hold-still']);
  const primaryGuidance = readiness.guidance[0];

  return (
    <div className="flex flex-col gap-4 animate-in fade-in slide-in-from-bottom-4 duration-500">

      {process.env.NODE_ENV === 'development' && (
        <div className="rounded-lg bg-black/60 border border-white/10 px-3 py-2 font-mono text-[10px] text-white/60 flex flex-wrap gap-x-4 gap-y-1">
          <span>OpenCV: {opencvReady ? 'ready' : 'loading'}</span>
          <span>Foot AI: {footSegmenterReady ? 'ready' : 'fallback'}</span>
          <span>Card: {cardDetection ? `${(cardDetection.confidence * 100).toFixed(0)}%` : 'none'}</span>
          <span>H: {readiness.homographyValid ? 'valid' : 'invalid'}</span>
          <span>Frame: {readiness.processingTimeMs.toFixed(0)}ms</span>
        </div>
      )}
      <FootSideToggle value={footSide} onChange={onFootSideChange} compact />

      {/* Camera feed */}
      <CameraView
        mirrored={footSide === 'right'}
        videoRef={videoRef}
        isActive={cameraActive}
        isStarting={cameraStarting}
        showGuide={true}
        cardDetection={cardDetection}
        cardTracking={cardTracking}
        footContour={footContour}
        trackingStatus={trackingStatus}
        readiness={readiness}
        onProcessFrame={onProcessFrame}
        onFlipCamera={onFlipCamera}
        onToggleTorch={onToggleTorch}
        torchOn={torchOn}
      />

      {onSendDebugFrame && (
        <button
          type="button"
          disabled={debugState === 'sending' || !cameraActive}
          onClick={async () => {
            setDebugState('sending');
            const error = await onSendDebugFrame();
            setDebugError(error);
            setDebugState(error ? 'failed' : 'sent');
            setDebugCount((count) => count + (error ? 0 : 1));
          }}
          className="w-full rounded-xl border border-amber-400/40 bg-amber-400/10 px-3 py-2 text-sm text-amber-200 disabled:opacity-50"
        >
          {debugState === 'sending'
            ? 'กำลังส่งภาพ…'
            : debugState === 'failed'
              ? `ส่งไม่สำเร็จ (${debugError ?? 'unknown'}) แตะเพื่อลองใหม่`
              : `📤 ส่งภาพตอนนี้ให้ผู้พัฒนา (โหมดทดสอบ)${debugCount ? ` · ส่งแล้ว ${debugCount}` : ''}`}
        </button>
      )}

      {onPrepareDebugFile && (
        <div className="flex gap-2">
          <button
            type="button"
            disabled={debugState === 'sending' || !cameraActive}
            onClick={async () => {
              setDebugState('sending');
              try {
                setDebugFile(await onPrepareDebugFile());
                setDebugError(null);
                setDebugState('idle');
              } catch (error) {
                setDebugError(error instanceof Error ? error.message : String(error));
                setDebugState('failed');
              }
            }}
            className="flex-1 rounded-xl border border-amber-400/40 bg-amber-400/10 px-3 py-2 text-sm text-amber-200 disabled:opacity-50"
          >
            {debugState === 'sending'
              ? 'กำลังเก็บภาพ…'
              : debugState === 'failed'
                ? `เก็บไม่สำเร็จ (${debugError ?? 'unknown'})`
                : `📸 เก็บภาพนี้${debugCount ? ` · แชร์แล้ว ${debugCount}` : ''}`}
          </button>
          {debugFile && (
            <button
              type="button"
              onClick={async () => {
                // Share straight from the tap: Safari allows the share sheet
                // only inside a user gesture, so the file is made beforehand.
                const file = debugFile;
                try {
                  if (navigator.canShare?.({ files: [file] })) {
                    await navigator.share({ files: [file], title: file.name });
                  } else {
                    const url = URL.createObjectURL(file);
                    const link = document.createElement('a');
                    link.href = url;
                    link.download = file.name;
                    link.click();
                    setTimeout(() => URL.revokeObjectURL(url), 10000);
                  }
                  setDebugFile(null);
                  setDebugCount((count) => count + 1);
                } catch (error) {
                  if (!(error instanceof DOMException && error.name === 'AbortError')) {
                    setDebugError(error instanceof Error ? error.message : String(error));
                    setDebugState('failed');
                  }
                }
              }}
              className="flex-1 rounded-xl bg-amber-500 px-3 py-2 text-sm font-bold text-white"
            >
              📤 แชร์ภาพ
            </button>
          )}
        </div>
      )}

      {/* One clear message: what to do now, or that it is done */}
      {saveable ? (
        <div className="rounded-2xl bg-emerald-500/15 border border-emerald-400/40 p-4 space-y-3" role="status" aria-live="polite">
          <div className="flex items-center justify-between gap-3">
            <div>
              <div className="text-base font-bold text-emerald-300">✓ วัดเสร็จแล้ว</div>
              <div className="text-white font-mono text-lg">
                {saveable.footLengthCm} × {saveable.footWidthCm} ซม.
              </div>
            </div>
            <button
              onClick={handleCapture}
              className="px-4 py-3 rounded-xl text-sm font-bold bg-emerald-500 hover:bg-emerald-400 text-white active:scale-95"
            >
              ดูผลเลย
            </button>
          </div>
          <div className="h-1.5 rounded-full bg-white/10 overflow-hidden">
            <div
              className="h-full bg-emerald-400"
              style={{ animation: `autosave-progress ${AUTO_SAVE_DELAY_MS}ms linear forwards` }}
            />
          </div>
          <style>{'@keyframes autosave-progress{from{width:0}to{width:100%}}'}</style>
        </div>
      ) : primaryGuidance && !progressCodes.has(primaryGuidance) ? (
        <div className="rounded-2xl bg-amber-500/15 border border-amber-400/40 px-4 py-4 text-base font-semibold text-amber-100 leading-relaxed text-center" role="status" aria-live="polite">
          {guidanceMessages[primaryGuidance]}
        </div>
      ) : (
        <div className="rounded-2xl bg-indigo-500/15 border border-indigo-400/40 px-4 py-4 space-y-2.5" role="status" aria-live="polite">
          <div className="text-base font-semibold text-indigo-100 text-center">
            {primaryGuidance ? guidanceMessages[primaryGuidance] : 'ถือนิ่งๆ กำลังวัด'}
          </div>
          <div className="flex gap-1" aria-label={`วัดแล้ว ${trackingStatus.sampleCount} จาก ${trackingStatus.targetSamples}`}>
            {Array.from({ length: trackingStatus.targetSamples }, (_, index) => (
              <span
                key={index}
                className={`h-2 flex-1 rounded-full transition-colors ${index < trackingStatus.sampleCount ? 'bg-indigo-400' : 'bg-white/10'}`}
              />
            ))}
          </div>
        </div>
      )}

      <div className="text-center text-[11px] text-white/35 leading-relaxed">
        ประมวลผลในเครื่องเท่านั้น ไม่อ่านข้อมูลบนบัตร
      </div>

      {process.env.NODE_ENV === 'development' && (
        <details className="rounded-xl bg-white/5 border border-white/10 p-3 text-xs text-white/60">
          <summary className="cursor-pointer">รายละเอียด (โหมดทดสอบ)</summary>
          <div className="mt-3 space-y-3">
            <div className="grid grid-cols-5 gap-1.5" aria-label="สถานะการวัด">
              {[
                ['กล้อง', cameraActive],
                ['บัตร', readiness.cardStable],
                ['เท้า', readiness.footDetected],
                [`${trackingStatus.sampleCount}/${trackingStatus.targetSamples}`, readiness.trackingReady],
                ['บันทึก', !!saveable],
              ].map(([label, ok]) => (
                <div key={String(label)} className="rounded-lg bg-white/5 border border-white/10 px-1 py-2 text-center">
                  <div className={`mx-auto mb-1 h-2 w-2 rounded-full ${ok ? 'bg-emerald-400' : 'bg-white/15'}`} />
                  <div className="text-[9px] text-white/50">{label}</div>
                </div>
              ))}
            </div>
            <ConfidenceBar confidence={cardDetection?.confidence ?? 0} label="ID/Credit Card" />
            <div className="font-mono text-[10px] text-white/40">
              {trackingLabel} · guidance {readiness.guidance.join(', ') || '-'}
              {footContour?.detected && ` · ${footContour.lengthPx.toFixed(0)}px × ${footContour.widthPx.toFixed(0)}px`}
              {shown && ` · preview ${shown.footLengthCm}×${shown.footWidthCm} cm q ${shown.quality}`}
            </div>
          </div>
        </details>
      )}
    </div>
  );
}
