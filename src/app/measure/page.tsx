'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import type { AppStep, MeasurementResult } from '@/types';
import type { FootSide, ValidationCapture } from '@/lib/validation/store';
import type { StillIssue } from '@/lib/capture/stills';
import { PhotoAim } from '@/components/capture/PhotoAim';
import { PhotoReview } from '@/components/capture/PhotoReview';
import { Step1Instructions } from '@/components/steps/Step1Instructions';
import { Step3Results } from '@/components/steps/Step3Results';
import { FootSideToggle } from '@/components/ui/FootSideToggle';
import { StepIndicator } from '@/components/ui/StepIndicator';
import { useCamera } from '@/hooks/useCamera';
import { useMediaPipe } from '@/hooks/useMediaPipe';
import { useOpenCV } from '@/hooks/useOpenCV';
import { releaseCanvas, usePhotoCapture, type BurstOutcome } from '@/hooks/usePhotoCapture';
import { warmUpPipeline } from '@/lib/pipeline/warmUp';
import { enableDeviceTilt } from '@/lib/sensors/deviceTilt';
import { playSuccessFeedback, unlockFeedbackAudio } from '@/lib/ui/feedback';

const FAILURE_TEXT: Record<StillIssue, string> = {
  card: 'หาขอบบัตรไม่เจอ ใช้บัตรด้านที่มีสี วางให้ราบ แล้วอย่าให้มีอะไรบัง',
  'foot-not-found': 'หาเท้าไม่เจอ ถอดถุงเท้า พับขากางเกง และอย่าให้เงาบังเท้า',
  'foot-outside-guide': 'เท้าชิดขอบกรอบเกินไป ให้เท้าอยู่กลางกรอบ',
  'heel-hidden': 'ขาบังส้นเท้า เลยวัดความยาวไม่ได้ เลื่อนเข่าออกให้เห็นปลายส้น หรือวางส้นเท้ากับบัตรให้ชิดผนัง',
  'not-a-foot': 'ขนาดที่ได้ไม่เหมือนเท้า จัดเท้าและบัตรใหม่ให้อยู่ในกรอบ',
  error: 'วิเคราะห์ภาพไม่สำเร็จ',
};

/** Photo mode: aim, shoot automatically, check the still, then the result. */
export default function MeasurePage() {
  const [step, setStep] = useState<AppStep>(1);
  const [footSide, setFootSide] = useState<FootSide>('left');
  const [heelAtWall, setHeelAtWall] = useState<boolean | null>(null);
  const [shot, setShot] = useState<{ outcome: BurstOutcome; trigger: 'auto' | 'manual' } | null>(null);
  const [final, setFinal] = useState<{ measurement: MeasurementResult; capture: ValidationCapture | null } | null>(null);
  const viewRef = useRef<HTMLDivElement>(null);
  const { videoRef, isActive, isStarting, error: cameraError, startCamera, stopCamera, torchSupported, torchOn, toggleTorch } = useCamera();
  const { isReady: opencvReady, error: opencvError } = useOpenCV();
  const { isReady: mediapipeReady, footSegmenterReady, error: mediapipeError, segmentFoot } = useMediaPipe();

  // The first analysis is slow (every OpenCV routine runs for the first time),
  // so run it once on a drawn scene behind the instructions.
  const stepRef = useRef(step);
  useEffect(() => {
    stepRef.current = step;
  }, [step]);
  const warmedUpRef = useRef(false);
  useEffect(() => {
    if (!opencvReady || warmedUpRef.current) return;
    const timer = setTimeout(() => {
      warmedUpRef.current = true;
      if (stepRef.current !== 1) return;
      try {
        warmUpPipeline();
      } catch {
        // Only a speed-up.
      }
    }, 300);
    return () => clearTimeout(timer);
  }, [opencvReady]);

  const handleShot = useCallback(() => {
    playSuccessFeedback();
    stopCamera();
  }, [stopCamera]);
  const handleOutcome = useCallback((outcome: BurstOutcome, trigger: 'auto' | 'manual') => {
    setShot({ outcome, trigger });
  }, []);
  const { phase, aim, progress, manualWaiting, requestShot, restart } = usePhotoCapture({
    videoRef,
    viewRef,
    active: isActive && step === 2,
    opencvReady,
    segmentFoot: footSegmenterReady ? segmentFoot : null,
    mirrored: footSide === 'right',
    heelAtWall: heelAtWall ?? undefined,
    onShot: handleShot,
    onOutcome: handleOutcome,
  });

  const aiming = step === 2 && (phase === 'aiming' || phase === 'shooting');
  // The camera starts once the <video> is on the page.
  const wantCameraRef = useRef(false);
  useEffect(() => {
    if (!aiming || !wantCameraRef.current) return;
    wantCameraRef.current = false;
    void startCamera('environment');
  }, [aiming, startCamera]);

  const openCamera = useCallback(() => {
    if (shot && shot.outcome.kind !== 'failed') releaseCanvas(shot.outcome.still.canvas);
    setShot(null);
    setFinal(null);
    restart();
    wantCameraRef.current = true;
    setStep(2);
  }, [shot, restart]);

  const handleStart = () => {
    // Inside the tap: iOS grants the tilt sensor and sound only from one.
    void enableDeviceTilt();
    unlockFeedbackAudio();
    openCamera();
  };

  const outcome = shot?.outcome ?? null;
  const errors = [cameraError && `📷 ${cameraError.message}`, opencvError && `Detection engine error: ${opencvError}`, mediapipeError];
  return (
    <div className="min-h-screen bg-gray-950 flex flex-col">
      <div className="relative flex flex-col flex-1 w-full max-w-md mx-auto px-4 py-6 gap-6">
        <div className="text-center">
          <h1 className="text-2xl font-bold text-white tracking-tight">FootMeasure</h1>
        </div>
        <StepIndicator currentStep={step} opencvReady={opencvReady} mediapipeReady={mediapipeReady} />
        {errors.filter(Boolean).map((text) => (
          <div key={String(text)} className="rounded-xl bg-red-500/10 border border-red-500/20 p-3 text-red-300 text-xs text-center">{text}</div>
        ))}

        <div className="flex-1">
          {step === 1 && (
            <Step1Instructions
              onStart={handleStart}
              footSide={footSide}
              onFootSideChange={setFootSide}
              opencvReady={opencvReady}
              footSegmenterReady={footSegmenterReady}
              wall={{ heelAtWall, onChange: setHeelAtWall }}
            />
          )}

          {aiming && (
            <div className="flex flex-col gap-4">
              <FootSideToggle value={footSide} onChange={setFootSide} compact />
              <PhotoAim
                videoRef={videoRef}
                viewRef={viewRef}
                cameraActive={isActive}
                cameraStarting={isStarting}
                mirrored={footSide === 'right'}
                aim={aim}
                shooting={phase === 'shooting'}
                manualWaiting={manualWaiting}
                onManualShot={requestShot}
                onToggleTorch={torchSupported ? () => void toggleTorch() : undefined}
                torchOn={torchOn}
              />
            </div>
          )}

          {step === 2 && phase === 'analysing' && (
            <div className="rounded-2xl bg-emerald-500/15 border border-emerald-400/40 p-6 text-center space-y-4" role="status">
              <div className="text-xl font-bold text-emerald-200">ได้ภาพแล้ว วางมือถือลงได้</div>
              <div className="text-sm text-white/70">กำลังวัดจากภาพ {Math.min(progress.done + 1, progress.total)} จาก {progress.total}</div>
              <div className="h-2 rounded-full bg-white/10 overflow-hidden">
                <div
                  className="h-full bg-emerald-400 transition-[width]"
                  style={{ width: `${progress.total ? (progress.done / progress.total) * 100 : 0}%` }}
                />
              </div>
            </div>
          )}

          {step === 2 && phase === 'done' && outcome?.kind === 'failed' && (
            <div className="rounded-2xl bg-amber-500/15 border border-amber-400/40 p-6 text-center space-y-4" role="alert">
              <div className="text-xl font-bold text-amber-100">ภาพนี้ยังวัดไม่ได้</div>
              <div className="text-base text-amber-100/90 leading-relaxed">{FAILURE_TEXT[outcome.reason]}</div>
              <button onClick={openCamera} className="w-full rounded-2xl bg-white py-4 text-base font-bold text-gray-900 active:scale-[0.98]">
                ถ่ายใหม่
              </button>
            </div>
          )}

          {step === 2 && phase === 'done' && shot && outcome && outcome.kind !== 'failed' && (
            <PhotoReview
              outcome={outcome}
              trigger={shot.trigger}
              onRetake={openCamera}
              onConfirm={(measurement, capture) => {
                setFinal({ measurement, capture });
                setStep(3);
              }}
            />
          )}

          {step === 3 && final && (
            <Step3Results
              measurement={final.measurement}
              capture={final.capture}
              onRemeasure={openCamera}
              footSide={footSide}
              sourceNote="วัดจากภาพที่ถ่ายและตรวจแล้ว"
            />
          )}
        </div>

        <p className="text-center text-[11px] text-white/40">ประมวลผลในเครื่องเท่านั้น ไม่ส่งภาพออกไปไหน</p>
      </div>
    </div>
  );
}
