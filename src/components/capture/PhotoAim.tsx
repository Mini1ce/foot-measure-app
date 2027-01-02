'use client';

import type { RefObject } from 'react';
import { Check, Flashlight, FlashlightOff } from 'lucide-react';
import { GuideOverlay } from '@/components/camera/GuideOverlay';
import type { AimHint, AimState } from '@/hooks/usePhotoCapture';

interface PhotoAimProps {
  videoRef: RefObject<HTMLVideoElement | null>;
  viewRef: RefObject<HTMLDivElement | null>;
  cameraActive: boolean;
  cameraStarting: boolean;
  mirrored: boolean;
  aim: AimState;
  shooting: boolean;
  manualWaiting: boolean;
  onManualShot: () => void;
  onToggleTorch?: () => void;
  torchOn: boolean;
}

function hintText(hint: AimHint, torchAvailable: boolean): string {
  switch (hint) {
    case null: return 'ถือนิ่งๆ กำลังถ่าย';
    case 'checking': return 'กำลังตรวจภาพ…';
    case 'steady': return 'ถือนิ่งๆ';
    case 'camera-tilted': return 'ถือมือถือให้ขนานกับพื้น';
    case 'low-light': return torchAvailable ? 'แสงน้อยไป กดปุ่มไฟแฟลชมุมขวาบน หรือเปิดไฟห้อง' : 'แสงน้อยไป เปิดไฟเพิ่ม';
    case 'move-to-toes': return 'เลื่อนมือถือไปทางปลายเท้า ให้ขอบล่างของบัตรทับเส้นฟ้า';
    case 'move-to-wall': return 'เลื่อนมือถือไปทางส้นเท้า ให้ขอบล่างของบัตรทับเส้นฟ้า';
    case 'card-too-small': return 'บัตรเล็กไป ลดมือถือลงอีกนิด';
    case 'card-too-large': return 'ใกล้ไป ยกมือถือขึ้นอีกนิด';
    case 'card-occluded': return 'มีอะไรบังบัตรอยู่ เอานิ้วหรือเท้าออกจากบัตร';
    case 'card-outside-guide': return 'เลื่อนให้บัตรอยู่ในกรอบสีเขียว';
    case 'card-not-found': return 'ไม่เห็นบัตร วางบัตรในกรอบสีเขียว หงายด้านที่มีสี';
    case 'foot-outside-guide': return 'ปลายเท้าหลุดกรอบ เลื่อนมือถือให้เห็นเท้าทั้งข้าง';
    case 'heel-hidden': return 'ไม่เห็นส้นเท้า ยืดขาออกเล็กน้อย ให้ส้นอยู่ที่เส้นฟ้า';
    case 'show-heel': return 'ขาบังส้นอยู่ เลื่อนเข่าออกให้เห็นปลายส้น แล้วจะถ่ายให้เอง';
    case 'foot-not-found': return 'ยังจับเท้าไม่ได้ ถอดถุงเท้า พับขากางเกง และอย่าให้เงาบังเท้า';
    default: return 'ยังจับขอบบัตรไม่ได้ วางบัตรให้ราบกับพื้น หงายด้านที่มีสี';
  }
}

/** Camera view of photo mode: guides and a checklist, no outlines that jump around. */
export function PhotoAim({
  videoRef, viewRef, cameraActive, cameraStarting, mirrored, aim, shooting, manualWaiting, onManualShot, onToggleTorch, torchOn,
}: PhotoAimProps) {
  const checks: [string, boolean][] = [
    ['เท้า', aim.foot],
    ['บัตร', aim.card],
    ['เส้นฟ้า', aim.line],
    ['ขนานพื้น', aim.level],
    ['นิ่ง', aim.still],
  ];
  return (
    <div className="flex flex-col gap-4">
      <div
        ref={viewRef}
        className="relative w-full rounded-2xl overflow-hidden bg-black border border-white/10 shadow-2xl shadow-black/50 aspect-[3/4] sm:aspect-[4/3]"
      >
        <video ref={videoRef} className="absolute inset-0 w-full h-full object-cover" playsInline muted autoPlay />
        <GuideOverlay mirrored={mirrored} lineReady={aim.line} wallOptional />
        {onToggleTorch && (
          <button
            onClick={onToggleTorch}
            className={`absolute top-3 right-3 w-11 h-11 rounded-full border flex items-center justify-center ${
              torchOn ? 'bg-amber-400 border-amber-300 text-gray-900' : 'bg-black/40 border-white/10 text-white/80'
            }`}
            aria-label={torchOn ? 'ปิดไฟแฟลช' : 'เปิดไฟแฟลช'}
            aria-pressed={torchOn}
          >
            {torchOn ? <Flashlight className="w-5 h-5" /> : <FlashlightOff className="w-5 h-5" />}
          </button>
        )}
        {shooting && <div className="absolute inset-0 border-8 border-emerald-400 bg-white/10" />}
        {!cameraActive && (
          <div className="absolute inset-0 flex flex-col items-center justify-center bg-gray-950/95 gap-3 px-6 text-center">
            <p className="text-white/60 text-sm font-medium">{cameraStarting ? 'กำลังเปิดกล้อง…' : 'กล้องยังไม่พร้อม'}</p>
            <p className="text-white/35 text-xs">กรุณาอนุญาตสิทธิ์กล้อง</p>
          </div>
        )}
      </div>

      <div className="grid grid-cols-5 gap-1.5" aria-label="สิ่งที่ต้องพร้อมก่อนถ่าย">
        {checks.map(([label, ok]) => (
          <div
            key={label}
            className={`rounded-lg border px-1 py-2 text-center text-[11px] font-medium ${
              ok ? 'bg-emerald-500/15 border-emerald-400/40 text-emerald-200' : 'bg-white/5 border-white/10 text-white/50'
            }`}
          >
            <div className="mx-auto mb-1 flex h-4 w-4 items-center justify-center">
              {ok ? <Check className="h-4 w-4" /> : <span className="h-2 w-2 rounded-full bg-white/25" />}
            </div>
            {label}
          </div>
        ))}
      </div>

      <div
        className="rounded-2xl bg-indigo-500/15 border border-indigo-400/40 px-4 py-4 text-base font-semibold text-indigo-100 text-center leading-relaxed"
        role="status"
        aria-live="polite"
      >
        {shooting
          ? 'กำลังถ่าย ถือนิ่งไว้'
          : manualWaiting
            ? aim.level ? 'ถือนิ่งๆ กำลังจะถ่าย' : 'ถือมือถือให้ขนานกับพื้นก่อน แล้วจะถ่ายให้'
            : aim.showHint || aim.hint === null
              ? hintText(aim.hint, !!onToggleTorch && !torchOn)
              : 'ให้ขอบล่างของบัตรและส้นเท้าอยู่ที่เส้นฟ้า'}
      </div>

      {aim.showButton && !shooting && cameraActive && (
        <button
          onClick={onManualShot}
          disabled={manualWaiting}
          className="w-full py-4 rounded-2xl text-base font-bold bg-white text-gray-900 active:scale-[0.98] disabled:opacity-60"
        >
          {manualWaiting ? 'รอให้นิ่ง…' : 'ถ่ายเอง'}
        </button>
      )}
    </div>
  );
}
