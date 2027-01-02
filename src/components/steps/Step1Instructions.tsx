'use client';

import { useSyncExternalStore } from 'react';
import Link from 'next/link';
import { ChartColumn } from 'lucide-react';
import { FootSideToggle } from '@/components/ui/FootSideToggle';
import { WallToggle } from '@/components/ui/WallToggle';
import type { FootSide } from '@/lib/validation/store';

interface Step1InstructionsProps {
  onStart: () => void;
  footSide: FootSide;
  onFootSideChange: (side: FootSide) => void;
  opencvReady: boolean;
  footSegmenterReady: boolean;
  /** Photo mode also measures without a wall, so it asks. Live scanning needs one. */
  wall?: { heelAtWall: boolean | null; onChange: (heelAtWall: boolean) => void };
}

const HOLD_PHONE = {
  title: 'ถือมือถือเหนือเท้า',
  desc: 'ให้เท้าและบัตรอยู่ในกรอบ ถือนิ่งๆ ระบบจะถ่ายภาพและวัดให้เอง',
};
const WALL_STEPS = [
  {
    title: 'ส้นเท้าชิดผนัง',
    desc: 'ถอดถุงเท้า ให้ส้นเท้าแตะผนังหรือขอบตู้ที่แข็ง (ไม่ใช่โซฟาหรือที่นอน)',
  },
  {
    title: 'วางบัตรข้างนิ้วโป้ง',
    desc: 'บัตร ATM หรือบัตรประชาชน หงายด้านหน้าขึ้น ดันขอบยาวให้แนบผนัง',
  },
  HOLD_PHONE,
];
const OPEN_FLOOR_STEPS = [
  {
    title: 'ให้เห็นปลายส้น',
    desc: 'ถอดถุงเท้า วางเท้าราบกับพื้น ตั้งหน้าแข้งให้ตรง อย่าให้ขาบังส้นในภาพ',
  },
  {
    title: 'วางบัตรข้างนิ้วโป้ง',
    desc: 'บัตร ATM หรือบัตรประชาชน หงายด้านหน้าขึ้น ให้ขอบล่างของบัตรอยู่แนวเดียวกับปลายส้น',
  },
  HOLD_PHONE,
];

/**
 * Top view of the setup: wall at the bottom, heel against it, card on the
 * big-toe side against the same wall. Mirrored for the right foot.
 */
function SetupPicture({ footSide, openFloor }: { footSide: FootSide; openFloor: boolean }) {
  const mirror = footSide === 'right';
  return (
    <svg viewBox="0 0 200 150" className="mx-auto h-40 w-auto" role="img" aria-label="ภาพการวางเท้าและบัตร">
      <g transform={mirror ? 'translate(200 0) scale(-1 1)' : undefined}>
        {/* Floor */}
        <rect x="0" y="0" width="200" height="132" rx="10" fill="rgba(255,255,255,0.04)" />
        {/* Wall, or the line the heel and the card share */}
        {openFloor
          ? <line x1="8" y1="132" x2="192" y2="132" stroke="rgba(56,189,248,0.8)" strokeWidth="1.5" strokeDasharray="5 4" />
          : <rect x="0" y="132" width="200" height="18" fill="rgba(56,189,248,0.35)" />}
        {/* Left foot seen from above: heel at the wall, big toe on the right */}
        <path
          d="M78 130 C66 130 62 116 63 100 C64 84 60 70 62 54 C64 36 72 22 86 20 C98 18 108 24 111 38 C114 52 112 70 110 86 C108 104 108 118 102 126 C98 131 88 131 78 130 Z"
          fill="rgba(251,191,146,0.85)"
        />
        {/* Toes */}
        <ellipse cx="104" cy="22" rx="7" ry="8" fill="rgba(251,191,146,0.95)" />
        <ellipse cx="91" cy="15" rx="5" ry="6" fill="rgba(251,191,146,0.95)" />
        <ellipse cx="80" cy="17" rx="4.5" ry="5.5" fill="rgba(251,191,146,0.95)" />
        <ellipse cx="71" cy="22" rx="4" ry="5" fill="rgba(251,191,146,0.95)" />
        <ellipse cx="64" cy="29" rx="3.5" ry="4.5" fill="rgba(251,191,146,0.95)" />
        {/* Card on the big-toe side, long edge on the wall */}
        <rect x="128" y="100" width="52" height="32" rx="3" fill="rgba(52,211,153,0.85)" />
        <rect x="132" y="106" width="16" height="11" rx="1.5" fill="rgba(255,255,255,0.6)" />
      </g>
      <text x="100" y="145" textAnchor="middle" fontSize="9" fill="white" fillOpacity="0.85">{openFloor ? 'ปลายส้นและขอบบัตรอยู่แนวเดียวกัน' : 'ผนัง'}</text>
      <text x={mirror ? 46 : 154} y="95" textAnchor="middle" fontSize="9" fill="white" fillOpacity="0.85">บัตร</text>
    </svg>
  );
}

/** Phone or tablet; false on a computer (no back camera facing the floor). */
function isMobileDevice(): boolean {
  const agentData = (navigator as Navigator & { userAgentData?: { mobile?: boolean } }).userAgentData;
  if (agentData && typeof agentData.mobile === 'boolean') return agentData.mobile;
  return /Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent) || navigator.maxTouchPoints > 1;
}
const subscribeNever = () => () => {};

export function Step1Instructions({
  onStart,
  footSide,
  onFootSideChange,
  opencvReady,
  footSegmenterReady,
  wall,
}: Step1InstructionsProps) {
  const isLoading = !opencvReady;
  const unanswered = wall?.heelAtWall === null;
  const openFloor = wall?.heelAtWall === false;
  // Server render assumes a phone, so the note appears only on a computer.
  const onComputer = useSyncExternalStore(subscribeNever, () => !isMobileDevice(), () => false);

  return (
    <div className="flex flex-col gap-5 animate-in fade-in slide-in-from-bottom-4 duration-500">
      <div className="text-center space-y-1">
        <h2 className="text-2xl font-bold text-white">วัดขนาดเท้าด้วยมือถือ</h2>
        <p className="text-white/50 text-sm">ใช้เวลาไม่ถึง 1 นาที ใช้แค่บัตร 1 ใบ{openFloor ? '' : 'กับผนัง'}</p>
      </div>

      <div className="space-y-2">
        <div className="text-center text-xs font-semibold text-white/60">วัดเท้าข้างไหน</div>
        <FootSideToggle value={footSide} onChange={onFootSideChange} />
      </div>

      {wall && (
        <div className="space-y-2">
          <div className="text-center text-xs font-semibold text-white/60">ส้นเท้าชิดผนังไหม</div>
          <WallToggle value={wall.heelAtWall} onChange={wall.onChange} />
        </div>
      )}

      {onComputer && (
        <div className="rounded-xl bg-amber-500/15 border border-amber-400/40 p-3 text-sm text-amber-100 text-center leading-relaxed">
          เปิดหน้านี้บนมือถือ แล้วใช้กล้องหลังส่องลงที่พื้น
          <br />
          <span className="text-xs text-amber-100/70">กล้องหน้าคอมพิวเตอร์จะเห็นหน้าและมือแทนเท้า</span>
        </div>
      )}

      <SetupPicture footSide={footSide} openFloor={openFloor} />

      <ol className="space-y-2.5">
        {(openFloor ? OPEN_FLOOR_STEPS : WALL_STEPS).map(({ title, desc }, index) => (
          <li key={title} className="flex gap-3 rounded-2xl bg-white/5 border border-white/10 p-3">
            <span className="flex h-7 w-7 flex-shrink-0 items-center justify-center rounded-full bg-indigo-500 text-sm font-bold text-white">
              {index + 1}
            </span>
            <div>
              <div className="text-sm font-semibold text-white">{title}</div>
              <div className="text-xs text-white/60 leading-relaxed">{desc}</div>
            </div>
          </li>
        ))}
      </ol>

      <button
        onClick={onStart}
        disabled={isLoading || unanswered}
        className={`
          w-full py-4 rounded-2xl text-base font-bold transition-all duration-300 relative overflow-hidden
          ${isLoading || unanswered
            ? 'bg-white/5 text-white/25 cursor-not-allowed'
            : 'bg-gradient-to-r from-indigo-600 to-violet-600 hover:from-indigo-500 hover:to-violet-500 text-white shadow-xl shadow-indigo-500/20 active:scale-[0.98]'
          }
        `}
      >
        {isLoading ? (
          <span className="flex items-center justify-center gap-2">
            <span className="w-4 h-4 border-2 border-white/20 border-t-white/60 rounded-full animate-spin" />
            กำลังเตรียมระบบ…
          </span>
        ) : unanswered ? (
          'เลือกก่อนว่าส้นเท้าชิดผนังไหม'
        ) : (
          '📷 เริ่มวัดเท้า'
        )}
      </button>

      <Link
        href="/validation"
        className="flex w-full items-center justify-center gap-2 rounded-2xl border border-white/15 bg-white/5 py-3 text-sm font-semibold text-white/80 hover:bg-white/10 active:scale-[0.98]"
      >
        <ChartColumn className="h-4 w-4" aria-hidden /> ดูสถิติผลทดสอบ
      </Link>

      <p className="text-center text-[11px] text-white/35 leading-relaxed">
        ประมวลผลในเครื่องเท่านั้น ไม่อ่านข้อมูลบนบัตร
      </p>

      {process.env.NODE_ENV === 'development' && (
        <div className="flex flex-col items-center gap-1 text-[10px] text-white/30">
          <span>
            OpenCV {opencvReady ? 'ready' : 'loading'} · FootNet {footSegmenterReady ? 'ready' : 'loading'}
          </span>
        </div>
      )}
    </div>
  );
}
