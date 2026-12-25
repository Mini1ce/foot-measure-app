'use client';

import {
  CARD_ASPECT_RATIO,
  CARD_GUIDE_LAYOUT,
  FOOT_GUIDE_RECT,
} from '@/constants';

function percentage(value: number): string {
  return `${value * 100}%`;
}

/**
 * Display-space placement guides aligned with the object-cover ROI mapping.
 * `mirrored`: right-foot layout, foot guide on the right and card on the left.
 */
export function GuideOverlay({
  mirrored = false,
  lineReady = false,
  wallOptional = false,
}: {
  mirrored?: boolean;
  /** Photo mode: the foot and card sit on the wall line, shown in green. */
  lineReady?: boolean;
  /** Photo mode: the line marks the heel's end, with or without a wall there. */
  wallOptional?: boolean;
}) {
  const footX = mirrored ? 1 - FOOT_GUIDE_RECT.x - FOOT_GUIDE_RECT.width : FOOT_GUIDE_RECT.x;
  const cardX = mirrored ? 1 - CARD_GUIDE_LAYOUT.x - CARD_GUIDE_LAYOUT.width : CARD_GUIDE_LAYOUT.x;
  return (
    <div className="absolute inset-0 pointer-events-none overflow-hidden">
      <div
        className="absolute inset-0 opacity-30"
        style={{
          backgroundImage:
            'linear-gradient(rgba(255,255,255,.08) 1px, transparent 1px), linear-gradient(90deg, rgba(255,255,255,.08) 1px, transparent 1px)',
          backgroundSize: '40px 40px',
        }}
      />

      <div
        className="absolute rounded-3xl border-2 border-dashed border-indigo-400/60 bg-indigo-500/5 shadow-[0_0_24px_rgba(99,102,241,0.22)]"
        style={{
          left: percentage(footX),
          top: percentage(FOOT_GUIDE_RECT.y),
          width: percentage(FOOT_GUIDE_RECT.width),
          height: percentage(FOOT_GUIDE_RECT.height),
        }}
      >
        <div className="absolute left-1/2 top-0 -translate-x-1/2 -translate-y-px whitespace-nowrap rounded-b-xl bg-indigo-500/90 px-4 py-1 text-[10px] font-bold tracking-wide text-white">
          วางเท้าในกรอบ
        </div>
        <div className="absolute inset-0 flex items-center justify-center text-6xl text-white/10">
          👣
        </div>
      </div>

      <div
        className="absolute"
        style={{
          left: percentage(cardX),
          bottom: percentage(CARD_GUIDE_LAYOUT.bottom),
          width: percentage(CARD_GUIDE_LAYOUT.width),
          aspectRatio: '1',
        }}
      >
        <div
          className="absolute bottom-0 left-0 w-full rounded-xl border-2 border-dashed border-emerald-400/70 bg-emerald-500/8 shadow-[0_0_18px_rgba(16,185,129,0.2)]"
          style={{ aspectRatio: String(CARD_ASPECT_RATIO) }}
        />
        {/* Label above the box, never over the card it asks for. The card
            lies flat with its long edge on the wall line, like the heel. */}
        <div
          className="absolute left-1/2 -translate-x-1/2 whitespace-nowrap rounded-lg bg-emerald-500/90 px-2 py-0.5 text-[9px] font-bold text-white"
          style={{ bottom: `calc(${100 / CARD_ASPECT_RATIO}% + 4px)` }}
        >
          {wallOptional ? 'บัตร: ขอบล่างทับเส้นฟ้า' : 'บัตร: ขอบยาวแนบผนังไม่มีช่อง'}
        </div>
      </div>

      {/* The wall line: both guides end here, and so do the heel and the card. */}
      <div
        className={`absolute inset-x-0 ${lineReady ? 'border-t-4 border-emerald-400' : 'border-t-2 border-sky-300/80'}`}
        style={{ top: percentage(FOOT_GUIDE_RECT.y + FOOT_GUIDE_RECT.height) }}
      >
        <div className={`absolute ${mirrored ? 'right-2' : 'left-2'} top-0.5 whitespace-nowrap rounded ${lineReady ? 'bg-emerald-500/90' : 'bg-sky-500/85'} px-1.5 py-0.5 text-[9px] font-bold text-white`}>
          {wallOptional ? 'ปลายส้นเท้าและขอบล่างของบัตรอยู่ที่เส้นนี้' : 'ผนัง: ส้นเท้าและบัตรชิดเส้นนี้'}
        </div>
      </div>

      <div className="absolute inset-x-0 top-7 text-center text-[10px] text-white/60">
        ถือกล้องขนานกับพื้น มองลงตรงๆ และถือนิ่ง
      </div>
    </div>
  );
}
