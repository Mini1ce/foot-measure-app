'use client';

import type { FootSide } from '@/lib/validation/store';

interface FootSideToggleProps {
  value: FootSide;
  onChange: (side: FootSide) => void;
  compact?: boolean;
}

/**
 * Which foot is measured. The card goes on the big-toe side, so a right foot
 * gets the card guide on the left of the screen and a left foot on the right.
 */
export function FootSideToggle({ value, onChange, compact = false }: FootSideToggleProps) {
  const options: Array<{ side: FootSide; label: string; hint: string }> = [
    { side: 'left', label: 'เท้าซ้าย', hint: 'บัตรอยู่ด้านขวา' },
    { side: 'right', label: 'เท้าขวา', hint: 'บัตรอยู่ด้านซ้าย' },
  ];
  return (
    <div className="grid grid-cols-2 gap-2" role="radiogroup" aria-label="เลือกเท้าที่จะวัด">
      {options.map(({ side, label, hint }) => {
        const active = value === side;
        return (
          <button
            key={side}
            type="button"
            role="radio"
            aria-checked={active}
            onClick={() => onChange(side)}
            className={`rounded-xl border text-center transition-colors ${compact ? 'px-2 py-1.5' : 'px-3 py-3'} ${
              active
                ? 'border-indigo-400/70 bg-indigo-500/20 text-white'
                : 'border-white/10 bg-white/5 text-white/50 hover:bg-white/10'
            }`}
          >
            <div className={`font-bold ${compact ? 'text-xs' : 'text-sm'}`}>{label}</div>
            {!compact && <div className="mt-0.5 text-[10px] text-white/45">{hint}</div>}
          </button>
        );
      })}
    </div>
  );
}
