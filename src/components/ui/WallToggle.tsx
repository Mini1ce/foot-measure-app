'use client';

interface WallToggleProps {
  /** Null until the user has answered. */
  value: boolean | null;
  onChange: (heelAtWall: boolean) => void;
}

const OPTIONS = [
  { heelAtWall: true, label: 'ชิดผนัง', hint: 'แม่นที่สุด' },
  { heelAtWall: false, label: 'ไม่ชิด / ไม่มีผนัง', hint: 'ต้องเห็นปลายส้น' },
];

/**
 * Whether the heel touches a wall. The picture alone does not always tell:
 * a window's glare on a wooden floor looks like one.
 */
export function WallToggle({ value, onChange }: WallToggleProps) {
  return (
    <div className="grid grid-cols-2 gap-2" role="radiogroup" aria-label="ส้นเท้าชิดผนังไหม">
      {OPTIONS.map(({ heelAtWall, label, hint }) => {
        const active = value === heelAtWall;
        return (
          <button
            key={label}
            type="button"
            role="radio"
            aria-checked={active}
            onClick={() => onChange(heelAtWall)}
            className={`rounded-xl border px-3 py-3 text-center transition-colors ${
              active
                ? 'border-indigo-400/70 bg-indigo-500/20 text-white'
                : 'border-white/10 bg-white/5 text-white/50 hover:bg-white/10'
            }`}
          >
            <div className="text-sm font-bold">{label}</div>
            <div className="mt-0.5 text-[10px] text-white/45">{hint}</div>
          </button>
        );
      })}
    </div>
  );
}
