'use client';

import { MeasurementResult } from '@/types';
import { MeasurementCard } from '@/components/ui/MeasurementCard';
import { Share2, Download } from 'lucide-react';
import { ValidationPanel } from '@/components/validation/ValidationPanel';
import type { ValidationCapture } from '@/lib/validation/store';
import { FOOT_TRACK_TARGET_SAMPLES } from '@/constants';

import type { FootSide } from '@/lib/validation/store';

interface Step3ResultsProps {
  measurement: MeasurementResult;
  capture?: ValidationCapture | null;
  onRemeasure: () => void;
  footSide?: FootSide;
  /** How the result was taken; defaults to the live scan's wording. */
  sourceNote?: string;
}

export function Step3Results({ measurement, capture = null, onRemeasure, footSide = 'right', sourceNote }: Step3ResultsProps) {
  const handleShare = async () => {
    const size = measurement.shoeSize;
    const shoeText = size
      ? `\nแนวทางไซซ์รองเท้า: EU ${size.eu} | US Men ${size.usMen} | US Women ${size.usWomen} | UK ${size.uk}` +
        (size.alternative
          ? `\nอยู่ระหว่างไซซ์ อาจใส่ได้: EU ${size.alternative.eu} | US Men ${size.alternative.usMen} | US Women ${size.alternative.usWomen} | UK ${size.alternative.uk}`
          : '')
      : '';
    const text = `ขนาดเท้า: ${measurement.footLengthCm} ซม. × ${measurement.footWidthCm} ซม.${shoeText}\nวัดด้วย FootMeasure 📏`;

    if (navigator.share) {
      try {
        await navigator.share({ title: 'My Foot Measurement', text });
      } catch {}
    } else {
      await navigator.clipboard.writeText(text);
      alert('Copied to clipboard!');
    }
  };

  return (
    <div className="flex flex-col gap-5 animate-in fade-in slide-in-from-bottom-4 duration-500">
      {/* Header */}
      <div className="text-center">
        <div className="text-4xl mb-2">✅</div>
        <h2 className="text-xl font-bold text-white">ผลการวัด</h2>
        <p className="text-white/40 text-sm mt-1">{sourceNote ?? `วัดจากภาพที่นิ่ง ${FOOT_TRACK_TARGET_SAMPLES} ภาพ`}</p>
      </div>

      {/* Main result card */}
      <MeasurementCard result={measurement} onRemeasure={onRemeasure} />

      {/* Action row */}
      <div className="grid grid-cols-2 gap-3">
        <button
          onClick={handleShare}
          className="flex items-center justify-center gap-2 py-3 rounded-2xl bg-white/5 border border-white/10 text-white/60 hover:text-white hover:bg-white/10 transition-all text-sm font-medium"
        >
          <Share2 className="w-4 h-4" />
          แชร์
        </button>
        <button
          onClick={() => {
            const data = JSON.stringify(measurement, null, 2);
            const blob = new Blob([data], { type: 'application/json' });
            const url = URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = `foot-measurement-${new Date().toISOString().slice(0, 10)}.json`;
            a.click();
            URL.revokeObjectURL(url);
          }}
          className="flex items-center justify-center gap-2 py-3 rounded-2xl bg-white/5 border border-white/10 text-white/60 hover:text-white hover:bg-white/10 transition-all text-sm font-medium"
        >
          <Download className="w-4 h-4" />
          ส่งออก JSON
        </button>
      </div>

      <ValidationPanel measurement={measurement} capture={capture} initialFootSide={footSide} />

      {/* Accuracy note */}
      <div className="rounded-xl bg-amber-500/8 border border-amber-500/15 p-3 text-center">
        <p className="text-amber-300/70 text-[11px] leading-relaxed">
          ⚠️ ผลนี้ยังไม่ใช่การวัดทางการแพทย์ และยังต้องตรวจสอบความคลาดเคลื่อนกับโทรศัพท์ บัตร และเท้าจริงหลายขนาดก่อนใช้งานเชิงพาณิชย์
        </p>
      </div>
    </div>
  );
}
