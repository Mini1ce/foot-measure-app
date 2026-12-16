'use client';

import { useState } from 'react';
import Link from 'next/link';
import { FlaskConical, Check } from 'lucide-react';
import type { MeasurementResult } from '@/types';
import {
  createRecordId,
  saveValidationRecord,
  type FootSide,
  type ValidationCapture,
} from '@/lib/validation/store';
import { LENGTH_TOLERANCE_MM } from '@/lib/validation/stats';

interface ValidationPanelProps {
  measurement: MeasurementResult;
  capture: ValidationCapture | null;
  /** The side chosen before scanning. */
  initialFootSide?: FootSide;
}

function parseMillimetres(value: string): number | null {
  const number = Number.parseFloat(value.replace(',', '.'));
  return Number.isFinite(number) && number > 0 ? number : null;
}

/**
 * Accuracy test: record the hand-measured length next to the app's result.
 * Stored on this device only; export from /validation.
 */
export function ValidationPanel({ measurement, capture, initialFootSide = 'right' }: ValidationPanelProps) {
  const [open, setOpen] = useState(false);
  const [trueLength, setTrueLength] = useState('');
  const [trueWidth, setTrueWidth] = useState('');
  const [footSide, setFootSide] = useState<FootSide>(initialFootSide);
  const [note, setNote] = useState('');
  const [saving, setSaving] = useState(false);
  const [savedError, setSavedError] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);

  const measuredLengthMm = measurement.footLengthMm ?? measurement.footLengthCm * 10;
  const measuredWidthMm = measurement.footWidthMm ?? measurement.footWidthCm * 10;
  const trueLengthMm = parseMillimetres(trueLength);
  const lengthValid = trueLengthMm !== null && trueLengthMm >= 100 && trueLengthMm <= 400;

  const handleSave = async () => {
    if (!lengthValid || trueLengthMm === null) return;
    setSaving(true);
    setError(null);
    try {
      await saveValidationRecord({
        id: createRecordId(),
        createdAt: Date.now(),
        measuredLengthMm,
        measuredWidthMm,
        confidence: measurement.confidence,
        quality: measurement.quality,
        trueLengthMm,
        trueWidthMm: parseMillimetres(trueWidth),
        footSide,
        note: note.trim().slice(0, 200),
        userAgent: typeof navigator !== 'undefined' ? navigator.userAgent : '',
        capture,
      });
      setSavedError(measuredLengthMm - trueLengthMm);
    } catch (saveError) {
      setError(saveError instanceof Error ? saveError.message : 'บันทึกไม่สำเร็จ');
    } finally {
      setSaving(false);
    }
  };

  if (!open) {
    return (
      <button
        onClick={() => setOpen(true)}
        className="flex items-center justify-center gap-2 py-3 rounded-2xl bg-sky-500/10 border border-sky-400/20 text-sky-300 hover:bg-sky-500/15 transition-all text-sm font-medium"
      >
        <FlaskConical className="w-4 h-4" />
        ทดสอบความแม่นยำ (กรอกค่าวัดจริง)
      </button>
    );
  }

  if (savedError !== null) {
    const within = Math.abs(savedError) <= LENGTH_TOLERANCE_MM;
    return (
      <div className="rounded-2xl bg-white/5 border border-white/10 p-4 flex flex-col gap-3 text-sm">
        <div className="flex items-center gap-2 text-emerald-300 font-medium">
          <Check className="w-4 h-4" /> บันทึกแล้ว (เก็บในเครื่องนี้เท่านั้น)
        </div>
        <div className={within ? 'text-emerald-300' : 'text-amber-300'}>
          ความยาวคลาด {savedError >= 0 ? '+' : ''}{savedError.toFixed(1)} มม.
          {within ? ' (อยู่ในเกณฑ์ ±2.5 มม.)' : ' (เกินเกณฑ์ ±2.5 มม.)'}
        </div>
        <Link href="/validation" className="text-sky-300 underline text-xs">
          ดูสถิติทั้งหมดและส่งออกข้อมูล →
        </Link>
      </div>
    );
  }

  return (
    <div className="rounded-2xl bg-white/5 border border-white/10 p-4 flex flex-col gap-3 text-sm">
      <div className="text-white font-medium">ทดสอบความแม่นยำ</div>
      <p className="text-white/50 text-xs leading-relaxed">
        ยืนให้ส้นเท้าชิดผนัง วางหนังสือหรือกล่องชิดปลายนิ้วเท้าที่ยาวที่สุด แล้ววัดจากผนังถึงหนังสือด้วยไม้บรรทัด
        (หรือใช้ Brannock) แอปวัดได้ {measuredLengthMm.toFixed(1)} มม.
      </p>
      <label className="flex flex-col gap-1 text-white/70 text-xs">
        ความยาวจริง (มม.) *
        <input
          inputMode="decimal"
          value={trueLength}
          onChange={(event) => setTrueLength(event.target.value)}
          placeholder="เช่น 254"
          className="rounded-xl bg-black/30 border border-white/15 px-3 py-2 text-white text-base"
        />
      </label>
      <label className="flex flex-col gap-1 text-white/70 text-xs">
        ความกว้างจริง (มม., ไม่บังคับ)
        <input
          inputMode="decimal"
          value={trueWidth}
          onChange={(event) => setTrueWidth(event.target.value)}
          placeholder="ส่วนที่กว้างที่สุดของหน้าเท้า"
          className="rounded-xl bg-black/30 border border-white/15 px-3 py-2 text-white text-base"
        />
      </label>
      <div className="flex gap-2">
        {(['left', 'right'] as const).map((side) => (
          <button
            key={side}
            onClick={() => setFootSide(side)}
            className={`flex-1 rounded-xl py-2 text-xs border ${
              footSide === side
                ? 'bg-sky-500/20 border-sky-400/40 text-sky-200'
                : 'bg-black/20 border-white/10 text-white/50'
            }`}
          >
            {side === 'left' ? 'เท้าซ้าย' : 'เท้าขวา'}
          </button>
        ))}
      </div>
      <label className="flex flex-col gap-1 text-white/70 text-xs">
        หมายเหตุ (รหัสผู้ทดสอบ, ชนิดพื้น, รุ่นมือถือ — ห้ามใส่ชื่อจริง)
        <input
          value={note}
          onChange={(event) => setNote(event.target.value)}
          maxLength={200}
          placeholder="เช่น P07 พื้นกระเบื้องขาว"
          className="rounded-xl bg-black/30 border border-white/15 px-3 py-2 text-white text-base"
        />
      </label>
      {error && <div className="text-red-400 text-xs">{error}</div>}
      <button
        disabled={!lengthValid || saving}
        onClick={handleSave}
        className="rounded-2xl py-3 bg-sky-500 text-white font-medium disabled:opacity-40"
      >
        {saving ? 'กำลังบันทึก…' : 'บันทึกผลทดสอบ'}
      </button>
      {!capture && (
        <div className="text-amber-300/70 text-[11px]">ไม่มีภาพเฟรมแนบ บันทึกได้เฉพาะตัวเลข</div>
      )}
    </div>
  );
}
