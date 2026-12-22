'use client';

import { useCallback, useEffect, useMemo, useState } from 'react';
import Link from 'next/link';
import { ArrowLeft, Download, Trash2 } from 'lucide-react';
import {
  clearValidationRecords,
  deleteValidationRecord,
  listValidationRecords,
  type ValidationRecord,
} from '@/lib/validation/store';
import {
  ACCURACY_TARGET,
  LENGTH_TOLERANCE_MM,
  computeValidationStats,
} from '@/lib/validation/stats';

/** Schema read by `python -m ml.footdata import-validation`. */
const EXPORT_SCHEMA = 'foot-measure-validation/v1';

function percent(value: number): string {
  return `${(value * 100).toFixed(1)}%`;
}

function signed(value: number): string {
  return `${value >= 0 ? '+' : ''}${value.toFixed(1)}`;
}

/** How much repeated errors scatter; null for fewer than two. */
function standardDeviation(values: number[]): number | null {
  if (values.length < 2) return null;
  const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
  return Math.sqrt(values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / (values.length - 1));
}

function download(filename: string, content: string): void {
  const blob = new Blob([content], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  URL.revokeObjectURL(url);
}

export default function ValidationPage() {
  const [records, setRecords] = useState<ValidationRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const reload = useCallback(async () => {
    try {
      setRecords(await listValidationRecords());
      setError(null);
    } catch (loadError) {
      setError(loadError instanceof Error ? loadError.message : 'โหลดข้อมูลไม่สำเร็จ');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    // Load once on mount; IndexedDB is only available in the browser.
    // eslint-disable-next-line react-hooks/set-state-in-effect -- async load sets state after await
    void reload();
  }, [reload]);

  const stats = useMemo(
    () =>
      computeValidationStats(
        records.map((record) => ({
          measuredLengthMm: record.measuredLengthMm,
          measuredWidthMm: record.measuredWidthMm,
          trueLengthMm: record.trueLengthMm,
          trueWidthMm: record.trueWidthMm,
        }))
      ),
    [records]
  );

  // Photo mode against live scanning, shown once both have been tried.
  const byMode = useMemo(() => {
    const groups = [
      { label: 'สแกนสด', items: records.filter((record) => record.capture && !record.capture.photo) },
      { label: 'ถ่ายภาพ', items: records.filter((record) => record.capture?.photo && record.capture.photo.moved.length === 0) },
      { label: 'ถ่ายภาพ + แก้เอง', items: records.filter((record) => (record.capture?.photo?.moved.length ?? 0) > 0) },
    ].filter((group) => group.items.length > 0);
    return groups.map(({ label, items }) => ({
      label,
      stats: computeValidationStats(items),
      spread: standardDeviation(items.map((item) => item.measuredLengthMm - item.trueLengthMm)),
    }));
  }, [records]);

  const exportAll = (includeImages: boolean) => {
    const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-');
    download(
      `foot-validation-${includeImages ? 'full' : 'numbers'}-${stamp}.json`,
      JSON.stringify(
        {
          schema: EXPORT_SCHEMA,
          exportedAt: new Date().toISOString(),
          stats,
          records: records.map((record) =>
            includeImages ? record : { ...record, capture: record.capture ? { ...record.capture, frameImage: '' } : null }
          ),
        },
        null,
        includeImages ? 0 : 2
      )
    );
  };

  const handleDelete = async (id: string) => {
    if (!window.confirm('ลบรายการนี้? ลบแล้วกู้คืนไม่ได้')) return;
    await deleteValidationRecord(id);
    await reload();
  };

  const handleClear = async () => {
    if (!window.confirm(`ลบข้อมูลทดสอบทั้งหมด ${records.length} รายการ? ลบแล้วกู้คืนไม่ได้`)) return;
    await clearValidationRecords();
    await reload();
  };

  return (
    <div className="min-h-screen bg-gray-950 text-white">
      <div className="w-full max-w-md mx-auto px-4 py-6 flex flex-col gap-5">
        <Link href="/measure" className="inline-flex items-center gap-1 text-white/50 text-sm">
          <ArrowLeft className="w-4 h-4" /> กลับไปวัดเท้า
        </Link>
        <div>
          <h1 className="text-xl font-bold">ผลทดสอบความแม่นยำ</h1>
          <p className="text-white/40 text-xs mt-1">
            เก็บในเครื่องนี้เท่านั้น เกณฑ์: ความยาวคลาดไม่เกิน ±{LENGTH_TOLERANCE_MM} มม. (ครึ่งไซส์)
            ใน {percent(ACCURACY_TARGET)} ของการวัด
          </p>
        </div>

        {error && <div className="text-red-400 text-sm">{error}</div>}
        {loading ? (
          <div className="text-white/40 text-sm">กำลังโหลด…</div>
        ) : stats.count === 0 ? (
          <div className="rounded-2xl bg-white/5 border border-white/10 p-4 text-sm text-white/60">
            ยังไม่มีข้อมูล วัดเท้าแล้วกด &quot;ทดสอบความแม่นยำ&quot; ในหน้าผลลัพธ์
          </div>
        ) : (
          <div className="rounded-2xl bg-white/5 border border-white/10 p-4 grid grid-cols-2 gap-3 text-sm">
            <Stat label="จำนวนการวัด" value={String(stats.count)} />
            <Stat
              label={`อยู่ในเกณฑ์ ±${LENGTH_TOLERANCE_MM} มม.`}
              value={percent(stats.withinToleranceRate)}
              tone={stats.withinToleranceRate >= ACCURACY_TARGET ? 'good' : 'warn'}
            />
            <Stat label="ไซส์ EU ตรงกับค่าจริง" value={percent(stats.sizeMatchRate)} />
            <Stat label="ความยาวคลาดเฉลี่ย" value={`${stats.lengthMaeMm.toFixed(2)} มม.`} />
            <Stat label="ความยาวเอนเอียง (bias)" value={`${signed(stats.lengthBiasMm)} มม.`} />
            <Stat label="คลาด 95th percentile" value={`${stats.lengthP95AbsMm.toFixed(1)} มม.`} />
            <Stat
              label={`ความกว้างคลาดเฉลี่ย (${stats.widthCount})`}
              value={stats.widthCount > 0 ? `${stats.widthMaeMm.toFixed(1)} มม.` : '—'}
            />
            <Stat
              label="ขั้นต่ำที่ยืนยันได้ (95% CI)"
              value={percent(stats.withinToleranceLowerBound)}
              tone={stats.meetsTarget ? 'good' : 'warn'}
            />
            <p className="col-span-2 text-[11px] text-white/40 leading-relaxed">
              {stats.meetsTarget
                ? 'ผ่านเป้า 95% อย่างมีนัยสำคัญทางสถิติ'
                : 'ยังยืนยันเป้า 95% ไม่ได้ — ต้องมีข้อมูลมากพอ (อย่างน้อยประมาณ 75 การวัดที่ผ่านเกณฑ์ทั้งหมด) และหลายคน หลายพื้น หลายมือถือ'}
            </p>
          </div>
        )}

        {byMode.length > 1 && (
          <div className="rounded-2xl bg-white/5 border border-white/10 p-4 text-sm">
            <div className="font-semibold">เทียบวิธีวัด</div>
            <table className="mt-2 w-full text-left text-xs">
              <thead className="text-white/50">
                <tr>
                  <th className="py-1 font-medium">วิธี</th>
                  <th className="py-1 font-medium">ครั้ง</th>
                  <th className="py-1 font-medium">คลาดเฉลี่ย</th>
                  <th className="py-1 font-medium">แกว่ง (SD)</th>
                  <th className="py-1 font-medium">ในเกณฑ์</th>
                </tr>
              </thead>
              <tbody className="tabular-nums">
                {byMode.map(({ label, spread, stats: modeStats }) => (
                  <tr key={label} className="border-t border-white/10">
                    <td className="py-1.5">{label}</td>
                    <td>{modeStats.count}</td>
                    <td>{modeStats.lengthMaeMm.toFixed(1)} มม.</td>
                    <td>{spread === null ? '—' : `${spread.toFixed(1)} มม.`}</td>
                    <td>{percent(modeStats.withinToleranceRate)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {records.length > 0 && (
          <>
            <div className="grid grid-cols-2 gap-3">
              <button
                onClick={() => exportAll(false)}
                className="flex items-center justify-center gap-2 py-3 rounded-2xl bg-white/5 border border-white/10 text-white/70 text-sm"
              >
                <Download className="w-4 h-4" /> ส่งออกตัวเลข
              </button>
              <button
                onClick={() => exportAll(true)}
                className="flex items-center justify-center gap-2 py-3 rounded-2xl bg-sky-500/15 border border-sky-400/25 text-sky-200 text-sm"
              >
                <Download className="w-4 h-4" /> ส่งออกพร้อมภาพ (เทรน)
              </button>
            </div>

            <div className="flex flex-col gap-2">
              {records.map((record) => {
                const errorMm = record.measuredLengthMm - record.trueLengthMm;
                const within = Math.abs(errorMm) <= LENGTH_TOLERANCE_MM;
                return (
                  <div
                    key={record.id}
                    className="rounded-xl bg-white/5 border border-white/10 p-3 flex items-center gap-3 text-xs"
                  >
                    {record.capture?.frameImage ? (
                      // eslint-disable-next-line @next/next/no-img-element -- local data URL thumbnail
                      <img
                        src={record.capture.frameImage}
                        alt=""
                        className="w-12 h-16 object-cover rounded-md bg-black/40"
                      />
                    ) : (
                      <div className="w-12 h-16 rounded-md bg-black/40" />
                    )}
                    <div className="flex-1 min-w-0">
                      <div className={within ? 'text-emerald-300' : 'text-amber-300'}>
                        {signed(errorMm)} มม. ({record.measuredLengthMm.toFixed(1)} / จริง {record.trueLengthMm.toFixed(1)})
                      </div>
                      <div className="text-white/40 truncate">
                        {new Date(record.createdAt).toLocaleString()} · {record.footSide === 'left' ? 'ซ้าย' : 'ขวา'}
                        {record.note ? ` · ${record.note}` : ''}
                      </div>
                    </div>
                    <button
                      onClick={() => void handleDelete(record.id)}
                      aria-label="ลบรายการ"
                      className="p-2 text-white/30 hover:text-red-400"
                    >
                      <Trash2 className="w-4 h-4" />
                    </button>
                  </div>
                );
              })}
            </div>

            <button onClick={() => void handleClear()} className="text-red-400/70 text-xs underline self-center">
              ลบข้อมูลทดสอบทั้งหมด
            </button>
          </>
        )}
      </div>
    </div>
  );
}

function Stat({ label, value, tone }: { label: string; value: string; tone?: 'good' | 'warn' }) {
  return (
    <div className="flex flex-col gap-0.5">
      <span className="text-white/40 text-[11px]">{label}</span>
      <span
        className={`text-base font-semibold ${
          tone === 'good' ? 'text-emerald-300' : tone === 'warn' ? 'text-amber-300' : 'text-white'
        }`}
      >
        {value}
      </span>
    </div>
  );
}
