'use client';

import { useEffect, useMemo, useRef, useState, type PointerEvent as ReactPointerEvent } from 'react';
import type { MeasurementResult, Point } from '@/types';
import type { BurstOutcome } from '@/hooks/usePhotoCapture';
import type { ValidationCapture } from '@/lib/validation/store';
import { heelLineMm, heelMark, toeLineMark, type MarkedMeasurement, type Marks } from '@/lib/capture/stills';
import { photoCaptureRecord, photoResult, remeasureStill, type MovedMark } from '@/lib/capture/remeasure';

type Reviewable = Exclude<BurstOutcome, { kind: 'failed' }>;
type View = 'all' | 'card' | 'toe' | 'sides';
interface Box { x: number; y: number; width: number; height: number }

interface PhotoReviewProps {
  outcome: Reviewable;
  trigger: 'auto' | 'manual';
  onConfirm: (measurement: MeasurementResult, capture: ValidationCapture | null) => void;
  onRetake: () => void;
}

/** How far from a handle (screen px) a finger still grabs it. */
const GRAB_PX = 48;

function around(points: Point[], margin: number, aspect: number): Box {
  const xs = points.map((point) => point.x);
  const ys = points.map((point) => point.y);
  const width = Math.max(Math.max(...xs) - Math.min(...xs) + margin * 2, (Math.max(...ys) - Math.min(...ys) + margin * 2) * aspect);
  const height = width / aspect;
  return {
    x: (Math.min(...xs) + Math.max(...xs)) / 2 - width / 2,
    y: (Math.min(...ys) + Math.max(...ys)) / 2 - height / 2,
    width,
    height,
  };
}

const viewBox = (box: Box) => `${box.x} ${box.y} ${box.width} ${box.height}`;
const pathOf = (points: Point[]) => points.map((point) => `${point.x + 0.5},${point.y + 0.5}`).join(' ');

/** The two ends of the card edge lowest in the picture: the one against the wall. */
function wallEdge(corners: Point[]): [Point, Point] {
  let best = 0;
  for (let edge = 1; edge < 4; edge++) {
    const mid = (index: number) => corners[index].y + corners[(index + 1) % 4].y;
    if (mid(edge) > mid(best)) best = edge;
  }
  return [corners[best], corners[(best + 1) % 4]];
}

/** The chosen still with its outlines. The card corners and the toe can be dragged. */
export function PhotoReview({ outcome, trigger, onConfirm, onRetake }: PhotoReviewProps) {
  const { still } = outcome;
  const { frameWidth, frameHeight, rois, result } = still;
  const agreement = outcome.kind === 'agreed' ? outcome.agreement : null;
  const needsFoot = outcome.kind === 'mark-foot';
  // The heel line: where the heel is seen to end, or else at the card's edge.
  const heelMm = agreement?.heelMm ?? heelLineMm([result]);
  const noWall = agreement?.noWall ?? result.heelUnsure;
  const heelUnsure = agreement?.heelUnsure ?? result.heelUnsure;

  const [marks, setMarks] = useState<Marks>(() => ({
    cardCorners: result.card.corners ?? [],
    toe: needsFoot ? null : result.toeEdge,
    heel: heelMark(result.card, result.foot, heelMm, frameWidth, frameHeight, {
      x: rois.footGuide.x + rois.footGuide.width / 2,
      y: rois.footGuide.y + rois.footGuide.height,
    }),
    sides: null,
  }));
  const [firstSide, setFirstSide] = useState<Point | null>(null);
  const [moved, setMoved] = useState<MovedMark[]>([]);
  const [marked, setMarked] = useState<MarkedMeasurement | null>(null);
  const [view, setView] = useState<View>(needsFoot ? 'toe' : 'all');
  const [dragging, setDragging] = useState<number | null>(null);
  const [saving, setSaving] = useState(false);
  const [imageUrl, setImageUrl] = useState<string | null>(null);
  const svgRef = useRef<SVGSVGElement>(null);
  const grabRef = useRef<{ index: number; dx: number; dy: number } | null>(null);

  useEffect(() => {
    let url: string | null = null;
    let closed = false;
    still.canvas.toBlob((blob) => {
      if (!blob || closed) return;
      url = URL.createObjectURL(blob);
      setImageUrl(url);
    }, 'image/jpeg', 0.92);
    return () => {
      closed = true;
      if (url) URL.revokeObjectURL(url);
    };
  }, [still]);

  const measurement = useMemo(
    () => photoResult(still, agreement, marked, moved, heelUnsure),
    [still, agreement, marked, moved, heelUnsure]
  );

  const commit = (nextMarks: Marks, changed: MovedMark) => {
    const nextMoved = moved.includes(changed) ? moved : [...moved, changed];
    setMarks(nextMarks);
    setMoved(nextMoved);
    setMarked(remeasureStill(still, nextMarks, nextMoved, heelMm !== 0, noWall));
  };

  // What was visible while aiming: the guides, down to a little past the wall.
  const guide = rois.footGuide;
  const full: Box = useMemo(() => {
    const top = Math.max(0, guide.y - guide.height * 0.06);
    const bottom = Math.min(frameHeight, guide.y + guide.height * 1.14);
    return { x: 0, y: top, width: frameWidth, height: bottom - top };
  }, [guide, frameWidth, frameHeight]);
  // Zoomed views are fixed while editing, so the picture never slides under the finger.
  const [zoom, setZoom] = useState<Box | null>(null);
  const toeArea = useMemo(
    () => ({ x: guide.x, y: guide.y, width: guide.width, height: guide.width * 1.1 }),
    [guide]
  );
  const box = view === 'all' ? full : zoom ?? toeArea;

  const openView = (next: View) => {
    setView(next);
    if (next === 'card') setZoom(around(marks.cardCorners, 28, 1.1));
    else if (next === 'toe') setZoom(marks.toe && !needsFoot ? around([marks.toe], 75, 1.1) : toeArea);
    else if (next === 'sides') setZoom({ x: guide.x, y: guide.y, width: guide.width, height: guide.height });
    else setZoom(null);
  };

  const handles: Point[] =
    view === 'card' ? marks.cardCorners
      : view === 'toe' ? (marks.toe ? [marks.toe] : [])
        : view === 'sides' ? (marks.sides ?? (firstSide ? [firstSide] : []))
          : [];

  const toFrame = (event: ReactPointerEvent): { point: Point; perPx: number } | null => {
    const matrix = svgRef.current?.getScreenCTM();
    if (!matrix) return null;
    const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse());
    return { point: { x: point.x - 0.5, y: point.y - 0.5 }, perPx: 1 / matrix.a };
  };

  const moveHandle = (index: number, point: Point): Marks => {
    if (view === 'card') {
      return { ...marks, cardCorners: marks.cardCorners.map((corner, at) => (at === index ? point : corner)) };
    }
    if (view === 'toe') return { ...marks, toe: point };
    const sides = marks.sides;
    if (!sides) return marks;
    return { ...marks, sides: index === 0 ? [point, sides[1]] : [sides[0], point] };
  };

  const onPointerDown = (event: ReactPointerEvent<SVGSVGElement>) => {
    if (view === 'all') return;
    const at = toFrame(event);
    if (!at) return;
    let index = -1;
    let nearest = GRAB_PX * at.perPx;
    handles.forEach((handle, position) => {
      const away = Math.hypot(handle.x - at.point.x, handle.y - at.point.y);
      if (away < nearest) {
        nearest = away;
        index = position;
      }
    });
    if (index >= 0) {
      // The handle keeps its distance from the finger, which then never covers it.
      grabRef.current = { index, dx: handles[index].x - at.point.x, dy: handles[index].y - at.point.y };
      setDragging(index);
      event.currentTarget.setPointerCapture(event.pointerId);
      return;
    }
    if (view === 'toe' && !marks.toe) commit({ ...marks, toe: at.point }, 'toe');
    else if (view === 'sides' && !marks.sides) {
      if (!firstSide) setFirstSide(at.point);
      else commit({ ...marks, sides: [firstSide, at.point] }, 'sides');
    }
  };

  const onPointerMove = (event: ReactPointerEvent<SVGSVGElement>) => {
    const grab = grabRef.current;
    const at = grab && toFrame(event);
    if (!grab || !at) return;
    const point = {
      x: Math.max(0, Math.min(frameWidth - 1, at.point.x + grab.dx)),
      y: Math.max(0, Math.min(frameHeight - 1, at.point.y + grab.dy)),
    };
    if (view === 'sides' && !marks.sides) setFirstSide(point);
    else setMarks(moveHandle(grab.index, point));
  };

  const onPointerUp = () => {
    if (!grabRef.current) return;
    grabRef.current = null;
    setDragging(null);
    if (view === 'sides' && !marks.sides) return;
    if (view !== 'all') commit(marks, view);
  };

  const agreeing = agreement?.members.length ?? 0;
  const byHand = moved.length > 0;
  // Unless the user placed it, the toe point follows the outline.
  const toe = moved.includes('toe') ? marks.toe : (byHand ? marked?.toeEdge : null) ?? marks.toe;
  const wall = marks.cardCorners.length === 4 ? wallEdge(marks.cardCorners) : null;
  const wallAngle = wall ? { x: wall[1].x - wall[0].x, y: wall[1].y - wall[0].y } : null;
  const lineThrough = (point: Point, angle = wallAngle) => {
    if (!angle || Math.abs(angle.x) < 1e-6) return null;
    const slope = angle.y / angle.x;
    return { x1: 0, y1: point.y - slope * point.x + 0.5, x2: frameWidth, y2: point.y + slope * (frameWidth - point.x) + 0.5 };
  };
  const heelLine = marks.heel && lineThrough(marks.heel);
  // The outline runs a little down the leg; what is past the heel line does not count.
  const outline = (byHand ? marked?.foot?.contourPoints : result.foot?.contourPoints)?.map((point) => {
    if (!heelLine) return point;
    const end = heelLine.y1 - 0.5 + ((heelLine.y2 - heelLine.y1) * point.x) / frameWidth;
    return point.y > end ? { x: point.x, y: end } : point;
  });
  const beside = toe && (byHand && marked
    ? toeLineMark(toe, marks.cardCorners, marked.homography, marked.turnRad)
    : toeLineMark(toe, result.card.corners ?? [], result.card.homography, result.line?.turnRad ?? 0));
  const toeLine = toe && lineThrough(toe, beside ? { x: beside.x - toe.x, y: beside.y - toe.y } : wallAngle);
  const unit = box.width / 360;
  const active = dragging !== null ? handles[dragging] : null;
  const loupeLeft = active ? active.x > box.x + box.width / 2 : false;

  const missingFoot = needsFoot && !(marks.toe && marks.sides);
  const message = view === 'card'
    ? 'ลากจุดให้ตรงมุมบัตรทั้ง 4 มุม ถ้าขอบโค้งให้กะจุดที่ขอบสองด้านมาตัดกัน'
    : view === 'toe'
      ? marks.toe ? 'ลากจุดไปที่ปลายนิ้วเท้าที่ยาวที่สุด' : 'ระบบหาเท้าไม่เจอ แตะที่ปลายนิ้วเท้าที่ยาวที่สุด'
      : view === 'sides'
        ? marks.sides ? 'ลากจุดให้ตรงขอบเท้าส่วนที่กว้างที่สุด' : `แตะขอบเท้าส่วนที่กว้างที่สุด ${firstSide ? 'อีกข้าง' : 'ข้างแรก'}`
        : outcome.kind === 'unsure' && !byHand
          ? 'ภาพแต่ละใบได้ขนาดต่างกันมาก แนะนำให้ถ่ายใหม่'
          : missingFoot
            ? 'ยังระบุจุดไม่ครบ'
            : byHand && !measurement
              ? 'จุดที่ระบุยังวัดเป็นเท้าไม่ได้ เช็กมุมบัตรและจุดบนเท้าอีกครั้ง หรือถ่ายใหม่'
              : heelUnsure
                ? heelMm === 0
                  ? 'ไม่เห็นปลายส้นชัด ถ้าส้นเลยเส้นฟ้าออกไป ให้ยืดขาออกเล็กน้อยแล้วถ่ายใหม่'
                  : 'วัดจากปลายส้นที่เห็นในภาพ เช็กว่าเส้นฟ้าอยู่ที่ปลายส้น ถ้าไม่ตรงให้ถ่ายใหม่'
                : 'ถ้าเส้นและกรอบตรงดีแล้ว ใช้ผลนี้ได้เลย ไม่ต้องขยับอะไร';

  const confirm = () => {
    if (!measurement) return;
    setSaving(true);
    // Let the button repaint: storing the picture takes a moment.
    setTimeout(() => {
      onConfirm(measurement, photoCaptureRecord(still, outcome.stills, trigger, marks, marked, moved));
    }, 30);
  };

  const editButton = 'flex-1 rounded-xl bg-white/10 border border-white/15 px-3 py-3 text-sm font-semibold text-white active:scale-95';
  return (
    <div className="flex flex-col gap-4">
      <div className="text-center">
        <h2 className="text-lg font-bold text-white">ตรวจภาพก่อนใช้ผล</h2>
        <p className="mt-1 text-sm text-white/70 leading-relaxed" role="status" aria-live="polite">{message}</p>
      </div>

      <div className="relative w-full overflow-hidden rounded-2xl border border-white/10 bg-black">
        <svg
          ref={svgRef}
          viewBox={viewBox(box)}
          className="block w-full select-none"
          style={{ aspectRatio: `${box.width} / ${box.height}`, touchAction: view === 'all' ? 'auto' : 'none' }}
          role="img"
          aria-label="ภาพที่ถ่าย พร้อมกรอบบัตร ปลายส้น และปลายนิ้วเท้า"
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onPointerUp={onPointerUp}
          onPointerCancel={onPointerUp}
        >
          {imageUrl && <image href={imageUrl} x={0} y={0} width={frameWidth} height={frameHeight} />}
          {view !== 'card' && outline && outline.length > 2 && (
            <polygon points={pathOf(outline)} fill="rgba(129,140,248,0.12)" stroke="#a5b4fc" strokeWidth={1.5 * unit} />
          )}
          {heelLine && view !== 'card' && <line {...heelLine} stroke="#38bdf8" strokeWidth={2 * unit} />}
          {toeLine && view !== 'card' && <line {...toeLine} stroke="#ef4444" strokeWidth={2 * unit} />}
          <polygon points={pathOf(marks.cardCorners)} fill="none" stroke="#34d399" strokeWidth={1.5 * unit} />
          {handles.map((handle, index) => (
            <g key={index} transform={`translate(${handle.x + 0.5} ${handle.y + 0.5}) scale(${unit})`}>
              <circle r={13} fill="rgba(0,0,0,0.25)" stroke="white" strokeWidth={2} />
              <path d="M-5 0H5M0 -5V5" stroke={view === 'card' ? '#34d399' : '#ef4444'} strokeWidth={1.5} />
            </g>
          ))}
        </svg>
        {active && imageUrl && (
          <svg
            viewBox={viewBox({ x: active.x - 17.5, y: active.y - 17.5, width: 36, height: 36 })}
            className={`pointer-events-none absolute top-2 h-32 w-32 rounded-full border-2 border-white bg-black ${loupeLeft ? 'left-2' : 'right-2'}`}
            aria-hidden="true"
          >
            <image href={imageUrl} x={0} y={0} width={frameWidth} height={frameHeight} />
            {view === 'card' && <polygon points={pathOf(marks.cardCorners)} fill="none" stroke="#34d399" strokeWidth={0.4} />}
            <path
              d={`M${active.x - 4.5} ${active.y + 0.5}h10M${active.x + 0.5} ${active.y - 4.5}v10`}
              stroke="#ef4444"
              strokeWidth={0.5}
            />
          </svg>
        )}
      </div>

      {view !== 'all' ? (
        <button
          onClick={() => openView(needsFoot && view === 'toe' && marks.toe && !marks.sides ? 'sides' : 'all')}
          disabled={(view === 'toe' && !marks.toe) || (view === 'sides' && !marks.sides)}
          className="w-full rounded-2xl bg-indigo-500 py-4 text-base font-bold text-white active:scale-[0.98] disabled:opacity-40"
        >
          {needsFoot && view === 'toe' && !marks.sides ? 'ต่อไป' : 'เสร็จแล้ว ดูทั้งภาพ'}
        </button>
      ) : (
        <>
          {/* A wrong card outline is too small to notice in the whole picture. */}
          {imageUrl && marks.cardCorners.length === 4 && (
            <button
              onClick={() => openView('card')}
              className="overflow-hidden rounded-2xl border border-emerald-400/40 bg-black text-left"
            >
              <svg
                viewBox={viewBox(around(marks.cardCorners, 14, 1.6))}
                className="block w-full"
                style={{ aspectRatio: 1.6 }}
                role="img"
                aria-label="ภาพขยายบัตรพร้อมกรอบ"
              >
                <image href={imageUrl} x={0} y={0} width={frameWidth} height={frameHeight} />
                <polygon
                  points={pathOf(marks.cardCorners)}
                  fill="none"
                  stroke="#34d399"
                  strokeWidth={2}
                  vectorEffect="non-scaling-stroke"
                />
              </svg>
              <span className="block px-3 py-2.5 text-sm font-semibold text-emerald-100">
                ระบบจัดกรอบให้แล้ว ถ้ากรอบหลุดจากบัตรชัดเจน ให้ถ่ายใหม่
              </span>
            </button>
          )}
          <div className="flex gap-2">
            <button onClick={() => openView('card')} className={editButton}>แก้กรอบบัตร</button>
            <button onClick={() => openView('toe')} className={editButton}>แก้ปลายนิ้ว</button>
            {needsFoot && <button onClick={() => openView('sides')} className={editButton}>แก้ความกว้าง</button>}
          </div>
          {measurement && (
            <div className="rounded-2xl border border-emerald-400/40 bg-emerald-500/15 p-4 text-center">
              <div className="font-mono text-2xl font-bold text-white">
                {measurement.footLengthCm} × {measurement.footWidthCm} ซม.
              </div>
              <div className="mt-1 text-xs text-white/60">
                {byHand
                  ? 'ระบุจุดเอง ผลเป็นค่าประมาณ ถ่ายใหม่จะแม่นกว่า'
                  : `ตรงกัน ${agreeing} จาก ${outcome.stills.length} ภาพ${
                      agreeing * 2 < outcome.stills.length ? ' ถ่ายใหม่ให้นิ่งกว่านี้จะแม่นกว่า' : ''
                    }`}
              </div>
            </div>
          )}
          <div className="flex gap-2">
            <button
              onClick={onRetake}
              className={`flex-1 rounded-2xl py-4 text-base font-bold active:scale-[0.98] ${
                measurement ? 'border border-white/15 bg-white/5 text-white/80' : 'bg-white text-gray-900'
              }`}
            >
              ถ่ายใหม่
            </button>
            {measurement && (
              <button
                onClick={confirm}
                disabled={saving}
                className="flex-1 rounded-2xl bg-emerald-500 py-4 text-base font-bold text-white active:scale-[0.98] disabled:opacity-60"
              >
                {saving ? 'กำลังบันทึก…' : 'ตรงแล้ว ใช้ผลนี้'}
              </button>
            )}
          </div>
        </>
      )}
    </div>
  );
}
