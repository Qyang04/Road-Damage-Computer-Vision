import { useEffect, useState } from "react";
import { buildDamageLabels } from "../../utils/damageLabels";
import { sortByPriority } from "../../utils/priority";
import { highestSeverityOf, SEVERITY_PILL_CLASS } from "../../utils/severity";
import { formatCapturedAt, formatCoordinate } from "../../utils/format";
import CloseButton from "../common/CloseButton";
import SummaryTile from "./SummaryTile";
import DamageList from "./DamageList";
import DetectionDetailsPanel from "./DetectionDetailsPanel";
import AnnotatedImageOverlay from "./AnnotatedImageOverlay";
import ImageLightbox from "./ImageLightbox";

export default function DetectionModal({ detections, imageSrc, initialActiveId = null, onSelect, onClose }) {
  const [dims, setDims] = useState(null);
  const [lightboxOpen, setLightboxOpen] = useState(false);
  const [activeId, setActiveId] = useState(initialActiveId);

  useEffect(() => {
    setDims(null);
    setLightboxOpen(false);
    if (!imageSrc) return;
    const img = new Image();
    img.onload = () => setDims({ width: img.naturalWidth, height: img.naturalHeight });
    img.src = imageSrc;
  }, [imageSrc]);

  if (!detections || detections.length === 0) return null;

  const sortedDamages = sortByPriority(detections);
  const damageLabels = buildDamageLabels(sortedDamages);
  const active = detections.find((d) => d.id === activeId) ?? null;

  const totalCount = detections.length;
  const potholeCount = detections.filter((d) => /pothole/i.test(d.cls)).length;
  const crackCount = detections.filter((d) => /crack/i.test(d.cls)).length;
  const highestSev = highestSeverityOf(detections);


  const imageCapturedAtFormatted = formatCapturedAt(detections[0]?.capturedAt);
  const imageLat = detections[0]?.lat ?? null;
  const imageLon = detections[0]?.lon ?? null;
  const headerPillClass = active ? SEVERITY_PILL_CLASS[active.sev] : SEVERITY_PILL_CLASS[highestSev] ?? "bg-gray-400";

  
  const selectDamage = (id) => {
    const nextId = id === activeId ? null : id;
    setActiveId(nextId);
    if (onSelect && nextId != null) onSelect(nextId);
  };

  const MIN_MODAL_W = 320;
  const MAX_MODAL_W = 640;
  const MAX_IMG_H = 380;
  let modalWidth = 480;
  let imgHeight = 280;
  if (dims) {
    const ratio = dims.width / dims.height;
    let w = MAX_MODAL_W;
    let h = w / ratio;
    if (h > MAX_IMG_H) {
      h = MAX_IMG_H;
      w = h * ratio;
    }
    if (w < MIN_MODAL_W) {
      w = MIN_MODAL_W;
      h = w / ratio;
    }
    modalWidth = w;
    imgHeight = Math.min(h, MAX_IMG_H);
  }

  return (
    <div className="fixed inset-0 z-[2500] bg-black/50 flex items-center justify-center p-4" onClick={onClose}>
      <div
        className="w-full max-w-[94vw] bg-white rounded-2xl shadow-2xl overflow-hidden max-h-[90vh] flex flex-col"
        style={{ width: modalWidth }}
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header — priority score for the active damage, or an image-wide summary when none is selected */}
        <div className="relative bg-gray-700 text-white px-4 sm:px-5 py-2.5 overflow-hidden shrink-0">
          <div className={`absolute inset-y-0 left-0 w-1.5 ${headerPillClass}`} />
          <div className="flex items-center justify-between">
            <p className="text-[10px] leading-none font-semibold tracking-widest text-gray-300/70 uppercase">
              {active ? "Priority score" : "Detection results"}
            </p>
            <CloseButton onClick={onClose} />
          </div>
          <div className="flex items-center justify-between gap-4 mt-1">
            <span className="text-[18px] sm:text-[19px] font-bold leading-none tracking-tight">
              {active ? active.score.toFixed(2) : `${totalCount} detection${totalCount === 1 ? "" : "s"}`}
            </span>
            <span className={`text-[11px] font-bold text-white px-3 py-1 rounded-full shrink-0 ${headerPillClass}`}>
              {active ? active.sev : highestSev}
            </span>
          </div>
        </div>

        <div className="overflow-y-auto">
          <div
            className="relative bg-gray-100 flex items-center justify-center overflow-hidden shrink-0"
            style={{ height: imgHeight }}
          >

            {!imageSrc && (
              <p className="text-gray-500 text-xs px-6 text-center">
                No annotated frame preview was kept for this detection.
              </p>
            )}
            {imageSrc && !dims && (
              <p className="text-gray-500 text-xs">Loading image…</p>
            )}
            <AnnotatedImageOverlay
              imageSrc={imageSrc}
              dims={dims}
              detections={detections}
              active={active}
              onSelectDamage={selectDamage}
              className="w-full h-full"
            />

            {imageSrc && dims && (
              <button
                type="button"
                onClick={() => setLightboxOpen(true)}
                className="absolute bottom-2 right-2 px-2.5 py-1 rounded-md text-[11px] font-medium bg-gray-700/90 text-white hover:bg-gray-600 transition-colors shadow-sm"
              >
                View full image
              </button>
            )}
          </div>

          <div className="px-4 sm:px-5 py-2.5 border-b border-gray-100">
            <div className="flex items-center gap-1.5 mb-1.5 text-gray-400">
              <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <rect x="3" y="3" width="18" height="18" rx="2" />
                <circle cx="9" cy="9" r="1.5" />
                <path d="m21 15-5-5L5 21" />
              </svg>
              <span className="text-[10px] font-semibold tracking-wider uppercase">Image information</span>
            </div>

            <div className="space-y-1">
              <div className="flex justify-between gap-3 text-[11px] sm:text-[12px]">
                <span className="text-gray-400">Capture date &amp; time</span>
                <span className="text-gray-800 font-medium text-right">
                  {imageCapturedAtFormatted ?? "Unavailable"}
                </span>
              </div>
              <div className="flex justify-between gap-3 text-[11px] sm:text-[12px]">
                <span className="text-gray-400">Latitude</span>
                <span className="text-gray-800 font-medium text-right">
                  {formatCoordinate(imageLat)}
                </span>
              </div>
              <div className="flex justify-between gap-3 text-[11px] sm:text-[12px]">
                <span className="text-gray-400">Longitude</span>
                <span className="text-gray-800 font-medium text-right">
                  {formatCoordinate(imageLon)}
                </span>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-2 mt-2">
              <SummaryTile label="Pothole" value={potholeCount} />
              <SummaryTile label="Crack" value={crackCount} />
            </div>
          </div>

          <div className="flex flex-col sm:flex-row sm:min-h-[7rem]">
            <DamageList
              damages={sortedDamages}
              damageLabels={damageLabels}
              activeId={activeId}
              onSelect={selectDamage}
            />
            <DetectionDetailsPanel active={active} />
          </div>
        </div>
      </div>

      {lightboxOpen && dims && (
        <ImageLightbox
          dims={dims}
          imageSrc={imageSrc}
          detections={detections}
          active={active}
          onSelectDamage={selectDamage}
          onClose={() => setLightboxOpen(false)}
        />
      )}
    </div>
  );
}
