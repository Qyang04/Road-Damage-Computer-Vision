import { buildDamageLabels } from "../../utils/damageLabels";
import { sortByPriority } from "../../utils/priority";
import { highestSeverityOf, SEVERITY_TEXT_CLASS } from "../../utils/severity";
import { formatCoordinatePair } from "../../utils/format";
import { SeverityBadge, SeverityDot } from "../common/SeverityBadge";

function imageLocation(detections) {
  const withCoords = detections.find((d) => d.lat != null && d.lon != null);
  return withCoords ? formatCoordinatePair(withCoords.lat, withCoords.lon) : null;
}

function ChevronIcon({ expanded }) {
  return (
    <svg
      width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5"
      strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"
      className={`transition-transform shrink-0 ${expanded ? "rotate-90" : ""}`}
    >
      <path d="M9 18l6-6-6-6" />
    </svg>
  );
}

function ImagePlaceholderIcon() {
  return (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <rect x="3" y="5" width="18" height="14" rx="2" />
      <circle cx="9" cy="10" r="1.5" />
      <path d="m5 17 4.5-4.5a2 2 0 0 1 2.8 0L15 15.5" />
      <path d="m14 14 1.5-1.5a2 2 0 0 1 2.8 0L21 15" />
    </svg>
  );
}

export default function UploadedImagesPanel({ images, selectedId, onSelect, expandedJobIds, onToggleExpand, emptyMessage }) {
  if (images.length === 0) {
    return (
      <div className="flex flex-col items-center justify-center h-40 text-gray-400 text-sm gap-1 px-6 text-center">
        <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden="true">
          <circle cx="11" cy="11" r="8" /><path d="m21 21-4.35-4.35" />
        </svg>
        {emptyMessage || "No detections match this filter"}
      </div>
    );
  }

  return (
    <div>
      {images.map((img, index) => {
        const expanded = expandedJobIds.has(img.jobId);
        const highest = highestSeverityOf(img.detections);
        const sorted = sortByPriority(img.detections);
        const damageLabels = buildDamageLabels(sorted);
        const label = img.filename || `Upload ${index + 1}`;
        const location = imageLocation(img.detections);

        return (
          <div key={img.jobId} className="border-b border-gray-100">
            <button
              type="button"
              onClick={() => onToggleExpand(img.jobId)}
              className="w-full flex items-center gap-2.5 px-4 py-3 hover:bg-gray-50 transition-colors text-left"
            >
              <span className="text-gray-400"><ChevronIcon expanded={expanded} /></span>

              {img.thumbnail ? (
                <img src={img.thumbnail} alt="" className="w-9 h-9 rounded-md object-cover border border-gray-200 shrink-0" />
              ) : (
                <div className="w-9 h-9 rounded-md bg-gray-100 border border-gray-200 flex items-center justify-center text-gray-400 shrink-0">
                  <ImagePlaceholderIcon />
                </div>
              )}

              <div className="min-w-0 flex-1">
                <p className="text-[13px] font-medium text-gray-900 truncate" title={label}>
                  {location || "Location unavailable"}
                </p>
                <p className="text-[11px] text-gray-400">
                  {img.detections.length} detection{img.detections.length === 1 ? "" : "s"}
                </p>
              </div>

              {highest && <SeverityBadge severity={highest} className="shrink-0" />}
            </button>

            <div
              className="grid transition-[grid-template-rows] duration-300 ease-in-out"
              style={{ gridTemplateRows: expanded ? "1fr" : "0fr" }}
            >
              <div className="overflow-hidden">
                <div className="pb-1.5">
                  {sorted.map((d) => (
                    <div
                      key={d.id}
                      onClick={() => onSelect(selectedId === d.id ? null : d.id)}
                      className={`grid gap-2 pl-11 pr-4 py-2 cursor-pointer transition-colors ${
                        selectedId === d.id ? "bg-blue-50" : "hover:bg-gray-50"
                      }`}
                      style={{ gridTemplateColumns: "10px 1fr auto" }}
                    >
                      <SeverityDot severity={d.sev} className="mt-1 shrink-0" />
                      <div className="min-w-0">
                        <p className="text-[12.5px] font-medium text-gray-900 truncate">{damageLabels.get(d.id) ?? d.cls}</p>
                        <p className="text-[10.5px] text-gray-400 mt-0.5">
                          {(d.conf * 100).toFixed(0)}% confidence
                        </p>
                      </div>
                      <div className="text-right shrink-0">
                        <p className={`text-[12.5px] font-semibold ${SEVERITY_TEXT_CLASS[d.sev]}`}>{d.score.toFixed(2)}</p>
                        <p className="text-[9.5px] text-gray-400 mt-0.5">{d.sev}</p>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>
        );
      })}
    </div>
  );
}
