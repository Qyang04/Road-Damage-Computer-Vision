import { singularize } from "../../utils/singularize";
import { SEVERITY_TEXT_CLASS } from "../../utils/severity";
import SummaryTile from "./SummaryTile";

export default function DetectionDetailsPanel({ active }) {
  if (!active) {
    return (
      <div className="flex-1 min-w-0 border-t sm:border-t-0 border-gray-100">
        <div className="h-full flex flex-col items-center justify-center gap-1.5 px-6 py-4 text-center">
          <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" className="text-gray-300" aria-hidden="true">
            <path d="M4 4l7.07 17 2.51-7.39L21 11.07z" />
          </svg>
          <p className="text-[12px] sm:text-[13px] font-semibold text-gray-600">No detection selected</p>
          <p className="text-[11px] sm:text-[12px] text-gray-400 max-w-[220px]">
            Select a detected damage from the list on the left to view its details.
          </p>
        </div>
      </div>
    );
  }

  return (
    <div className="flex-1 min-w-0 border-t sm:border-t-0 border-gray-100">
      <div className="px-4 sm:px-5 py-2.5">
        <div className="flex items-center gap-1.5 mb-1.5 text-gray-400">
          <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
            <path d="M12.59 2.59 20 10l-8.59 8.59a2 2 0 0 1-2.82 0L3 13V5a2 2 0 0 1 2-2h7.59Z" />
            <circle cx="7.5" cy="7.5" r="1" fill="currentColor" stroke="none" />
          </svg>
          <span className="text-[10px] font-semibold tracking-wider uppercase whitespace-nowrap">Detection details</span>
        </div>

        <div className="space-y-1 pb-1 border-b border-gray-100">
          <div className="flex justify-between gap-3 text-[11px] sm:text-[12px]">
            <span className="text-gray-400">Damage type</span>
            <span className="text-gray-800 font-medium text-right">{singularize(active.cls)}</span>
          </div>
          <div className="flex justify-between gap-3 text-[11px] sm:text-[12px]">
            <span className="text-gray-400">Severity</span>
            <span className={`font-medium text-right ${SEVERITY_TEXT_CLASS[active.sev] ?? "text-gray-800"}`}>
              {active.sev}
            </span>
          </div>
        </div>

        <div className="grid grid-cols-2 gap-2 mt-1.5">
          <SummaryTile label="Confidence score" value={`${(active.conf * 100).toFixed(0)}%`} />
          <SummaryTile label="Mask area" value={`${active.maskArea.toLocaleString()} px²`} />
        </div>
      </div>
    </div>
  );
}
