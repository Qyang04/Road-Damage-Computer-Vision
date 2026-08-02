import { buildDamageLabelsAcrossJobs } from "../../utils/damageLabels";
import { sortByPriority } from "../../utils/priority";
import { formatCoordinatePair } from "../../utils/format";
import { SeverityBadge } from "../common/SeverityBadge";

function locationLabel(d) {
  return formatCoordinatePair(d.lat, d.lon) ?? "Location unavailable";
}

export default function PriorityQueue({ detections, selectedId, onSelect }) {
  const ranked = sortByPriority(detections);
  const damageLabels = buildDamageLabelsAcrossJobs(detections);

  return (
    <div>
      <p className="px-4 py-2 text-[10px] font-semibold text-gray-400 uppercase tracking-wider sticky top-0 bg-white border-b border-gray-100 z-10">
        All detections by priority score
      </p>

      {ranked.map((d, i) => (
        <div
          key={d.id}
          onClick={() => onSelect(selectedId === d.id ? null : d.id)}
          className={`flex items-start gap-3 px-4 py-3 border-b border-gray-100 cursor-pointer transition-colors ${
            selectedId === d.id ? "bg-blue-50" : "hover:bg-gray-50"
          }`}
        >
          {/* Rank */}
          <span className="text-[11px] font-semibold text-gray-300 w-5 shrink-0 pt-0.5">
            #{i + 1}
          </span>

          {/* Info */}
          <div className="flex-1 min-w-0">
            <p className="text-[13px] font-medium text-gray-900 truncate">{locationLabel(d)}</p>
            <p className="text-[11px] text-gray-400 mt-0.5 truncate">{damageLabels.get(d.id) ?? d.cls}</p>
          </div>

          {/* Score + badge */}
          <div className="flex items-center gap-2 shrink-0">
            <span className="text-[11px] font-semibold text-gray-500">{d.score.toFixed(2)}</span>
            <SeverityBadge severity={d.sev} />
          </div>
        </div>
      ))}
    </div>
  );
}
