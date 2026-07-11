const SEV_BADGE = {
  HIGH:   "bg-red-50 text-red-700 border-red-200",
  MEDIUM: "bg-amber-50 text-amber-700 border-amber-200",
  LOW:    "bg-green-50 text-green-700 border-green-200",
};

export default function PriorityQueue({ detections, selectedId, onSelect }) {
  const top20 = [...detections].sort((a, b) => b.score - a.score).slice(0, 20);

  return (
    <div>
      <p className="px-4 py-2 text-[10px] font-semibold text-gray-400 uppercase tracking-wider sticky top-0 bg-white border-b border-gray-100 z-10">
        Top repairs by severity score
      </p>

      {top20.map((d, i) => (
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
            <p className="text-[13px] font-medium text-gray-900 truncate">{d.cls}</p>
            <p className="text-[11px] text-gray-400 mt-0.5">
              Mask {d.maskArea.toLocaleString()} px · score {d.score.toFixed(2)}
            </p>
          </div>

          {/* Badge */}
          <span className={`text-[10px] font-semibold px-2 py-0.5 rounded border shrink-0 ${SEV_BADGE[d.sev]}`}>
            {d.sev}
          </span>
        </div>
      ))}
    </div>
  );
}