const SEV_DOT = { HIGH: "bg-red-500", MEDIUM: "bg-amber-400", LOW: "bg-green-500" };
const SEV_TXT = { HIGH: "text-red-600", MEDIUM: "text-amber-600", LOW: "text-green-600" };

export default function DamageTable({ detections, selectedId, onSelect }) {
  const sorted = [...detections].sort((a, b) => b.score - a.score);

  if (sorted.length === 0) {
    return (
      <div className="flex flex-col items-center justify-center h-40 text-gray-400 text-sm gap-1">
        <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden="true">
          <circle cx="11" cy="11" r="8"/><path d="m21 21-4.35-4.35"/>
        </svg>
        No detections match this filter
      </div>
    );
  }

  return (
    <div>
      {sorted.map(d => (
        <div
          key={d.id}
          onClick={() => onSelect(selectedId === d.id ? null : d.id)}
          className={`grid gap-2 px-4 py-3 border-b border-gray-100 cursor-pointer transition-colors ${
            selectedId === d.id ? "bg-blue-50" : "hover:bg-gray-50"
          }`}
          style={{ gridTemplateColumns: "10px 1fr auto" }}
        >
          <span className={`w-2 h-2 rounded-full mt-1.5 shrink-0 ${SEV_DOT[d.sev]}`}></span>

          <div className="min-w-0">
            <p className="text-[13px] font-medium text-gray-900 truncate">{d.cls}</p>
            <p className="text-[11px] text-gray-400 mt-0.5">
              {d.lat.toFixed(5)}, {d.lon.toFixed(5)} · {(d.conf * 100).toFixed(0)}% conf
            </p>
          </div>

          <div className="text-right shrink-0">
            <p className={`text-[13px] font-semibold ${SEV_TXT[d.sev]}`}>{d.score.toFixed(2)}</p>
            <p className="text-[10px] text-gray-400 mt-0.5">{d.sev}</p>
          </div>
        </div>
      ))}
    </div>
  );
}