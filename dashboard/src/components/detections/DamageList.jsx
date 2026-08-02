import { instanceColorHex } from "../../utils/instanceColor";
import { SEVERITY_TEXT_CLASS } from "../../utils/severity";

export default function DamageList({ damages, damageLabels, activeId, onSelect }) {
  return (
    <div className="sm:w-[38%] sm:min-w-[150px] sm:max-w-[210px] shrink-0 sm:border-r border-gray-100">
      <div className="px-4 sm:px-5 pt-2 pb-1 flex items-center justify-between">
        <span className="text-[10px] font-semibold tracking-wider uppercase text-gray-400">Detected damages</span>
        <span className="text-[10px] font-medium text-gray-400">{damages.length}</span>
      </div>
      <div className="max-h-28 overflow-y-auto">
        {damages.map((d) => (
          <div
            key={d.id}
            onClick={() => onSelect(d.id)}
            className={`grid items-center gap-2 px-4 sm:px-5 py-1.5 cursor-pointer transition-colors ${
              d.id === activeId ? "bg-blue-50" : "hover:bg-gray-50"
            }`}
            style={{ gridTemplateColumns: "8px 1fr auto" }}
          >
            <span
              className="w-2 h-2 rounded-full shrink-0"
              style={{ backgroundColor: instanceColorHex(d.id) }}
            ></span>
            <p className="text-[12px] font-medium text-gray-900 truncate min-w-0">{damageLabels.get(d.id) ?? d.cls}</p>
            <span className={`text-[12px] font-semibold shrink-0 ${SEVERITY_TEXT_CLASS[d.sev] ?? "text-gray-500"}`}>
              {d.score.toFixed(2)}
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}
