import { SEVERITY_BADGE_CLASS } from "../../utils/severity";

const FILTERS = [
  { key: "ALL", label: "All" },
  { key: "HIGH", label: "High" },
  { key: "MEDIUM", label: "Medium" },
  { key: "LOW", label: "Low" },
];

const BASE_CHIP = "px-3 py-1 rounded-full text-xs font-medium border cursor-pointer select-none transition-all";
const INACTIVE_CHIP = "border-gray-200 text-gray-500 hover:border-gray-300 bg-white";
const ACTIVE_ALL_CHIP = "bg-blue-50 text-blue-700 border-blue-200";

function chipClass(key, activeFilter) {
  if (activeFilter !== key) return `${BASE_CHIP} ${INACTIVE_CHIP}`;
  return `${BASE_CHIP} ${SEVERITY_BADGE_CLASS[key] ?? ACTIVE_ALL_CHIP}`;
}

export default function SeverityFilterChips({ filter, onChange }) {
  return (
    <div className="flex gap-1.5 px-3 py-2.5 bg-gray-50 border-b border-gray-200 flex-wrap shrink-0">
      {FILTERS.map(f => (
        <span key={f.key} className={chipClass(f.key, filter)} onClick={() => onChange(f.key)}>
          {f.label}
        </span>
      ))}
    </div>
  );
}
