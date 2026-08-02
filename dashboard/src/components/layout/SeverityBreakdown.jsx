import { SEVERITY_FILL_CLASS, SEVERITY_TEXT_CLASS } from "../../utils/severity";

const ROWS = [
  { key: "HIGH", label: "High" },
  { key: "MEDIUM", label: "Medium" },
  { key: "LOW", label: "Low" },
];

export default function SeverityBreakdown({ counts }) {
  const pct = (n) => (counts.total ? ((n / counts.total) * 100).toFixed(0) : 0);

  return (
    <div className="px-4 py-3 border-t border-gray-200 bg-gray-50 shrink-0">
      <p className="text-[10px] font-semibold text-gray-400 uppercase tracking-wider mb-2">Severity breakdown</p>
      {ROWS.map(({ key, label }) => (
        <div key={key} className="flex items-center gap-2 mb-1.5 last:mb-0 text-xs">
          <span className={`w-12 font-medium ${SEVERITY_TEXT_CLASS[key]}`}>{label}</span>
          <div className="flex-1 h-1.5 bg-gray-200 rounded-full overflow-hidden">
            <div
              className={`h-full rounded-full ${SEVERITY_FILL_CLASS[key]} transition-all duration-500`}
              style={{ width: `${pct(counts[key])}%` }}
            ></div>
          </div>
          <span className="w-8 text-right text-gray-500 font-medium">{pct(counts[key])}%</span>
        </div>
      ))}
    </div>
  );
}
