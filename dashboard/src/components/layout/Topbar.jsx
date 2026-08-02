import { UploadIcon } from "../common/icons";
import { SeverityDot } from "../common/SeverityBadge";

const SEVERITY_COUNTERS = [
  { key: "HIGH", label: "High" },
  { key: "MEDIUM", label: "Medium" },
  { key: "LOW", label: "Low" },
];

export default function Topbar({ counts, onUploadClick }) {
  return (
    <header className="flex items-center justify-between px-5 bg-gray-700 border-b border-gray-800 shadow-sm z-10 shrink-0" style={{ height: "52px" }}>
      <div className="flex items-center gap-3">
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#ffffff" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <path d="M7 3 4 21" />
          <path d="M17 3l3 18" />
          <path d="M12 3v3" />
          <path d="M12 10.5v3" />
          <path d="M12 17v3" />
        </svg>
        <span className="text-[15px] font-semibold text-white tracking-tight">Road Damage Detection System</span>
      </div>
      <div className="flex items-center gap-2">
        <button
          type="button"
          onClick={onUploadClick}
          className="mr-4 flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-semibold text-white bg-blue-600 hover:bg-blue-500 transition-colors shadow-sm"
        >
          <UploadIcon size={13} strokeWidth={2} />
          Upload Image
        </button>
        {SEVERITY_COUNTERS.map(({ key, label }) => (
          <div key={label} className="flex items-center gap-1.5 px-3 py-1 rounded-full bg-white/10 border border-white/10 text-xs text-gray-300">
            <SeverityDot severity={key} />
            <strong className="font-semibold text-white">{counts[key]}</strong>&nbsp;{label}
          </div>
        ))}
        <div className="flex items-center gap-1.5 px-3 py-1 rounded-full bg-white/10 border border-white/10 text-xs text-gray-300">
          <strong className="font-semibold text-white">{counts.total}</strong>&nbsp;Detections
        </div>
      </div>
    </header>
  );
}
