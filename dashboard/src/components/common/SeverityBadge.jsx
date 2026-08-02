import { SEVERITY_BADGE_CLASS, SEVERITY_FILL_CLASS } from "../../utils/severity";

export function SeverityBadge({ severity, className = "" }) {
  return (
    <span className={`text-[10px] font-semibold px-2 py-0.5 rounded border ${SEVERITY_BADGE_CLASS[severity]} ${className}`}>
      {severity}
    </span>
  );
}

export function SeverityDot({ severity, className = "" }) {
  return <span className={`w-2 h-2 rounded-full ${SEVERITY_FILL_CLASS[severity]} ${className}`}></span>;
}
