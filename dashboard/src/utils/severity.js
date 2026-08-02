import { SEV_RANK } from "./priority";

export const SEVERITY_BADGE_CLASS = {
  HIGH: "bg-red-50 text-red-700 border-red-200",
  MEDIUM: "bg-amber-50 text-amber-700 border-amber-200",
  LOW: "bg-green-50 text-green-700 border-green-200",
};

export const SEVERITY_PILL_CLASS = { HIGH: "bg-red-500", MEDIUM: "bg-amber-500", LOW: "bg-green-500" };

export const SEVERITY_FILL_CLASS = { HIGH: "bg-red-500", MEDIUM: "bg-amber-400", LOW: "bg-green-500" };

export const SEVERITY_TEXT_CLASS = { HIGH: "text-red-600", MEDIUM: "text-amber-600", LOW: "text-green-600" };

export const SEVERITY_PIN_HEX = { HIGH: "#dc2626", MEDIUM: "#f59e0b", LOW: "#16a34a" };

export function highestSeverityOf(detections) {
  if (!detections.length) return null;
  return detections.reduce(
    (best, d) => ((SEV_RANK[d.sev] ?? 0) > (SEV_RANK[best] ?? 0) ? d.sev : best),
    detections[0].sev
  );
}
