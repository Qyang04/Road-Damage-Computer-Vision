import { singularize } from "./singularize";
import { sortByPriority } from "./priority";

export function buildDamageLabels(orderedDamages) {
  const counters = new Map();
  const labels = new Map();
  for (const d of orderedDamages) {
    const n = (counters.get(d.cls) ?? 0) + 1;
    counters.set(d.cls, n);
    labels.set(d.id, `${singularize(d.cls)} #${String(n).padStart(2, "0")}`);
  }
  return labels;
}

export function buildDamageLabelsAcrossJobs(detections) {
  const byJob = new Map();
  for (const d of detections) {
    if (!byJob.has(d.jobId)) byJob.set(d.jobId, []);
    byJob.get(d.jobId).push(d);
  }
  const labels = new Map();
  for (const group of byJob.values()) {
    const sorted = sortByPriority(group);
    for (const [id, label] of buildDamageLabels(sorted)) labels.set(id, label);
  }
  return labels;
}
