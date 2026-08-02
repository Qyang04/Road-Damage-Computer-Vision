export const SEV_RANK = { HIGH: 3, MEDIUM: 2, LOW: 1 };

function parseCapturedAtMs(capturedAt) {
  if (!capturedAt) return -Infinity;
  const m = String(capturedAt).match(/^(\d{4}):(\d{2}):(\d{2})[ T](\d{2}):(\d{2}):(\d{2})/);
  if (!m) return -Infinity;
  const [, y, mo, d, h, mi, se] = m;
  const ms = new Date(`${y}-${mo}-${d}T${h}:${mi}:${se}`).getTime();
  return Number.isNaN(ms) ? -Infinity : ms;
}

export function comparePriority(a, b) {
  if (b.score !== a.score) return b.score - a.score;
  const sevDiff = (SEV_RANK[b.sev] ?? 0) - (SEV_RANK[a.sev] ?? 0);
  if (sevDiff !== 0) return sevDiff;
  if (b.conf !== a.conf) return b.conf - a.conf;
  return parseCapturedAtMs(b.capturedAt) - parseCapturedAtMs(a.capturedAt);
}

export function sortByPriority(detections) {
  return [...detections].sort(comparePriority);
}

export function highestPriority(detections) {
  if (!detections.length) return null;
  return sortByPriority(detections)[0];
}
