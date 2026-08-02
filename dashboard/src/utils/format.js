export function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function formatCoordinate(value, fallback = "Unavailable") {
  return value != null ? value.toFixed(5) : fallback;
}

export function formatCoordinatePair(lat, lon) {
  if (lat == null || lon == null) return null;
  return `${lat.toFixed(5)}, ${lon.toFixed(5)}`;
}

export function formatCapturedAt(raw) {
  if (!raw) return null;
  const m = String(raw).match(/(\d{4})\D(\d{2})\D(\d{2})\D(\d{2})\D(\d{2})\D(\d{2})/);
  if (!m) return null;
  const [, year, month, day, hour, minute, second] = m;
  return `${day}/${month}/${year} ${hour}:${minute}:${second}`;
}
