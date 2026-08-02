export function toDetection(feature, jobId) {
  return {
    id: feature.properties.id,
    jobId,
    cls: feature.properties.class_name,
    sev: feature.properties.severity.label,
    score: feature.properties.severity.score,
    conf: feature.properties.confidence,
    maskArea: feature.properties.mask_area,
    bbox: feature.properties.bbox,
    maskPolygon: feature.properties.mask_polygon ?? [],
    capturedAt: feature.properties.captured_at ?? null,
    lat: feature.geometry ? feature.geometry.coordinates[1] : null,
    lon: feature.geometry ? feature.geometry.coordinates[0] : null,
    locationAvailable: feature.geometry != null,
  };
}
