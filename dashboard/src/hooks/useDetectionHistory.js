import { useEffect, useState } from "react";
import { getJobHistory } from "../services/api";
import { toDetection } from "../utils/detectionMapper";

export function useDetectionHistory({ onLoaded } = {}) {
  const [uploadedImages, setUploadedImages] = useState([]); 
  const [historyLoaded, setHistoryLoaded] = useState(false);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const history = await getJobHistory();
        if (cancelled) return;
        setUploadedImages(history.map(h => ({ jobId: h.job_id, filename: h.filename, geojson: h.geojson })));
        const restored = history.flatMap(h => (h.geojson?.features ?? []).map(f => toDetection(f, h.job_id)));
        onLoaded?.(restored);
      } catch (err) {
        console.error('Failed to restore detection history:', err);
      } finally {
        if (!cancelled) setHistoryLoaded(true);
      }
    })();
    return () => { cancelled = true; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const addUpload = (jobId, filename, geojson) => {
    setUploadedImages(prev => [{ jobId, filename, geojson }, ...prev]);
  };

  return { uploadedImages, historyLoaded, addUpload };
}
