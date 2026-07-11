import { useState, useEffect } from 'react';

const API_BASE = 'http://localhost:8000';

export function useDetections(jobId = null) {
  const [geojson, setGeojson] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    if (jobId) {
      // D4: fetch from live API
      fetch(`${API_BASE}/detections/${jobId}`)
        .then(res => res.json())
        .then(data => {
          setGeojson(data);
          setLoading(false);
        })
        .catch(err => {
          console.error('Failed to load from API:', err);
          setLoading(false);
        });
    } else {
      // fallback: static sample GeoJSON (for testing without a job)
      fetch('/sample_output.geojson')
        .then(res => res.json())
        .then(data => {
          setGeojson(data);
          setLoading(false);
        })
        .catch(err => {
          console.error('Failed to load sample:', err);
          setLoading(false);
        });
    }
  }, [jobId]);

  return { geojson, loading };
}