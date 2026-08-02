export const API_BASE = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000';

export function uploadMedia(file, onProgress) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', `${API_BASE}/upload/media`);

    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable && onProgress) {
        onProgress(event.loaded / event.total);
      }
    };

    xhr.onload = () => {
      let data = null;
      try {
        data = JSON.parse(xhr.responseText);
      } catch {
      
      }
      if (xhr.status >= 200 && xhr.status < 300 && data) {
        resolve(data);
      } else {
        reject(new Error(data?.detail || `Upload failed (${xhr.status}).`));
      }
    };
    xhr.onerror = () => reject(new Error('Network error during upload. Is the API server running?'));

    const formData = new FormData();
    formData.append('file', file);
    xhr.send(formData);
  });
}

async function readJsonSafe(res) {
  try {
    return await res.json();
  } catch {
    return {};
  }
}

async function request(path, options, fallbackErrorMessage) {
  const res = await fetch(`${API_BASE}${path}`, options);
  const data = await readJsonSafe(res);
  if (!res.ok) throw new Error(data.detail || `${fallbackErrorMessage} (${res.status}).`);
  return data;
}

export function startProcessing(jobId) {
  return request(`/process/${jobId}`, { method: 'POST' }, 'Failed to start processing');
}

export function getJobStatus(jobId) {
  return request(`/process/${jobId}`, undefined, 'Failed to fetch job status');
}

export function getDetections(jobId) {
  return request(`/detections/${jobId}`, undefined, 'Failed to fetch detections');
}

export function getJobHistory() {
  return request('/detections', undefined, 'Failed to fetch job history');
}

export function deleteJob(jobId) {
  return request(`/detections/${jobId}`, { method: 'DELETE' }, 'Failed to delete job');
}

export async function waitForJobCompletion(jobId, { intervalMs = 1000, onProgress } = {}) {
  for (;;) {
    const status = await getJobStatus(jobId);
    if (onProgress) onProgress(status);
    if (status.status === 'done') return status;
    if (status.status === 'failed') throw new Error(status.error || 'Processing failed.');
    await new Promise((resolve) => setTimeout(resolve, intervalMs));
  }
}
