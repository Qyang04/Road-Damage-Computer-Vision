import { useRef, useState } from 'react';
import { getDetections, startProcessing, uploadMedia, waitForJobCompletion } from '../../services/api';
import { formatBytes } from '../../utils/format';
import { UploadIcon } from '../common/icons';
import CloseButton from '../common/CloseButton';
import { StatusIcon } from './icons';
import UploadSuccessView from './UploadSuccessView';
import NoDetectionsView from './NoDetectionsView';

const IMAGE_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.heic', '.heif'];
const HEIF_EXTENSIONS = ['.heic', '.heif'];
const ACCEPT_ATTR = IMAGE_EXTENSIONS.join(',');

function extensionOf(filename) {
  const idx = filename.lastIndexOf('.');
  return idx === -1 ? '' : filename.slice(idx).toLowerCase();
}

function isSupportedImage(filename) {
  return IMAGE_EXTENSIONS.includes(extensionOf(filename));
}

function readLocalMetadata(file) {
  return new Promise((resolve) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      resolve({ width: img.naturalWidth, height: img.naturalHeight });
      URL.revokeObjectURL(url);
    };
    img.onerror = () => {
      resolve({});
      URL.revokeObjectURL(url);
    };
    img.src = url;
  });
}

export default function UploadPanel({ onClose, onComplete }) {
  const inputRef = useRef(null);
  const [file, setFile] = useState(null);
  const [localMeta, setLocalMeta] = useState(null);
  const [validationError, setValidationError] = useState('');
  // idle -> selected -> uploading -> processing -> done | error
  const [phase, setPhase] = useState('idle');
  const [uploadProgress, setUploadProgress] = useState(0);
  const [jobProgress, setJobProgress] = useState(0);
  const [errorMessage, setErrorMessage] = useState('');
  const [resultJobId, setResultJobId] = useState(null);
  const [resultDetectionCount, setResultDetectionCount] = useState(null);
  const [isDragging, setIsDragging] = useState(false);

  const busy = phase === 'uploading' || phase === 'processing';

  const resetSelection = () => {
    setFile(null);
    setLocalMeta(null);
    setValidationError('');
    setPhase('idle');
    setUploadProgress(0);
    setJobProgress(0);
    setErrorMessage('');
    setResultJobId(null);
    setResultDetectionCount(null);
    if (inputRef.current) inputRef.current.value = '';
  };

  const handleFile = async (candidate) => {
    if (!candidate) return;
    setValidationError('');
    setErrorMessage('');

    if (!isSupportedImage(candidate.name)) {
      setFile(null);
      setLocalMeta(null);
      setPhase('idle');
      setValidationError(
        `Unsupported file "${candidate.name}". Please upload a JPG, JPEG, PNG, HEIC, or HEIF image.`
      );
      return;
    }

    setFile(candidate);
    setPhase('selected');
    const meta = await readLocalMetadata(candidate);
    setLocalMeta(meta);
  };

  const onInputChange = (e) => {
    handleFile(e.target.files?.[0] ?? null);
  };

  const onDrop = (e) => {
    e.preventDefault();
    setIsDragging(false);
    if (busy) return;
    handleFile(e.dataTransfer.files?.[0] ?? null);
  };

  const handleProcess = async () => {
    if (!file) return;
    setErrorMessage('');
    try {
      setPhase('uploading');
      setUploadProgress(0);
      const uploadResult = await uploadMedia(file, setUploadProgress);

      setPhase('processing');
      setJobProgress(0);
      await startProcessing(uploadResult.job_id);
      await waitForJobCompletion(uploadResult.job_id, {
        onProgress: (status) => setJobProgress(status.progress ?? 0),
      });

      const geojson = await getDetections(uploadResult.job_id);
      setResultJobId(uploadResult.job_id);
      setResultDetectionCount(geojson?.features?.length ?? 0);
      setPhase('done');
    } catch (err) {
      setErrorMessage(err.message || 'Something went wrong during processing.');
      setPhase('error');
    }
  };

  return (
    <div className="fixed inset-0 z-[2000] flex items-center justify-center bg-black/40 px-4">
      <div className="w-full max-w-md bg-white rounded-xl shadow-2xl overflow-hidden">
        <div className="flex items-center justify-between px-5 py-3.5 bg-gray-700 border-b border-gray-800">
          <h2 className="text-sm font-semibold text-white">Upload Image</h2>
          <CloseButton onClick={onClose} />
        </div>

        <div className="p-5 space-y-4">
          {phase === 'done' && resultDetectionCount > 0 ? (
            <UploadSuccessView
              onUploadAnother={resetSelection}
              onViewResults={() => onComplete(resultJobId, file?.name)}
            />
          ) : phase === 'done' ? (
            <NoDetectionsView onUploadAnother={resetSelection} onClose={onClose} />
          ) : (
            <>
              {/* Dropzone / file picker */}
              <div
                onClick={() => !busy && inputRef.current?.click()}
                onDragOver={(e) => { e.preventDefault(); if (!busy) setIsDragging(true); }}
                onDragLeave={() => setIsDragging(false)}
                onDrop={onDrop}
                className={`rounded-lg border-2 border-dashed px-4 py-6 text-center transition-colors ${
                  busy ? 'opacity-60 cursor-not-allowed border-gray-200' : 'cursor-pointer'
                } ${isDragging ? 'border-blue-400 bg-blue-50' : 'border-gray-200 hover:border-gray-300 bg-gray-50'}`}
              >
                <input
                  ref={inputRef}
                  type="file"
                  accept={ACCEPT_ATTR}
                  className="hidden"
                  disabled={busy}
                  onChange={onInputChange}
                />
                <UploadIcon size={28} strokeWidth={1.5} className="mx-auto mb-2 text-gray-400" />
                <p className="text-xs font-medium text-gray-600">
                  {file ? 'Click or drop to replace the file' : 'Click to browse or drag a file here'}
                </p>
                <p className="text-[11px] text-gray-400 mt-1">
                  Images: JPG, JPEG, PNG, HEIC, HEIF
                </p>
              </div>

              {validationError && (
                <div className="flex items-start gap-2 px-3 py-2 rounded-md bg-red-50 border border-red-200 text-red-700 text-xs">
                  <StatusIcon kind="error" />
                  <span>{validationError}</span>
                </div>
              )}

              {/* Selected file details */}
              {file && !validationError && (
                <div className="rounded-lg border border-gray-200 px-3.5 py-3 text-xs space-y-1.5">
                  <div className="flex justify-between gap-3">
                    <span className="text-gray-400">Filename</span>
                    <span className="text-gray-800 font-medium truncate max-w-[220px]" title={file.name}>{file.name}</span>
                  </div>
                  <div className="flex justify-between gap-3">
                    <span className="text-gray-400">File size</span>
                    <span className="text-gray-800 font-medium">{formatBytes(file.size)}</span>
                  </div>
                  <div className="flex justify-between gap-3">
                    <span className="text-gray-400">File type</span>
                    <span className="text-gray-800 font-medium">Image{extensionOf(file.name) && ` (${extensionOf(file.name).slice(1).toUpperCase()})`}</span>
                  </div>
                  {localMeta?.width && (
                    <div className="flex justify-between gap-3">
                      <span className="text-gray-400">Dimensions</span>
                      <span className="text-gray-800 font-medium">{localMeta.width} × {localMeta.height} px</span>
                    </div>
                  )}
                  {!localMeta?.width && HEIF_EXTENSIONS.includes(extensionOf(file.name)) && (
                    <p className="text-gray-400 pt-0.5">
                      HEIC preview isn't supported by this browser — dimensions and a JPEG preview will be available once processing finishes.
                    </p>
                  )}
                </div>
              )}

              {/* Progress */}
              {phase === 'uploading' && (
                <div>
                  <div className="flex justify-between text-[11px] text-gray-500 mb-1">
                    <span>Uploading…</span><span>{Math.round(uploadProgress * 100)}%</span>
                  </div>
                  <div className="h-1.5 bg-gray-200 rounded-full overflow-hidden">
                    <div className="h-full bg-blue-600 rounded-full transition-all" style={{ width: `${uploadProgress * 100}%` }} />
                  </div>
                </div>
              )}
              {phase === 'processing' && (
                <div>
                  <div className="flex justify-between text-[11px] text-gray-500 mb-1">
                    <span>Running inference on the trained model…</span><span>{Math.round(jobProgress * 100)}%</span>
                  </div>
                  <div className="h-1.5 bg-gray-200 rounded-full overflow-hidden">
                    <div className="h-full bg-blue-600 rounded-full transition-all" style={{ width: `${Math.max(jobProgress * 100, 6)}%` }} />
                  </div>
                </div>
              )}

              {phase === 'error' && (
                <div className="flex items-start gap-2 px-3 py-2 rounded-md bg-red-50 border border-red-200 text-red-700 text-xs">
                  <StatusIcon kind="error" />
                  <span>{errorMessage}</span>
                </div>
              )}

              <div className="flex justify-end gap-2 pt-1">
                <button
                  type="button"
                  onClick={onClose}
                  disabled={busy}
                  className="px-3 py-1.5 rounded-md text-xs font-medium text-gray-600 border border-gray-200 hover:bg-gray-50 transition-colors disabled:opacity-50 disabled:cursor-not-allowed"
                >
                  Cancel
                </button>
                <button
                  type="button"
                  onClick={handleProcess}
                  disabled={!file || Boolean(validationError) || busy}
                  className="px-4 py-1.5 rounded-md text-xs font-semibold text-white bg-blue-600 hover:bg-blue-500 transition-colors disabled:opacity-50 disabled:cursor-not-allowed"
                >
                  {phase === 'error' ? 'Retry' : busy ? 'Processing…' : 'Process'}
                </button>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
