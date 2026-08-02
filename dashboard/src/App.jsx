import { useState, useMemo } from "react";
import { getDetections } from './services/api';
import { highestPriority } from './utils/priority';
import { toDetection } from './utils/detectionMapper';
import { useDetectionHistory } from './hooks/useDetectionHistory';
import MapView from './components/map/MapView';
import UploadedImagesPanel from './components/detections/UploadedImagesPanel';
import PriorityQueue from './components/detections/PriorityQueue';
import UploadPanel from './components/upload/UploadPanel';
import DetectionModal from './components/detections/DetectionModal';
import Topbar from './components/layout/Topbar';
import SeverityFilterChips from './components/layout/SeverityFilterChips';
import SeverityBreakdown from './components/layout/SeverityBreakdown';

const TABS = [
  { key: "detections", label: "Detections" },
  { key: "priority", label: "Priority queue" },
];

export default function App() {
  const [expandedJobIds, setExpandedJobIds] = useState(() => new Set());
  const [activeTab, setActiveTab]   = useState("detections");
  const [filter, setFilter]         = useState("ALL");
  const [selectedId, setSelectedId] = useState(null);
  const [modalInitialId, setModalInitialId] = useState(null);
  const [modalOpen, setModalOpen] = useState(false);
  const [uploadOpen, setUploadOpen] = useState(false);

  const { uploadedImages, historyLoaded, addUpload } = useDetectionHistory({
    onLoaded: (restored) => {
      const best = highestPriority(restored);
      if (best) setSelectedId(best.id);
    },
  });

  const selectDetection = (id) => {
    setSelectedId(id);
    setModalInitialId(id);
    setModalOpen(id != null);
  };

  const handleUploadComplete = async (newJobId, filename) => {
    setUploadOpen(false);
    const geojson = await getDetections(newJobId);
    addUpload(newJobId, filename, geojson);

    const newDetections = (geojson?.features ?? []).map(f => toDetection(f, newJobId));
    const newBest = highestPriority(newDetections);
    if (newBest) selectDetection(newBest.id);
  };

  const toggleExpanded = (jobId) => {
    setExpandedJobIds(prev => (prev.has(jobId) ? new Set() : new Set([jobId])));
  };

  const imagesWithDetections = useMemo(() => uploadedImages.map(img => ({
    jobId: img.jobId,
    filename: img.filename,
    thumbnail: img.geojson?.preview_image ?? null,
    detections: (img.geojson?.features ?? []).map(f => toDetection(f, img.jobId)),
  })), [uploadedImages]);

  const detections = useMemo(
    () => imagesWithDetections.flatMap(img => img.detections),
    [imagesWithDetections]
  );

  const selectedDetection = useMemo(
    () => detections.find(d => d.id === selectedId) ?? null,
    [detections, selectedId]
  );

  const modalImageSrc = useMemo(() => {
    if (!selectedDetection) return null;
    const owner = uploadedImages.find(img => img.jobId === selectedDetection.jobId);
    return owner?.geojson?.preview_image ?? null;
  }, [selectedDetection, uploadedImages]);

  const modalDetections = useMemo(() => {
    if (!selectedDetection) return [];
    const sameImage = detections.filter(d => d.jobId === selectedDetection.jobId);
    return sameImage.length ? sameImage : [selectedDetection];
  }, [selectedDetection, detections]);

  const counts = useMemo(() => ({
    HIGH:   detections.filter(d => d.sev === "HIGH").length,
    MEDIUM: detections.filter(d => d.sev === "MEDIUM").length,
    LOW:    detections.filter(d => d.sev === "LOW").length,
    total:  detections.length,
  }), [detections]);

  const filtered = useMemo(() =>
    filter === "ALL" ? detections : detections.filter(d => d.sev === filter),
    [detections, filter]
  );

  const filteredImages = useMemo(() => {
    return imagesWithDetections
      .map(img => ({
        ...img,
        detections: filter === "ALL" ? img.detections : img.detections.filter(d => d.sev === filter),
      }))
      .filter(img => img.detections.length > 0);
  }, [imagesWithDetections, filter]);

  return (
    <div className="flex flex-col h-screen bg-gray-50 font-sans">
      <Topbar counts={counts} onUploadClick={() => setUploadOpen(true)} />

      {/* ── BODY ── */}
      <div className="flex flex-1 overflow-hidden">

        {/* MAP */}
        <div className="relative flex-1 flex flex-col">
          <div className="relative flex-1 min-h-0">
            <MapView
              detections={filtered}
              selectedId={selectedId}
              onSelect={selectDetection}
            />
          </div>
          <div className="shrink-0 z-[800] bg-gray-700 text-gray-200 text-[12px] text-center px-4 py-2.5">
            Road damage detections are generated using AI-based computer vision and are intended for informational purposes only. Severity scores are image-based estimates and should be verified through on-site inspection before maintenance decisions are made.
          </div>
        </div>

        {/* SIDEBAR */}
        <aside className="w-80 flex flex-col bg-white border-l border-gray-200 overflow-hidden shrink-0">

          {/* Tabs */}
          <div className="flex border-b border-gray-200 shrink-0">
            {TABS.map(t => (
              <button
                key={t.key}
                onClick={() => setActiveTab(t.key)}
                className={`flex-1 py-3 text-xs font-medium border-b-2 transition-colors ${
                  activeTab === t.key
                    ? "text-blue-600 border-blue-600"
                    : "text-gray-400 border-transparent hover:text-gray-600"
                }`}
              >
                {t.label}
              </button>
            ))}
          </div>

          {/* Filter chips — detections tab only */}
          {activeTab === "detections" && (
            <SeverityFilterChips filter={filter} onChange={setFilter} />
          )}

          {/* List body */}
          <div className="flex-1 overflow-y-auto">
            {activeTab === "detections" ? (
              <UploadedImagesPanel
                images={filteredImages}
                selectedId={selectedId}
                onSelect={selectDetection}
                expandedJobIds={expandedJobIds}
                onToggleExpand={toggleExpanded}
                emptyMessage={
                  !historyLoaded
                    ? "Loading detection history…"
                    : uploadedImages.length
                    ? undefined
                    : "Upload a road image to see detection results here."
                }
              />
            ) : (
              <PriorityQueue
                detections={filtered}
                selectedId={selectedId}
                onSelect={selectDetection}
              />
            )}
          </div>

          <SeverityBreakdown counts={counts} />
        </aside>
      </div>

      {uploadOpen && (
        <UploadPanel
          onClose={() => setUploadOpen(false)}
          onComplete={handleUploadComplete}
        />
      )}

      {modalOpen && selectedDetection && (
        <DetectionModal
          detections={modalDetections}
          imageSrc={modalImageSrc}
          initialActiveId={modalInitialId}
          onSelect={selectDetection}
          onClose={() => { setModalOpen(false); setSelectedId(null); setModalInitialId(null); }}
        />
      )}
    </div>
  );
}
