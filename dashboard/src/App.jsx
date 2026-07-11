import { useState, useMemo } from "react";
import { useDetections } from './utils/useDetections';
import MapView from './components/MapView';
import DamageTable from './components/DamageTable';
import PriorityQueue from './components/PriorityQueue';

export default function App() {
  const { geojson, loading } = useDetections(null);
  const [activeTab, setActiveTab]   = useState("detections");
  const [filter, setFilter]         = useState("ALL");
  const [selectedId, setSelectedId] = useState(null);

  const detections = useMemo(() => {
    if (!geojson?.features) return [];
    return geojson.features.map(f => ({
      id:       f.properties.id,
      cls:      f.properties.class_name,
      sev:      f.properties.severity.label,
      score:    f.properties.severity.score,
      conf:     f.properties.confidence,
      maskArea: f.properties.mask_area,
      lat:      f.geometry.coordinates[1],
      lon:      f.geometry.coordinates[0],
    }));
  }, [geojson]);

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

  const pct = (n) => counts.total ? ((n / counts.total) * 100).toFixed(0) : 0;

  const FILTERS = [
    { key: "ALL",    label: "All" },
    { key: "HIGH",   label: "High" },
    { key: "MEDIUM", label: "Medium" },
    { key: "LOW",    label: "Low" },
  ];

  const chipClass = (key) => {
    const base = "px-3 py-1 rounded-full text-xs font-medium border cursor-pointer select-none transition-all";
    if (filter !== key) return `${base} border-gray-200 text-gray-500 hover:border-gray-300 bg-white`;
    if (key === "HIGH")   return `${base} bg-red-50 text-red-700 border-red-200`;
    if (key === "MEDIUM") return `${base} bg-amber-50 text-amber-700 border-amber-200`;
    if (key === "LOW")    return `${base} bg-green-50 text-green-700 border-green-200`;
    return `${base} bg-blue-50 text-blue-700 border-blue-200`;
  };

  if (loading) return (
    <div className="flex items-center justify-center h-screen bg-gray-50">
      <div className="text-center">
        <div className="w-8 h-8 border-2 border-blue-600 border-t-transparent rounded-full animate-spin mx-auto mb-3"></div>
        <p className="text-sm text-gray-500">Loading detections…</p>
      </div>
    </div>
  );

  return (
    <div className="flex flex-col h-screen bg-gray-50 font-sans">

      {/* ── TOPBAR ── */}
      <header className="flex items-center justify-between px-5 bg-white border-b border-gray-200 shadow-sm z-10 shrink-0" style={{ height: "52px" }}>
        <div className="flex items-center gap-3">
          <svg width="20" height="20" viewBox="0 0 20 20" fill="none" aria-hidden="true">
            <circle cx="10" cy="9" r="7" fill="#2563eb" fillOpacity=".12"/>
            <circle cx="10" cy="9" r="4" fill="#2563eb" fillOpacity=".2"/>
            <circle cx="10" cy="9" r="2" fill="#2563eb"/>
          </svg>
          <span className="text-[15px] font-semibold text-gray-900 tracking-tight">Road damage dashboard</span>
        </div>
        <div className="flex items-center gap-2">
          {[
            { dot: "bg-red-500",   label: "high",   count: counts.HIGH },
            { dot: "bg-amber-400", label: "medium", count: counts.MEDIUM },
            { dot: "bg-green-500", label: "low",    count: counts.LOW },
          ].map(({ dot, label, count }) => (
            <div key={label} className="flex items-center gap-1.5 px-3 py-1 rounded-full bg-gray-50 border border-gray-200 text-xs text-gray-500">
              <span className={`w-2 h-2 rounded-full ${dot}`}></span>
              <strong className="font-semibold text-gray-800">{count}</strong>&nbsp;{label}
            </div>
          ))}
          <div className="flex items-center gap-1.5 px-3 py-1 rounded-full bg-gray-50 border border-gray-200 text-xs text-gray-500">
            <strong className="font-semibold text-gray-800">{counts.total}</strong>&nbsp;detections
          </div>
        </div>
      </header>

      {/* ── BODY ── */}
      <div className="flex flex-1 overflow-hidden">

        {/* MAP */}
        <div className="relative flex-1">
          <MapView
            detections={filtered}
            selectedId={selectedId}
            onSelect={setSelectedId}
          />
          <div className="absolute bottom-3 left-3 z-[800] bg-white/90 backdrop-blur-sm border border-gray-200 rounded-lg px-3 py-2 text-[10px] text-gray-400 max-w-xs leading-relaxed">
            Severity scores are an image-based proxy, not a certified engineering rating.
            All rankings require human review before maintenance resources are assigned.
          </div>
        </div>

        {/* SIDEBAR */}
        <aside className="w-80 flex flex-col bg-white border-l border-gray-200 overflow-hidden shrink-0">

          {/* Tabs */}
          <div className="flex border-b border-gray-200 shrink-0">
            {[
              { key: "detections", label: "Detections" },
              { key: "priority",   label: "Priority queue" },
            ].map(t => (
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
            <div className="flex gap-1.5 px-3 py-2.5 bg-gray-50 border-b border-gray-200 flex-wrap shrink-0">
              {FILTERS.map(f => (
                <span key={f.key} className={chipClass(f.key)} onClick={() => setFilter(f.key)}>
                  {f.label}
                </span>
              ))}
            </div>
          )}

          {/* List body */}
          <div className="flex-1 overflow-y-auto">
            {activeTab === "detections" ? (
              <DamageTable
                detections={filtered}
                selectedId={selectedId}
                onSelect={setSelectedId}
              />
            ) : (
              <PriorityQueue
                detections={filtered}
                selectedId={selectedId}
                onSelect={setSelectedId}
              />
            )}
          </div>

          {/* Severity breakdown */}
          <div className="px-4 py-3 border-t border-gray-200 bg-gray-50 shrink-0">
            <p className="text-[10px] font-semibold text-gray-400 uppercase tracking-wider mb-2">Severity breakdown</p>
            {[
              { key:"HIGH",   label:"High",   bar:"bg-red-500",   txt:"text-red-600",   n: counts.HIGH },
              { key:"MEDIUM", label:"Medium", bar:"bg-amber-400", txt:"text-amber-600", n: counts.MEDIUM },
              { key:"LOW",    label:"Low",    bar:"bg-green-500", txt:"text-green-600", n: counts.LOW },
            ].map(({ key, label, bar, txt, n }) => (
              <div key={key} className="flex items-center gap-2 mb-1.5 last:mb-0 text-xs">
                <span className={`w-12 font-medium ${txt}`}>{label}</span>
                <div className="flex-1 h-1.5 bg-gray-200 rounded-full overflow-hidden">
                  <div className={`h-full rounded-full ${bar} transition-all duration-500`} style={{ width: `${pct(n)}%` }}></div>
                </div>
                <span className="w-8 text-right text-gray-500 font-medium">{pct(n)}%</span>
              </div>
            ))}
          </div>

        </aside>
      </div>
    </div>
  );
}