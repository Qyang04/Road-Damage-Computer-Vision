import { useEffect, useRef } from "react";
import { MapContainer, TileLayer, CircleMarker, Popup, useMap } from "react-leaflet";
import "leaflet/dist/leaflet.css";

const SEV_COLOR  = { HIGH: "#dc2626", MEDIUM: "#d97706", LOW: "#16a34a" };
const SEV_RADIUS = { HIGH: 12, MEDIUM: 9, LOW: 7 };
const SEV_BG     = { HIGH: "bg-red-50 text-red-800 border-red-200", MEDIUM: "bg-amber-50 text-amber-800 border-amber-200", LOW: "bg-green-50 text-green-800 border-green-200" };

// Fly to selected marker
function FlyTo({ detections, selectedId }) {
  const map = useMap();
  useEffect(() => {
    if (!selectedId) return;
    const d = detections.find(x => x.id === selectedId);
    if (d) map.flyTo([d.lat, d.lon], 17, { animate: true, duration: 0.8 });
  }, [selectedId]);
  return null;
}

export default function MapView({ detections, selectedId, onSelect }) {
  const center = detections.length > 0
    ? [detections[0].lat, detections[0].lon]
    : [3.1068, 101.6160];

  return (
    <MapContainer
      center={center}
      zoom={15}
      style={{ height: "100%", width: "100%" }}
      zoomControl={true}
    >
      <TileLayer
        url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
        attribution='© <a href="https://openstreetmap.org">OpenStreetMap</a> contributors'
        maxZoom={19}
      />

      <FlyTo detections={detections} selectedId={selectedId} />

      {detections.map(d => (
        <CircleMarker
          key={d.id}
          center={[d.lat, d.lon]}
          radius={SEV_RADIUS[d.sev]}
          pathOptions={{
            fillColor:   SEV_COLOR[d.sev],
            color:       selectedId === d.id ? "#1e40af" : "#ffffff",
            weight:      selectedId === d.id ? 3 : 2,
            opacity:     1,
            fillOpacity: 0.88,
          }}
          eventHandlers={{
            click: () => onSelect(selectedId === d.id ? null : d.id),
          }}
        >
          <Popup offset={[0, -4]} closeButton={false}>
            <div className="p-3 min-w-[170px] font-sans">
              <div className="flex items-center justify-between gap-3 mb-2">
                <span className="text-sm font-semibold text-gray-900 leading-tight">
                  {d.cls.split("–")[0].trim()}
                </span>
                <span className={`text-[10px] font-semibold px-2 py-0.5 rounded border ${SEV_BG[d.sev]}`}>
                  {d.sev}
                </span>
              </div>
              <div className="text-[11px] text-gray-500 space-y-1">
                <div className="flex justify-between"><span>Class</span><span className="text-gray-800 font-medium">{d.cls}</span></div>
                <div className="flex justify-between"><span>Score</span><span className="text-gray-800 font-medium">{d.score.toFixed(2)}</span></div>
                <div className="flex justify-between"><span>Confidence</span><span className="text-gray-800 font-medium">{(d.conf * 100).toFixed(0)}%</span></div>
                <div className="flex justify-between"><span>Mask area</span><span className="text-gray-800 font-medium">{d.maskArea.toLocaleString()} px</span></div>
                <div className="flex justify-between"><span>Coords</span><span className="text-gray-800 font-medium">{d.lat.toFixed(5)}, {d.lon.toFixed(5)}</span></div>
              </div>
            </div>
          </Popup>
        </CircleMarker>
      ))}
    </MapContainer>
  );
}