import { useEffect, useRef, useState } from "react";
import { MAP_STYLES } from "../../services/mapConfig"; // also runs mapConfig's module-level side effect: sets mapboxgl.accessToken + workerUrl
import mapboxgl from "mapbox-gl";
import "mapbox-gl/dist/mapbox-gl.css";
import { sortByPriority } from "../../utils/priority";
import { createPinElement, createUserLocationMarkers, setPinSelected } from "../../utils/mapMarkers";
import { useInitialGeolocation, GEOLOCATE_TIMEOUT_MS } from "../../hooks/useInitialGeolocation";
import MapStyleSwitcher from "./MapStyleSwitcher";
import GeolocationErrorToast from "./GeolocationErrorToast";

const DEFAULT_CENTER = [101.6160, 3.1068];
const DEFAULT_ZOOM = 15;
const USER_LOCATION_ZOOM = 16;

export default function MapView({ detections, selectedId, onSelect }) {
  const mapContainer = useRef(null);
  const map = useRef(null);
  const prevSelectedRef = useRef(null);
  const markersRef = useRef(new Map());
  const userLocationMarkersRef = useRef(null);
  const geolocateControlRef = useRef(null);
  const onSelectRef = useRef(onSelect);
  const [geoError, setGeoError] = useState("");
  const [initError, setInitError] = useState(null);
  const [mapStyle, setMapStyle] = useState("streets-v12");
  const [mapReady, setMapReady] = useState(false);
  const [tilesLoaded, setTilesLoaded] = useState(false);

  const initialGeo = useInitialGeolocation();

  useEffect(() => { onSelectRef.current = onSelect; }, [onSelect]);

  useEffect(() => {
    if (!mapboxgl.accessToken) {
      setInitError("Mapbox access token is missing. Set VITE_MAPBOX_TOKEN in dashboard/.env (see .env.example).");
    }
  }, []);

  useEffect(() => {
    if (map.current || initError) return;
    if (initialGeo.status === "pending") return;

    const center = initialGeo.center ?? DEFAULT_CENTER;
    const zoom = initialGeo.center ? USER_LOCATION_ZOOM : DEFAULT_ZOOM;
    if (initialGeo.status === "failed" && initialGeo.errorMessage) {
      setGeoError(initialGeo.errorMessage);
    }

    const containerRect = mapContainer.current.getBoundingClientRect();
    console.log("[map] creating map", { center, zoom, containerWidth: containerRect.width, containerHeight: containerRect.height });
    if (containerRect.width === 0 || containerRect.height === 0) {
      console.warn("[map] container has zero width/height at creation time — tiles may not render until resize()");
    }

    try {
      map.current = new mapboxgl.Map({
        container: mapContainer.current,
        style: MAP_STYLES["streets-v12"],
        center,
        zoom,
        antialias: true,
        preserveDrawingBuffer: true,
      });
    } catch (err) {
      console.error("[map] mapboxgl.Map() construction threw", err);
      setInitError(err.message || "Failed to initialize the map.");
      return;
    }

    if (initialGeo.center) {
      userLocationMarkersRef.current = createUserLocationMarkers(initialGeo.center, map.current);
    }

    map.current.on("load", () => {
      console.log("[map] 'load' event fired — style + initial tiles ready");
      map.current.resize();
      setTilesLoaded(true);
    });

    map.current.addControl(new mapboxgl.NavigationControl({ showCompass: false }), "bottom-right");

    const geolocate = new mapboxgl.GeolocateControl({
      positionOptions: { enableHighAccuracy: false, timeout: GEOLOCATE_TIMEOUT_MS },
      trackUserLocation: false,
      showAccuracyCircle: true,
      fitBoundsOptions: { maxZoom: 17 },
    });
    geolocate.on("error", (err) => {
      console.warn("[locate-me] GeolocateControl ERROR", { code: err.code, message: err.message });
      setGeoError(
        err.code === 1
          ? "Location access denied. Displaying the default map view."
          : "Your current location couldn't be determined. Displaying the default map view."
      );
    });
    geolocate.on("geolocate", (pos) => {
      console.log("[locate-me] GeolocateControl SUCCESS", {
        lat: pos.coords.latitude, lon: pos.coords.longitude, accuracy: pos.coords.accuracy,
      });
      userLocationMarkersRef.current?.dotMarker.remove();
      userLocationMarkersRef.current?.circleMarker.remove();
      userLocationMarkersRef.current = null;
    });
    map.current.addControl(geolocate, "bottom-right");
    geolocateControlRef.current = geolocate;

    geolocate.on("ready", () => {
      const geolocateButtonEl = map.current?.getContainer().querySelector(".mapboxgl-ctrl-geolocate");
      if (geolocateButtonEl) {
        geolocateButtonEl.addEventListener("click", () => {
          console.log("[locate-me] button CLICKED", new Date().toISOString());
        });
      }
    });

    setMapReady(true);

    const markers = markersRef.current;
    return () => {
      for (const entry of markers.values()) entry.marker.remove();
      markers.clear();
      userLocationMarkersRef.current?.dotMarker.remove();
      userLocationMarkersRef.current?.circleMarker.remove();
      userLocationMarkersRef.current = null;
      map.current?.remove();
      map.current = null;
      geolocateControlRef.current = null;
      setTilesLoaded(false);
      setMapReady(false);
    };
  }, [initialGeo.status, initialGeo.center, initialGeo.errorMessage, initError]);

  const handleStyleChange = (styleKey) => {
    if (!map.current || styleKey === mapStyle) return;
    setMapStyle(styleKey);
    map.current.setStyle(MAP_STYLES[styleKey]);
  };

  useEffect(() => {
    if (!map.current) return;
    const currentIds = new Set(detections.map(d => d.id));

    for (const [id, entry] of markersRef.current) {
      if (!currentIds.has(id)) {
        entry.marker.remove();
        markersRef.current.delete(id);
      }
    }

    for (const d of detections) {
      if (d.lat == null || d.lon == null) continue;
      if (markersRef.current.has(d.id)) continue;
      const { root, pathEl } = createPinElement(d.sev);
      const marker = new mapboxgl.Marker({ element: root, anchor: "bottom" })
        .setLngLat([d.lon, d.lat])
        .addTo(map.current);
      root.addEventListener("click", (e) => {
        e.stopPropagation();
        onSelectRef.current(prevSelectedRef.current === d.id ? null : d.id);
      });
      const entry = { marker, root, pathEl };
      if (d.id === selectedId) setPinSelected(entry, true);
      markersRef.current.set(d.id, entry);
    }
  }, [detections, mapReady, selectedId]);

  useEffect(() => {
    const withCoords = detections.filter(d => d.lat != null && d.lon != null);
    const ranked = sortByPriority(withCoords);
    ranked.forEach((d, index) => {
      const entry = markersRef.current.get(d.id);
      if (entry) entry.root.style.zIndex = String(ranked.length - index);
    });
  }, [detections, mapReady]);

  useEffect(() => {
    const prevEntry = prevSelectedRef.current ? markersRef.current.get(prevSelectedRef.current) : null;
    if (prevEntry) setPinSelected(prevEntry, false);
    const entry = selectedId ? markersRef.current.get(selectedId) : null;
    if (entry) setPinSelected(entry, true);
    prevSelectedRef.current = selectedId;
  }, [selectedId]);

  useEffect(() => {
    if (!map.current || !selectedId) return;
    const d = detections.find(x => x.id === selectedId);
    if (!d || d.lat == null || d.lon == null) return;
    map.current.flyTo({ center: [d.lon, d.lat], zoom: 17, duration: 800 });
  }, [detections, selectedId, mapReady]);

  useEffect(() => {
    if (!geoError) return;
    const t = setTimeout(() => setGeoError(""), 8000);
    return () => clearTimeout(t);
  }, [geoError]);

  return (
    <div className="relative h-full w-full">
      <div ref={mapContainer} className="road-damage-map h-full w-full" />

      {mapReady && !initError && (
        <MapStyleSwitcher activeStyle={mapStyle} onChange={handleStyleChange} />
      )}

      {initialGeo.status === "pending" && !initError && (
        <div className="absolute inset-0 flex items-center justify-center bg-gray-100 pointer-events-none">
          <div className="text-center">
            <div className="w-8 h-8 border-2 border-blue-600 border-t-transparent rounded-full animate-spin mx-auto mb-3"></div>
            <p className="text-sm text-gray-500">Finding your location…</p>
          </div>
        </div>
      )}

      {initialGeo.status !== "pending" && !tilesLoaded && !initError && (
        <div className="absolute inset-0 flex items-center justify-center bg-gray-100 pointer-events-none">
          <div className="text-center">
            <div className="w-8 h-8 border-2 border-blue-600 border-t-transparent rounded-full animate-spin mx-auto mb-3"></div>
            <p className="text-sm text-gray-500">Loading map…</p>
          </div>
        </div>
      )}

      {initError && (
        <div className="absolute inset-0 flex items-center justify-center bg-gray-100 p-6 text-center">
          <div>
            <p className="text-sm font-semibold text-gray-700 mb-1">Map unavailable</p>
            <p className="text-xs text-gray-500 max-w-xs">{initError}</p>
          </div>
        </div>
      )}
      {geoError && (
        <GeolocationErrorToast
          message={geoError}
          onRetry={() => { setGeoError(""); geolocateControlRef.current?.trigger(); }}
        />
      )}
    </div>
  );
}
