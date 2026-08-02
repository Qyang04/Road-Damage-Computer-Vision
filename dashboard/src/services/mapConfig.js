import mapboxgl from "mapbox-gl";

const token = import.meta.env.VITE_MAPBOX_TOKEN;

if (!token) {
  console.warn(
    "VITE_MAPBOX_TOKEN is not set — the map will fail to load tiles. " +
    "Add it to dashboard/.env (see .env.example)."
  );
}

mapboxgl.accessToken = token;

mapboxgl.workerUrl = `${import.meta.env.BASE_URL}mapbox-gl-csp-worker.js`;

export const MAP_STYLES = {
  "streets-v12": "mapbox://styles/mapbox/streets-v12",
  "satellite-streets-v12": "mapbox://styles/mapbox/satellite-streets-v12",
};
