import mapboxgl from "mapbox-gl";
import { SEVERITY_PIN_HEX } from "./severity";

const PIN_WIDTH = 34;
const PIN_ASPECT = 34 / 24; 
const PIN_PATH = "M12 21.7C12 21.7 19 15.6 19 10.2C19 6.2 15.9 3 12 3C8.1 3 5 6.2 5 10.2C5 15.6 12 21.7 12 21.7Z";

export const USER_LOCATION_CIRCLE_PX = 56;

export function createPinElement(sev) {
  const height = Math.round(PIN_WIDTH * PIN_ASPECT);
  const color = SEVERITY_PIN_HEX[sev];

  const root = document.createElement("div");
  root.className = "rd-pin";

  const hover = document.createElement("div");
  hover.className = "rd-pin-hover";

  const breathe = document.createElement("div");
  breathe.className = "rd-pin-breathe";
  breathe.innerHTML = `
    <svg width="${PIN_WIDTH}" height="${height}" viewBox="0 0 24 24" class="rd-pin-svg">
      <path d="${PIN_PATH}" fill="${color}" stroke="#ffffff" stroke-width="2" stroke-linejoin="round"></path>
      <line x1="12" y1="6.5" x2="12" y2="10.5" stroke="#ffffff" stroke-width="1.6" stroke-linecap="round"></line>
      <circle cx="12" cy="13.2" r="1" fill="#ffffff"></circle>
    </svg>
  `;

  hover.appendChild(breathe);
  root.appendChild(hover);

  return { root, pathEl: breathe.querySelector("path") };
}

export function createUserLocationMarkers(center, map) {
  const dotEl = document.createElement("div");
  dotEl.className = "mapboxgl-user-location-dot";
  const dotMarker = new mapboxgl.Marker({ element: dotEl }).setLngLat(center).addTo(map);

  const circleEl = document.createElement("div");
  circleEl.className = "mapboxgl-user-location-accuracy-circle";
  circleEl.style.width = `${USER_LOCATION_CIRCLE_PX}px`;
  circleEl.style.height = `${USER_LOCATION_CIRCLE_PX}px`;
  const circleMarker = new mapboxgl.Marker({ element: circleEl }).setLngLat(center).addTo(map);

  return { dotMarker, circleMarker };
}

export function setPinSelected(entry, selected) {
  entry.root.classList.toggle("selected", selected);
}
