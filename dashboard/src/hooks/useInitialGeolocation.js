import { useEffect, useRef, useState } from "react";

// Diagnostic wrapper around the raw browser API — logs every
// getCurrentPosition() call regardless of caller (this hook, or MapView's
// GeolocateControl "Locate Me" button). Module scope so StrictMode
// remounting can't wrap it twice.
if (typeof navigator !== "undefined" && navigator.geolocation && !navigator.geolocation.__rdWrapped) {
  const realGetCurrentPosition = navigator.geolocation.getCurrentPosition.bind(navigator.geolocation);
  let callCount = 0;
  navigator.geolocation.getCurrentPosition = (success, error, options) => {
    const n = ++callCount;
    console.log(`[geolocation-api] getCurrentPosition() invocation #${n} dispatched`, new Date().toISOString());
    realGetCurrentPosition(
      (pos) => { console.log(`[geolocation-api] invocation #${n} → success`); success(pos); },
      (err) => { console.log(`[geolocation-api] invocation #${n} → error`, err.code, err.message); if (error) error(err); },
      options
    );
  };
  navigator.geolocation.__rdWrapped = true;
}

// Shared with MapView's GeolocateControl so both use the same timeout.
export const GEOLOCATE_TIMEOUT_MS = 30000;

const AUTO_ATTEMPT_MAX_RETRIES = 1;
const AUTO_RETRY_DELAY_MS = 2000;
const AUTO_ATTEMPT_MAX_AGE_MS = 60000; // maximumAge on retries only, never the first attempt

const DENIED_MESSAGE = "Location access denied. Displaying the default map.";
const UNAVAILABLE_MESSAGE = "Unable to access your current location. Displaying the default map.";

// Resolves the user's real position ONCE, before the map is created.
// MapView waits on status !== "pending" so the map's first paint is already
// centered on the real location — no flyTo, no jump. Falls back to
// { status: "failed" } (map opens at the default center) on denial,
// timeout, or an unsupported browser.
export function useInitialGeolocation() {
  const [state, setState] = useState({ status: "pending", center: null, errorMessage: null });
  // Guards against React StrictMode's dev double-invoke dispatching two real
  // (uncancellable) getCurrentPosition() calls on one mount.
  const requestedRef = useRef(false);

  useEffect(() => {
    if (requestedRef.current) return;
    requestedRef.current = true;

    if (!("geolocation" in navigator)) {
      console.warn("[geo] navigator.geolocation unavailable — falling back to default center");
      setState({ status: "failed", center: null, errorMessage: UNAVAILABLE_MESSAGE });
      return;
    }

    function succeed(pos) {
      console.log("[geo] initial position SUCCESS", {
        lat: pos.coords.latitude, lon: pos.coords.longitude, accuracy: pos.coords.accuracy,
      });
      setState({ status: "resolved", center: [pos.coords.longitude, pos.coords.latitude], errorMessage: null });
    }

    function fail(message) {
      setState({ status: "failed", center: null, errorMessage: message });
    }

    // One attempt = getCurrentPosition() + our own watchdog, since some
    // Chrome builds can fail to invoke either callback at all (browser bug,
    // see mapbox-gl-js#12531) — `settled` makes whichever path wins a no-op
    // for the other. Retries relax maximumAge (a fresh-ish cached fix can
    // resolve near-instantly); the first attempt never does.
    function attempt(attemptNumber) {
      let settled = false;
      const watchdog = setTimeout(() => {
        if (settled) return;
        settled = true;
        console.warn(`[geo] attempt #${attemptNumber} watchdog fired (no browser callback at all)`);
        onAttemptFailed(attemptNumber);
      }, GEOLOCATE_TIMEOUT_MS + 1000);

      console.log(`[geo] attempt #${attemptNumber}: requesting position`, new Date().toISOString());
      navigator.geolocation.getCurrentPosition(
        (pos) => {
          if (settled) return;
          settled = true;
          clearTimeout(watchdog);
          succeed(pos);
        },
        (err) => {
          if (settled) return;
          settled = true;
          clearTimeout(watchdog);
          // err.code: 1 = PERMISSION_DENIED, 2 = POSITION_UNAVAILABLE, 3 = TIMEOUT
          console.warn(`[geo] attempt #${attemptNumber} ERROR`, { code: err.code, message: err.message });
          if (err.code === 1) {
            fail(DENIED_MESSAGE); // denied — retrying can't help
            return;
          }
          onAttemptFailed(attemptNumber);
        },
        // enableHighAccuracy forces GPS-grade precision via CoreLocation,
        // which desktop Macs (no GPS chip) can't provide and fail outright
        // on — leaving it off lets the OS pick a provider that works.
        { enableHighAccuracy: false, timeout: GEOLOCATE_TIMEOUT_MS, maximumAge: attemptNumber > 1 ? AUTO_ATTEMPT_MAX_AGE_MS : 0 }
      );
    }

    function onAttemptFailed(attemptNumber) {
      if (attemptNumber < AUTO_ATTEMPT_MAX_RETRIES + 1) {
        setTimeout(() => attempt(attemptNumber + 1), AUTO_RETRY_DELAY_MS);
        return;
      }
      console.warn(`[geo] all ${attemptNumber} attempt(s) failed — falling back to default center`);
      fail(UNAVAILABLE_MESSAGE);
    }

    // Proactive Permissions-API check, purely additive — falls straight
    // through to attempt(1) if unsupported or it rejects.
    if (navigator.permissions?.query) {
      navigator.permissions.query({ name: "geolocation" }).then((status) => {
        if (status.state === "denied") {
          fail(DENIED_MESSAGE);
          return;
        }
        attempt(1);
      }).catch(() => attempt(1));
    } else {
      attempt(1);
    }
  }, []);

  return state;
}
