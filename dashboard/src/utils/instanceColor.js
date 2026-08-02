const SATURATION = 0.75;
const VALUE = 0.95;

export function instanceHue(instanceId) {
  let h = 0;
  for (let i = 0; i < instanceId.length; i++) {
    h = (Math.imul(h, 31) + instanceId.charCodeAt(i)) >>> 0;
  }
  return h % 360;
}

function hsvToRgb(h, s, v) {
  const c = v * s;
  const hh = h / 60;
  const x = c * (1 - Math.abs((hh % 2) - 1));
  let r, g, b;
  if (hh < 1) [r, g, b] = [c, x, 0];
  else if (hh < 2) [r, g, b] = [x, c, 0];
  else if (hh < 3) [r, g, b] = [0, c, x];
  else if (hh < 4) [r, g, b] = [0, x, c];
  else if (hh < 5) [r, g, b] = [x, 0, c];
  else [r, g, b] = [c, 0, x];
  const m = v - c;
  return [r + m, g + m, b + m];
}

export function instanceColorHex(instanceId) {
  const [r, g, b] = hsvToRgb(instanceHue(instanceId), SATURATION, VALUE);
  const toHex = (v) => Math.round(v * 255).toString(16).padStart(2, "0");
  return `#${toHex(r)}${toHex(g)}${toHex(b)}`;
}

export function instanceColorRgba(instanceId, alpha) {
  const [r, g, b] = hsvToRgb(instanceHue(instanceId), SATURATION, VALUE);
  return `rgba(${Math.round(r * 255)}, ${Math.round(g * 255)}, ${Math.round(b * 255)}, ${alpha})`;
}
