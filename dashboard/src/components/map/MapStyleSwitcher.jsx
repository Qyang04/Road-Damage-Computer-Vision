function MapIcon({ className }) {
  return (
    <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" className={className} aria-hidden="true">
      <path d="M3 6l6-2 6 2 6-2v14l-6 2-6-2-6 2V6Z" />
      <path d="M9 4v14M15 6v14" />
    </svg>
  );
}

function SatelliteIcon({ className }) {
  return (
    <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" className={className} aria-hidden="true">
      <rect x="9" y="9" width="6" height="6" rx="1" />
      <path d="M3 7v10M6 5v14M21 7v10M18 5v14" />
    </svg>
  );
}

const STYLE_OPTIONS = [
  { key: "streets-v12", label: "Street", Icon: MapIcon },
  { key: "satellite-streets-v12", label: "Satellite", Icon: SatelliteIcon },
];

export default function MapStyleSwitcher({ activeStyle, onChange }) {
  return (
    <div className="absolute top-3 right-3 z-[1000] flex bg-gray-700 rounded-lg shadow-lg p-1 gap-1">
      {STYLE_OPTIONS.map(({ key, label, Icon }) => (
        <button
          key={key}
          type="button"
          onClick={() => onChange(key)}
          className={`flex-1 flex items-center justify-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium whitespace-nowrap transition-colors ${
            activeStyle === key ? "bg-blue-600 text-white" : "text-gray-300 hover:text-white hover:bg-white/10"
          }`}
        >
          <Icon />
          {label}
        </button>
      ))}
    </div>
  );
}
