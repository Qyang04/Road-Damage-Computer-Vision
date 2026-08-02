export default function GeolocationErrorToast({ message, onRetry }) {
  return (
    <div className="absolute z-[1000] bottom-4 right-16 max-w-[220px] bg-gray-900 text-white text-[11px] px-2.5 py-1.5 rounded-md shadow-lg flex items-center gap-2">
      <span>{message}</span>
      <button
        type="button"
        onClick={onRetry}
        className="shrink-0 font-semibold text-blue-300 hover:text-blue-200 underline underline-offset-2"
      >
        Retry
      </button>
    </div>
  );
}
