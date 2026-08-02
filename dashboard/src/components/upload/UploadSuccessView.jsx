import { StatusIcon } from "./icons";

export default function UploadSuccessView({ onUploadAnother, onViewResults }) {
  return (
    <div className="text-center py-4">
      <div className="w-12 h-12 rounded-full bg-green-50 border border-green-200 text-green-600 flex items-center justify-center mx-auto mb-3">
        <StatusIcon kind="success" />
      </div>
      <p className="text-sm font-semibold text-gray-900 mb-1">Processing complete</p>
      <p className="text-xs text-gray-500 mb-5">
        Real detection results from the trained model are ready on the dashboard.
      </p>
      <div className="flex gap-2 justify-center">
        <button
          type="button"
          onClick={onUploadAnother}
          className="px-3 py-1.5 rounded-md text-xs font-medium text-gray-600 border border-gray-200 hover:bg-gray-50 transition-colors"
        >
          Upload another
        </button>
        <button
          type="button"
          onClick={onViewResults}
          className="px-3 py-1.5 rounded-md text-xs font-semibold text-white bg-blue-600 hover:bg-blue-500 transition-colors"
        >
          View results
        </button>
      </div>
    </div>
  );
}
