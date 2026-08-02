import { NoDetectionsIcon } from "./icons";

export default function NoDetectionsView({ onUploadAnother, onClose }) {
  return (
    <div className="text-center py-4">
      <div className="w-12 h-12 rounded-full bg-gray-100 border border-gray-200 text-gray-500 flex items-center justify-center mx-auto mb-3">
        <NoDetectionsIcon />
      </div>
      <p className="text-sm font-semibold text-gray-900 mb-1">No road damage detected</p>
      <p className="text-xs text-gray-500 mb-5">
        No road damages were detected in the uploaded image. Please try another image with clearer or more visible road damage.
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
          onClick={onClose}
          className="px-3 py-1.5 rounded-md text-xs font-semibold text-white bg-gray-600 hover:bg-gray-500 transition-colors"
        >
          Close
        </button>
      </div>
    </div>
  );
}
