import AnnotatedImageOverlay from "./AnnotatedImageOverlay";
import { CloseIcon } from "../common/icons";

export default function ImageLightbox({ dims, imageSrc, detections, active, onSelectDamage, onClose }) {
  return (
    <div
      className="fixed inset-0 z-[2600] bg-black/85 flex items-center justify-center p-6 sm:p-10"
      onClick={(e) => { e.stopPropagation(); onClose(); }}
    >
      <AnnotatedImageOverlay
        imageSrc={imageSrc}
        dims={dims}
        detections={detections}
        active={active}
        onSelectDamage={onSelectDamage}
        className="block rounded-lg shadow-2xl"
        style={{ maxWidth: "100%", maxHeight: "100%", width: "auto", height: "auto" }}
        onClick={(e) => e.stopPropagation()}
      />
      <button
        type="button"
        onClick={(e) => { e.stopPropagation(); onClose(); }}
        className="fixed top-4 right-4 z-[2601] text-white bg-gray-800/80 hover:bg-gray-700 rounded-full p-2 transition-colors shadow-lg"
        aria-label="Close full image"
      >
        <CloseIcon />
      </button>
    </div>
  );
}
