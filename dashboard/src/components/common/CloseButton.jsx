import { CloseIcon } from "./icons";

export default function CloseButton({ onClick, label = "Close" }) {
  return (
    <button
      type="button"
      onClick={onClick}
      className="text-gray-300 hover:text-white transition-colors"
      aria-label={label}
    >
      <CloseIcon />
    </button>
  );
}
