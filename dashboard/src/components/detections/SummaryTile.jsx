export default function SummaryTile({ label, value, valueClassName }) {
  return (
    <div className="flex flex-col items-center text-center rounded-lg bg-gray-50 border border-gray-100 px-2.5 py-2.5">
      <p className="text-[9px] font-semibold text-gray-400 uppercase tracking-wide whitespace-nowrap">{label}</p>
      <p className={`text-[14px] sm:text-[15px] font-bold mt-0.5 ${valueClassName ?? "text-gray-900"}`}>{value}</p>
    </div>
  );
}
