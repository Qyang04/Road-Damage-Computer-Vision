import { instanceColorHex, instanceColorRgba } from "../../utils/instanceColor";

export default function AnnotatedImageOverlay({
  imageSrc,
  dims,
  detections,
  active,
  onSelectDamage,
  className,
  style,
  onClick,
}) {
  if (!dims) return null;
  const viewBox = `0 0 ${dims.width} ${dims.height}`;

  const renderHitRects = () =>
    detections.map((d) => {
      const [x1, y1, x2, y2] = d.bbox ?? [0, 0, 0, 0];
      const w = Math.max(1, x2 - x1);
      const h = Math.max(1, y2 - y1);
      return (
        <rect
          key={d.id}
          x={x1}
          y={y1}
          width={w}
          height={h}
          fill="transparent"
          stroke={instanceColorHex(d.id)}
          strokeOpacity={0.9}
          strokeWidth={0.01 * Math.max(w, h) + 1.5}
          strokeLinejoin="round"
          className="cursor-pointer"
          onClick={(e) => { e.stopPropagation(); onSelectDamage(d.id); }}
        />
      );
    });

  const renderActiveMaskEmphasis = () => {
    if (!active?.maskPolygon?.length) return null;
    const fill = instanceColorRgba(active.id, 0.5);
    return (
      <g className="pointer-events-none" style={{ transition: "opacity 250ms ease" }}>
        {active.maskPolygon.map((points, i) => (
          <polygon key={i} points={points.map((p) => p.join(",")).join(" ")} fill={fill} stroke="none" />
        ))}
      </g>
    );
  };

  return (
    <svg
      viewBox={viewBox}
      width={dims.width}
      height={dims.height}
      preserveAspectRatio="xMidYMid meet"
      className={className}
      style={style}
      onClick={onClick}
    >
      <image href={imageSrc} x="0" y="0" width={dims.width} height={dims.height} />
      {renderActiveMaskEmphasis()}
      {renderHitRects()}
    </svg>
  );
}
