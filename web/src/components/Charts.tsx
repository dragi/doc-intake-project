import { formatPct, type CoveragePoint } from "../api";

const W = 360;
const H = 220;
const PAD = { l: 40, r: 12, t: 12, b: 34 };
const x = (t: number) => PAD.l + ((t - 0.5) / 0.5) * (W - PAD.l - PAD.r);
const y = (v: number) => PAD.t + (1 - v) * (H - PAD.t - PAD.b);

/** Auto-accept curve: share of documents accepted and their accuracy, per threshold. */
export function CoverageChart({ points, threshold }: { points: CoveragePoint[]; threshold: number }) {
  const line = (pick: (p: CoveragePoint) => number | null) =>
    points
      .filter((p) => pick(p) != null)
      .map((p, i) => `${i ? "L" : "M"}${x(p.threshold).toFixed(1)},${y(pick(p)!).toFixed(1)}`)
      .join(" ");
  return (
    <figure className="chart">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Auto-accept curve">
        {[0, 0.25, 0.5, 0.75, 1].map((v) => (
          <g key={v}>
            <line className="grid" x1={PAD.l} x2={W - PAD.r} y1={y(v)} y2={y(v)} />
            <text className="tick" x={PAD.l - 6} y={y(v) + 4} textAnchor="end">
              {v * 100}%
            </text>
          </g>
        ))}
        {points.map((p) => (
          <text key={p.threshold} className="tick" x={x(p.threshold)} y={H - PAD.b + 16} textAnchor="middle">
            {p.threshold}
          </text>
        ))}
        <text className="tick" x={(W + PAD.l) / 2} y={H - 4} textAnchor="middle">
          confidence threshold
        </text>
        {threshold >= 0.5 && threshold <= 1 && (
          <line className="marker" x1={x(threshold)} x2={x(threshold)} y1={PAD.t} y2={H - PAD.b} />
        )}
        <path className="series-a" d={line((p) => p.accuracy)} />
        <path className="series-b" d={line((p) => p.coverage)} />
        {points.map((p) => (
          <g key={p.threshold}>
            {p.accuracy != null && <circle className="dot-a" cx={x(p.threshold)} cy={y(p.accuracy)} r={3} />}
            <circle className="dot-b" cx={x(p.threshold)} cy={y(p.coverage)} r={3} />
          </g>
        ))}
      </svg>
      <figcaption>
        <span className="key key-a" /> accuracy of auto-accepted docs <span className="key key-b" /> share
        auto-accepted <span className="key key-marker" /> current threshold ({threshold})
      </figcaption>
    </figure>
  );
}

export function Bar({ value, label }: { value: number | null; label?: string }) {
  return (
    <div className="bar" title={label}>
      <div className="bar-fill" style={{ width: formatPct(value ?? 0, 1) }} />
      <span className="bar-label">{formatPct(value, 1)}</span>
    </div>
  );
}
