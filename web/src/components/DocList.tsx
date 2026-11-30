import { formatCost, type DocSummary } from "../api";
import { StatusBadge } from "./StatusBadge";

interface Props {
  docs: DocSummary[];
  selected: number | null;
  onSelect: (id: number) => void;
  empty: React.ReactNode;
  showReason?: boolean;
}

export function DocList({ docs, selected, onSelect, empty, showReason = false }: Props) {
  if (docs.length === 0) return <div className="empty">{empty}</div>;
  return (
    <ul className="doclist">
      {docs.map((d) => (
        <li key={d.id}>
          <button
            className={d.id === selected ? "doc selected" : "doc"}
            onClick={() => onSelect(d.id)}
            aria-current={d.id === selected}
          >
            <span className="doc-line">
              <span className="doc-type">{d.doc_type ?? "…"}</span>
              <StatusBadge status={d.status} />
            </span>
            <span className="doc-line muted">
              <span className="doc-name">{d.name}</span>
              <span>
                {d.confidence != null && d.confidence.toFixed(2)} · {formatCost(d.cost_usd)}
              </span>
            </span>
            {showReason && d.review_reason && <span className="doc-reason">{d.review_reason}</span>}
          </button>
        </li>
      ))}
    </ul>
  );
}
