import { useState } from "react";
import { api, formatCost, type DocDetail, type Info } from "../api";
import { FieldsTable } from "./FieldsTable";
import { PipelineTrace } from "./PipelineTrace";
import { StatusBadge } from "./StatusBadge";

interface Props {
  doc: DocDetail;
  info: Info;
  /** Replay the trace when the document is first shown (replay mode). */
  autoReplay?: boolean;
  children?: React.ReactNode;
}

export function DocumentDetail({ doc, info, autoReplay = false, children }: Props) {
  const [replaying, setReplaying] = useState(autoReplay);
  const done = !replaying;

  return (
    <div className="detail">
      <figure className="page">
        <a href={api.imageUrl(doc.id)} target="_blank" rel="noreferrer">
          <img src={api.imageUrl(doc.id)} alt={`Scan of ${doc.name}`} />
        </a>
        <figcaption>{doc.name}</figcaption>
      </figure>

      <div className="detail-body">
        <header className="detail-head">
          <div>
            <h2>{doc.doc_type ?? "Unclassified"}</h2>
            <div className="muted">
              #{doc.id} · {doc.confidence != null && `confidence ${doc.confidence.toFixed(2)} · `}
              {formatCost(doc.cost_usd)} total
            </div>
          </div>
          {done && <StatusBadge status={doc.status} />}
        </header>

        <section>
          <div className="section-head">
            <h3>Pipeline</h3>
            {doc.steps.length > 0 && (
              <button className="link" onClick={() => setReplaying(true)} disabled={replaying}>
                {replaying ? "Replaying…" : "Replay"}
              </button>
            )}
          </div>
          <PipelineTrace
            steps={doc.steps}
            threshold={info.threshold}
            status={doc.status}
            replay={replaying}
            onReplayEnd={() => setReplaying(false)}
          />
        </section>

        {done && doc.status === "needs_review" && doc.review_reason && (
          <p className="callout">Needs a person: {doc.review_reason}</p>
        )}
        {done && doc.error && <p className="callout danger">{doc.error}</p>}

        {done && doc.fields && (
          <section>
            <h3>Fields</h3>
            <FieldsTable fields={doc.fields} />
          </section>
        )}
        {done && !doc.fields && ["auto", "escalated"].includes(doc.status) && info.sample_data && (
          <p className="muted">Sample data has fields only for labeled receipts.</p>
        )}

        {done && doc.reviews.length > 0 && (
          <section>
            <h3>Reviews</h3>
            <ul className="plain">
              {doc.reviews.map((r) => (
                <li key={r.id}>
                  {r.previous_type && r.previous_type !== r.label
                    ? `Changed ${r.previous_type} → ${r.label}`
                    : `Confirmed ${r.label}`}
                  {r.note && `: “${r.note}”`}{" "}
                  <span className="muted">{new Date(r.created_at).toLocaleString()}</span>
                </li>
              ))}
            </ul>
          </section>
        )}

        {done && children}
      </div>
    </div>
  );
}
