import { useState } from "react";
import { api, type DocDetail, type Info } from "../api";
import { navigate, useLoad } from "../hooks";
import { DocList } from "./DocList";
import { DocumentDetail } from "./DocumentDetail";

export function ReviewForm({
  doc,
  info,
  onDone,
}: {
  doc: DocDetail;
  info: Info;
  onDone: () => void;
}) {
  const [label, setLabel] = useState(doc.doc_type ?? "");
  const [note, setNote] = useState("");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setSaving(true);
    setError(null);
    try {
      await api.review(doc.id, label, note);
      onDone();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
      setSaving(false);
    }
  }

  return (
    <form className="review" onSubmit={submit}>
      <h3>Your decision</h3>
      <fieldset className="types">
        <legend className="sr-only">Document type</legend>
        {info.types.map((t) => (
          <label key={t.value} className={t.value === label ? "type selected" : "type"} title={t.description}>
            <input
              type="radio"
              name="label"
              value={t.value}
              checked={t.value === label}
              onChange={() => setLabel(t.value)}
            />
            {t.value}
            {t.value === doc.doc_type && <span className="muted best-guess">(best guess)</span>}
          </label>
        ))}
      </fieldset>
      <label className="note">
        Note for the record (optional)
        <input value={note} onChange={(e) => setNote(e.target.value)} placeholder="e.g. signed letter on letterhead" />
      </label>
      {error && <p className="callout danger">{error}</p>}
      <div className="actions">
        <button className="primary" type="submit" disabled={!label || saving}>
          {saving ? "Saving…" : label === doc.doc_type ? `Confirm ${label}` : `Save as ${label}`}
        </button>
        <span className="muted">
          {info.mode === "live"
            ? "Fields are extracted for the chosen type after saving."
            : "Replay mode: the decision is saved, fields aren't extracted."}
        </span>
      </div>
    </form>
  );
}

export function ReviewPage({ info, selected }: { info: Info; selected: number | null }) {
  const queue = useLoad(api.queue, []);
  const items = queue.data ?? [];
  const id = selected ?? items[0]?.id ?? null;
  const detail = useLoad(() => (id == null ? Promise.resolve(undefined) : api.document(id)), [id]);

  function next() {
    const rest = items.filter((d) => d.id !== id);
    queue.reload();
    if (rest[0]) navigate("review", rest[0].id);
    else navigate("review");
  }

  return (
    <div className="split">
      <aside>
        <p className="muted aside-note">
          {items.length} waiting. Oldest first; each says why a person is needed.
        </p>
        <DocList
          docs={items}
          selected={id}
          onSelect={(i) => navigate("review", i)}
          showReason
          empty="Nothing to review. Documents the agent can't settle show up here."
        />
      </aside>
      <main>
        {detail.data && detail.data.status === "needs_review" ? (
          <DocumentDetail key={detail.data.id} doc={detail.data} info={info}>
            <ReviewForm key={detail.data.id} doc={detail.data} info={info} onDone={next} />
          </DocumentDetail>
        ) : detail.data ? (
          <DocumentDetail key={detail.data.id} doc={detail.data} info={info} />
        ) : (
          <div className="empty">The review queue is empty.</div>
        )}
      </main>
    </div>
  );
}
