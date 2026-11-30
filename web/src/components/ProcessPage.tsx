import { api, IN_PROGRESS, type Info } from "../api";
import { navigate, useLoad } from "../hooks";
import { DocList } from "./DocList";
import { DocumentDetail } from "./DocumentDetail";
import { Upload } from "./Upload";

export function ProcessPage({ info, selected }: { info: Info; selected: number | null }) {
  // In live mode, poll so uploads move through their statuses on screen.
  const docs = useLoad(api.documents, [], info.mode === "live" ? 2000 : null);
  const list = docs.data ?? [];

  const current = list.find((d) => d.id === selected);
  const busy = current ? IN_PROGRESS.includes(current.status) : false;
  const detail = useLoad(
    () => (selected == null ? Promise.resolve(undefined) : api.document(selected)),
    [selected, current?.status],
    busy ? 1000 : null,
  );

  return (
    <div className="split">
      <aside>
        <Upload
          enabled={info.mode === "live"}
          onUploaded={(id) => {
            docs.reload();
            navigate("process", id);
          }}
        />
        {docs.error && <p className="callout danger">{docs.error}</p>}
        <DocList
          docs={list}
          selected={selected}
          onSelect={(id) => navigate("process", id)}
          empty={
            <>
              No documents yet. {info.mode === "live" ? "Upload a scan, or run " : "Run "}
              <code>docclass ingest</code> and <code>docclass run</code>.
            </>
          }
        />
      </aside>
      <main>
        {detail.data ? (
          <DocumentDetail
            key={detail.data.id}
            doc={detail.data}
            info={info}
            autoReplay={info.mode === "replay"}
          />
        ) : (
          <div className="empty">Select a document to see how the pipeline handled it.</div>
        )}
      </main>
    </div>
  );
}
