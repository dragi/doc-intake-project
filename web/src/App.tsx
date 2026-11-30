import { api } from "./api";
import { ProcessPage } from "./components/ProcessPage";
import { ResultsPage } from "./components/ResultsPage";
import { ReviewPage } from "./components/ReviewPage";
import { useHashRoute, useLoad } from "./hooks";

const TABS = [
  { id: "process", label: "Documents" },
  { id: "review", label: "Review queue" },
  { id: "results", label: "Results" },
] as const;

export function App() {
  const info = useLoad(api.info, []);
  const queue = useLoad(api.queue, [], 5000);
  const [page = "process", idPart] = useHashRoute();
  const selected = idPart ? Number(idPart) : null;

  if (info.error) {
    return (
      <div className="boot">
        Can't reach the API ({info.error}). Start it with <code>docclass serve</code>.
      </div>
    );
  }
  if (!info.data) return <div className="boot">Loading…</div>;
  const i = info.data;

  return (
    <>
      <header className="top">
        <div className="brand">
          docclass <span className="muted">back-office intake</span>
        </div>
        <nav>
          {TABS.map((t) => (
            <a key={t.id} href={`#/${t.id}`} className={page === t.id ? "tab active" : "tab"}>
              {t.label}
              {t.id === "review" && queue.data && queue.data.length > 0 && (
                <span className="count">{queue.data.length}</span>
              )}
            </a>
          ))}
        </nav>
        <div className={`mode mode-${i.mode}`} title={i.mode === "live" ? `${i.model}` : "No model calls"}>
          {i.mode === "live" ? "live" : "replay"}
        </div>
      </header>
      {i.sample_data && (
        <div className="banner">
          Sample data: labels come from the dataset, and confidences and costs are made up. No model was called.
          Build real results with <code>docclass run</code>.
        </div>
      )}
      <div className="page-body">
        {page === "review" ? (
          <ReviewPage info={i} selected={selected} />
        ) : page === "results" ? (
          <ResultsPage info={i} />
        ) : (
          <ProcessPage info={i} selected={selected} />
        )}
      </div>
    </>
  );
}
