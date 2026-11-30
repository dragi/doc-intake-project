import { useState } from "react";
import { api, formatCost, formatPct, type Info, type Run } from "../api";
import { useLoad } from "../hooks";
import { Bar, CoverageChart } from "./Charts";

function short(model: unknown): string {
  return String(model ?? "").replace(/^claude-/, "");
}

function ClassificationRuns({ runs, info }: { runs: Run[]; info: Info }) {
  const [picked, setPicked] = useState(runs[0]?.name);
  const run = runs.find((r) => r.name === picked) ?? runs[0];
  if (!run) return null;
  const m = run.metrics;
  return (
    <section>
      <h3>Classification</h3>
      <div className="table-scroll">
        <table className="data">
          <thead>
            <tr>
              <th>Run</th>
              <th>Model</th>
              <th>Effort</th>
              <th>Examples</th>
              <th>Accuracy</th>
              <th>Macro F1</th>
              <th>ECE</th>
              <th>Cost / doc</th>
              <th>Cached</th>
              <th>p50</th>
            </tr>
          </thead>
          <tbody>
            {runs.map((r) => (
              <tr
                key={r.name}
                className={r.name === run.name ? "selected" : undefined}
                onClick={() => setPicked(r.name)}
              >
                <td>
                  <button className="link" onClick={() => setPicked(r.name)}>
                    {r.name}
                  </button>
                </td>
                <td>{short(r.config.model)}</td>
                <td>{String(r.config.effort)}</td>
                <td>{String(r.config.fewshot)}</td>
                <td>{formatPct(r.metrics.accuracy, 1)}</td>
                <td>{r.metrics.macro_f1?.toFixed(3)}</td>
                <td>{r.metrics.calibration?.ece?.toFixed(3)}</td>
                <td>{formatCost(r.metrics.cost?.per_doc_usd)}</td>
                <td>{formatPct(r.metrics.cost?.cache_read_share)}</td>
                <td>{r.metrics.latency_s?.p50?.toFixed(1)}s</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="results-detail">
        <div>
          <h4>Auto-accept curve: {run.name}</h4>
          <CoverageChart points={m.coverage ?? []} threshold={info.threshold} />
        </div>
        <div>
          <h4>Per type (F1)</h4>
          <table className="data compact">
            <tbody>
              {Object.entries((m.per_class ?? {}) as Record<string, { f1: number; support: number }>).map(
                ([label, s]) => (
                  <tr key={label}>
                    <th>{label}</th>
                    <td className="bar-cell">
                      <Bar value={s.support ? s.f1 : null} />
                    </td>
                  </tr>
                ),
              )}
            </tbody>
          </table>
          {m.top_confusions?.length > 0 && (
            <>
              <h4>Most common mix-ups</h4>
              <ul className="plain">
                {(m.top_confusions as [string, string, number][]).map(([t, p, c]) => (
                  <li key={t + p}>
                    {t} read as {p}: {c}
                  </li>
                ))}
              </ul>
            </>
          )}
        </div>
      </div>
    </section>
  );
}

function EscalationRuns({ runs }: { runs: Run[] }) {
  if (!runs.length) return null;
  return (
    <section>
      <h3>Escalation agent</h3>
      <div className="cards">
        {runs.map((r) => {
          const p = r.metrics.pipeline;
          const e = r.metrics.escalated;
          return (
            <div className="card" key={r.name}>
              <div className="card-title">{r.name}</div>
              <div className="stat-row">
                <div className="stat">
                  <div className="stat-value">{formatPct(p.automated_share)}</div>
                  <div className="stat-label">automated</div>
                </div>
                <div className="stat">
                  <div className="stat-value">{formatPct(p.automated_accuracy, 1)}</div>
                  <div className="stat-label">accuracy of those</div>
                </div>
                <div className="stat">
                  <div className="stat-value">
                    {formatPct(p.human_share)} <span className="muted">vs {formatPct(p.human_share_without_agent)}</span>
                  </div>
                  <div className="stat-label">to a person (with vs without agent)</div>
                </div>
              </div>
              <p className="muted">
                Fixed {e.fixed} first-pass mistakes, broke {e.broken} correct labels ·{" "}
                {formatCost(r.metrics.cost?.per_escalated_usd)} per escalated doc
              </p>
            </div>
          );
        })}
      </div>
    </section>
  );
}

function ExtractionRuns({ runs }: { runs: Run[] }) {
  if (!runs.length) return null;
  const fields = Object.keys(runs[0].metrics.fields ?? {});
  return (
    <section>
      <h3>Field extraction (SROIE receipts)</h3>
      <div className="table-scroll">
        <table className="data">
          <thead>
            <tr>
              <th>Run</th>
              <th>All fields right</th>
              {fields.map((f) => (
                <th key={f}>{f}</th>
              ))}
              <th>Cost / receipt</th>
            </tr>
          </thead>
          <tbody>
            {runs.map((r) => (
              <tr key={r.name}>
                <td>{r.name}</td>
                <td>{formatPct(r.metrics.all_correct, 1)}</td>
                {fields.map((f) => (
                  <td key={f}>{formatPct(r.metrics.fields?.[f]?.accuracy, 1)}</td>
                ))}
                <td>{formatCost(r.metrics.cost?.per_doc_usd)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function QueueCost() {
  const summary = useLoad(api.summary, []);
  const s = summary.data;
  if (!s) return null;
  const steps = Object.entries(s.steps);
  return (
    <section>
      <h3>Spend in this database</h3>
      <div className="stat-row">
        <div className="stat">
          <div className="stat-value">{formatCost(s.total_cost_usd)}</div>
          <div className="stat-label">total</div>
        </div>
        {steps.map(([step, v]) => (
          <div className="stat" key={step}>
            <div className="stat-value">{formatCost(v.cost_usd)}</div>
            <div className="stat-label">
              {step} ({v.calls} calls)
            </div>
          </div>
        ))}
      </div>
    </section>
  );
}

export function ResultsPage({ info }: { info: Info }) {
  const runs = useLoad(api.runs, []);
  const all = runs.data ?? [];
  const of = (kind: Run["kind"]) => all.filter((r) => r.kind === kind);
  return (
    <div className="results">
      <QueueCost />
      {runs.data && all.length === 0 && (
        <div className="empty">
          No eval runs yet. Run <code>bash scripts/experiments.sh</code> (or a single{" "}
          <code>docclass eval</code>) and they show up here.
        </div>
      )}
      <ClassificationRuns runs={of("classification")} info={info} />
      <EscalationRuns runs={of("escalation")} />
      <ExtractionRuns runs={of("extraction")} />
    </div>
  );
}
