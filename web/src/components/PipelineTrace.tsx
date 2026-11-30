import { useEffect, useMemo, useState } from "react";
import { formatCost, IN_PROGRESS, type Status, type Step, type ToolCall } from "../api";

/** One line of the trace. Steps are flattened so a replay can reveal tool calls one by one. */
type Item =
  | { kind: "classify"; step: Step }
  | { kind: "route"; confidence: number; threshold: number }
  | { kind: "agent-start"; step: Step }
  | { kind: "tool"; call: ToolCall; index: number }
  | { kind: "verdict"; step: Step }
  | { kind: "extract"; step: Step };

export function traceItems(steps: Step[], threshold: number): Item[] {
  const items: Item[] = [];
  for (const step of steps) {
    if (step.step === "classify") {
      items.push({ kind: "classify", step });
      if (step.confidence != null) {
        items.push({ kind: "route", confidence: step.confidence, threshold });
      }
    } else if (step.step === "escalate") {
      items.push({ kind: "agent-start", step });
      (step.tool_calls ?? []).forEach((call, index) => items.push({ kind: "tool", call, index }));
      items.push({ kind: "verdict", step });
    } else {
      items.push({ kind: "extract", step });
    }
  }
  return items;
}

const REPLAY_MS = 900;

const TOOL_TEXT: Record<string, (input: Record<string, unknown>) => string> = {
  get_page: (i) =>
    `Zoomed into the ${i.region} of the page${Number(i.rotate) ? `, rotated ${i.rotate}°` : ""}`,
  lookup_types: (i) => `Looked up how to tell apart ${list(i.doc_types)}`,
  compare_to_examples: (i) => `Compared against example pages of ${list(i.doc_types)}`,
  flag_for_review: (i) => `Flagged for a person: “${i.reason}”`,
};

function list(v: unknown): string {
  return Array.isArray(v) ? v.join(" / ") : String(v);
}

function Meta({ step }: { step: Step }) {
  const cached = step.cache_read_tokens ?? 0;
  const prompt = (step.input_tokens ?? 0) + cached;
  const parts = [
    step.model,
    prompt > 0 && `${prompt.toLocaleString()} in`,
    step.output_tokens != null && `${step.output_tokens.toLocaleString()} out`,
    cached > 0 && `${Math.round((100 * cached) / prompt)}% cached`,
    step.latency_s != null && `${step.latency_s.toFixed(1)}s`,
    formatCost(step.cost_usd),
    step.batch && "batch (½ price)",
  ].filter(Boolean);
  return <div className="trace-meta">{parts.join(" · ")}</div>;
}

function ItemView({ item }: { item: Item }) {
  switch (item.kind) {
    case "classify":
      return (
        <>
          <div className="trace-title">
            Classified as <b>{item.step.label}</b> with confidence {item.step.confidence?.toFixed(2)}
          </div>
          {item.step.reasoning && <p className="trace-text">{item.step.reasoning}</p>}
          <Meta step={item.step} />
        </>
      );
    case "route":
      return item.confidence >= item.threshold ? (
        <div className="trace-title">
          {item.confidence.toFixed(2)} ≥ {item.threshold} threshold: accepted automatically
        </div>
      ) : (
        <div className="trace-title">
          {item.confidence.toFixed(2)} &lt; {item.threshold} threshold: sent to the escalation agent
        </div>
      );
    case "agent-start":
      return (
        <>
          <div className="trace-title">Escalation agent takes a closer look</div>
          <Meta step={item.step} />
        </>
      );
    case "tool": {
      const text = TOOL_TEXT[item.call.tool]?.(item.call.input) ?? item.call.tool;
      return (
        <div className="trace-tool">
          <code>{item.call.tool}</code> {text}
        </div>
      );
    }
    case "verdict": {
      const { verdict, flagged, flag_reason, error } = item.step;
      if (error) return <div className="trace-title danger">Agent failed: {error}</div>;
      return (
        <>
          <div className="trace-title">
            Verdict: <b>{verdict?.label}</b> with confidence {verdict?.confidence.toFixed(2)}
            {flagged && <> (flagged: {flag_reason})</>}
          </div>
          {verdict?.reasoning && <p className="trace-text">{verdict.reasoning}</p>}
        </>
      );
    }
    case "extract":
      return (
        <>
          <div className="trace-title">Extracted fields</div>
          <Meta step={item.step} />
        </>
      );
  }
}

function workingText(next: Item["kind"] | undefined, stepCount: number): string {
  // During a replay the next line is known; while live it's only known that nothing has finished.
  if (next === "classify" || (next === undefined && stepCount === 0)) return "Classifying…";
  if (next === "agent-start" || next === "tool" || next === "verdict") return "Agent working…";
  if (next === "extract") return "Extracting fields…";
  return "Working…";
}

interface Props {
  steps: Step[];
  threshold: number;
  status: Status;
  /** Start revealing items one at a time instead of showing them all. */
  replay?: boolean;
  onReplayEnd?: () => void;
}

export function PipelineTrace({ steps, threshold, status, replay = false, onReplayEnd }: Props) {
  const items = useMemo(() => traceItems(steps, threshold), [steps, threshold]);
  const [shown, setShown] = useState(replay ? 0 : items.length);

  useEffect(() => {
    setShown(replay ? 0 : items.length);
  }, [replay, items.length]);

  useEffect(() => {
    if (!replay) return;
    if (shown >= items.length) {
      onReplayEnd?.();
      return;
    }
    const t = setTimeout(() => setShown((n) => n + 1), REPLAY_MS);
    return () => clearTimeout(t);
  }, [replay, shown, items.length, onReplayEnd]);

  const working = IN_PROGRESS.includes(status) || (replay && shown < items.length);
  return (
    <ol className="trace" aria-live="polite">
      {items.slice(0, shown).map((item, i) => (
        <li key={i} className={`trace-item trace-${item.kind}`}>
          <ItemView item={item} />
        </li>
      ))}
      {working && (
        <li className="trace-item trace-working">
          <span className="spinner" aria-hidden /> {workingText(items[shown]?.kind, steps.length)}
        </li>
      )}
    </ol>
  );
}
