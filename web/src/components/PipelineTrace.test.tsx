import { act, render, screen } from "@testing-library/react";
import type { Step } from "../api";
import { PipelineTrace, traceItems } from "./PipelineTrace";

const base = { model: "claude-opus-5-5", input_tokens: 1000, output_tokens: 200, cache_read_tokens: 3000, cost_usd: 0.01 };

const escalated: Step[] = [
  { ...base, step: "classify", label: "invoice", confidence: 0.6, reasoning: "Has amounts." },
  {
    ...base,
    step: "escalate",
    turns: 3,
    tool_calls: [
      { tool: "get_page", input: { region: "top", rotate: 0 } },
      { tool: "lookup_types", input: { doc_types: ["invoice", "receipt"] } },
    ],
    flagged: false,
    verdict: { label: "receipt", confidence: 0.93, reasoning: "Till slip with change given." },
  },
  { ...base, step: "extract" },
];

test("steps flatten into a trace with one line per tool call", () => {
  const kinds = traceItems(escalated, 0.85).map((i) => i.kind);
  expect(kinds).toEqual(["classify", "route", "agent-start", "tool", "tool", "verdict", "extract"]);
});

test("shows the routing decision and what each tool did", () => {
  render(<PipelineTrace steps={escalated} threshold={0.85} status="escalated" />);
  expect(screen.getByText(/0.60 < 0.85 threshold: sent to the escalation agent/)).toBeInTheDocument();
  expect(screen.getByText(/Zoomed into the top of the page/)).toBeInTheDocument();
  expect(screen.getByText(/how to tell apart invoice \/ receipt/)).toBeInTheDocument();
  expect(screen.getByText(/Till slip with change given/)).toBeInTheDocument();
  expect(screen.getAllByText(/75% cached/)).toHaveLength(3);
});

test("confident documents are accepted without the agent", () => {
  const steps: Step[] = [{ ...base, step: "classify", label: "memo", confidence: 0.97 }];
  render(<PipelineTrace steps={steps} threshold={0.85} status="auto" />);
  expect(screen.getByText(/accepted automatically/)).toBeInTheDocument();
});

test("replay reveals the trace one line at a time, then reports the end", () => {
  vi.useFakeTimers();
  const onEnd = vi.fn();
  render(<PipelineTrace steps={escalated} threshold={0.85} status="escalated" replay onReplayEnd={onEnd} />);
  expect(screen.queryByText(/Classified as/)).not.toBeInTheDocument();
  expect(screen.getByText(/Classifying…/)).toBeInTheDocument();

  act(() => vi.advanceTimersByTime(950));
  expect(screen.getByText(/Classified as/)).toBeInTheDocument();
  expect(screen.queryByText(/Zoomed into/)).not.toBeInTheDocument();

  for (let i = 0; i < 7; i++) act(() => vi.advanceTimersByTime(950));
  expect(screen.getByText(/Extracted fields/)).toBeInTheDocument();
  expect(onEnd).toHaveBeenCalled();
  expect(screen.queryByText(/…$/)).not.toBeInTheDocument();
  vi.useRealTimers();
});

test("a document still processing shows a working indicator", () => {
  render(<PipelineTrace steps={[]} threshold={0.85} status="processing" />);
  expect(screen.getByText(/Classifying…/)).toBeInTheDocument();
});
