// Types and calls for the docclass API (docclass/api.py).

export type Mode = "live" | "replay";
export type Status =
  | "pending"
  | "processing"
  | "classifying"
  | "extracting"
  | "auto"
  | "escalated"
  | "needs_review"
  | "reviewed"
  | "error";

export interface TypeInfo {
  value: string;
  description: string;
}

export interface Info {
  mode: Mode;
  sample_data: boolean;
  threshold: number;
  model: string;
  agent_model: string;
  types: TypeInfo[];
}

export interface DocSummary {
  id: number;
  name: string;
  path: string;
  status: Status;
  doc_type: string | null;
  confidence: number | null;
  review_reason: string | null;
  cost_usd: number;
  updated_at: string;
}

export interface ToolCall {
  tool: string;
  input: Record<string, unknown>;
}

export interface Verdict {
  label: string;
  confidence: number;
  reasoning: string;
}

export interface Step {
  step: "classify" | "escalate" | "extract";
  model: string | null;
  input_tokens: number | null;
  output_tokens: number | null;
  cache_read_tokens: number | null;
  cost_usd: number | null;
  latency_s?: number | null;
  batch?: boolean;
  // classify
  label?: string;
  confidence?: number;
  reasoning?: string;
  // escalate
  turns?: number;
  tool_calls?: ToolCall[];
  flagged?: boolean;
  flag_reason?: string | null;
  verdict?: Verdict | null;
  error?: string | null;
}

export interface Review {
  id: number;
  label: string;
  previous_type: string | null;
  note: string | null;
  reviewer: string | null;
  created_at: string;
}

export interface DocDetail extends DocSummary {
  reasoning: string | null;
  fields: Record<string, unknown> | null;
  error: string | null;
  steps: Step[];
  reviews: Review[];
}

export interface Summary {
  documents: Partial<Record<Status, number>>;
  steps: Record<string, { calls: number; cost_usd: number | null }>;
  total_cost_usd: number;
  open_batches: number;
}

export interface CoveragePoint {
  threshold: number;
  coverage: number;
  accuracy: number | null;
  escalated: number;
}

export interface Run {
  name: string;
  kind: "classification" | "extraction" | "escalation";
  config: Record<string, unknown>;
  metrics: Record<string, any>; // shape depends on kind; see docclass/*eval*.py
}

export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, init);
  if (!res.ok) {
    let message = res.statusText;
    try {
      const body = await res.json();
      if (typeof body.detail === "string") message = body.detail;
    } catch {
      // not JSON; keep the status text
    }
    throw new ApiError(res.status, message);
  }
  return res.json() as Promise<T>;
}

export const api = {
  info: () => request<Info>("/api/info"),
  summary: () => request<Summary>("/api/summary"),
  documents: () => request<DocSummary[]>("/api/documents"),
  queue: () => request<DocSummary[]>("/api/queue"),
  document: (id: number) => request<DocDetail>(`/api/documents/${id}`),
  imageUrl: (id: number) => `/api/documents/${id}/image`,
  runs: () => request<Run[]>("/api/runs"),
  upload: (file: File) => {
    const body = new FormData();
    body.append("file", file);
    return request<{ id: number; duplicate: boolean }>("/api/documents", {
      method: "POST",
      body,
    });
  },
  review: (id: number, label: string, note: string) =>
    request<DocSummary>(`/api/documents/${id}/review`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ label, note: note || null }),
    }),
};

export const IN_PROGRESS: Status[] = ["pending", "processing", "classifying", "extracting"];

export function formatCost(usd: number | null | undefined): string {
  if (usd == null) return "n/a";
  if (usd === 0) return "$0";
  return usd < 0.01 ? `$${usd.toFixed(4)}` : `$${usd.toFixed(3)}`;
}

export function formatPct(x: number | null | undefined, digits = 0): string {
  return x == null ? "n/a" : `${(x * 100).toFixed(digits)}%`;
}
