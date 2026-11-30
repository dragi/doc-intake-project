import type { Status } from "../api";

const LABELS: Record<Status, string> = {
  pending: "pending",
  processing: "processing",
  classifying: "in batch",
  extracting: "in batch",
  auto: "auto-accepted",
  escalated: "resolved by agent",
  needs_review: "needs review",
  reviewed: "reviewed",
  error: "error",
};

export function StatusBadge({ status }: { status: Status }) {
  return <span className={`badge badge-${status}`}>{LABELS[status] ?? status}</span>;
}
