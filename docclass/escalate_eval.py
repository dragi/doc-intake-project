"""Measure what the escalation agent adds on top of a finished classifier run.

Takes a classification run (runs/<name>/), picks its documents below the threshold, and
runs the agent on each one with the first pass's answer as context. Documents above the
threshold keep the first pass's label, so the report can show the whole pipeline:

    auto-accepted      first pass confident, label kept
    resolved by agent  agent settled it (not flagged, confidence >= threshold)
    sent to a person   agent flagged it, stayed unsure, or failed

Runs live in runs/escalate-<base run>-t<threshold>-<model>-<effort>/ and resume like the
other evals.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import anthropic

from docclass import metrics
from docclass.config import ROOT
from docclass.data import load_manifest
from docclass.escalation import PROMPT_VERSION, SYSTEM_PROMPT, escalate, resolved
from docclass.evaluate import image_tokens
from docclass.images import DEFAULT_MAX_EDGE
from docclass.pricing import PRICES
from docclass.runner import PREDICTIONS, load_done, run_resumable
from docclass.schemas import ClassificationResult, DocumentRecord
from docclass.taxonomy import DocType

RUNS_DIR = ROOT / "runs"

# Rough per-document shape of an escalation, for the pre-run estimate only: about three
# turns, each adding a zoomed crop or a set of examples, plus medium-effort thinking.
ASSUMED_TURNS = 3
ASSUMED_TOOL_RESULT_TOKENS = 4000
ASSUMED_OUTPUT_TOKENS = 2000


@dataclass(frozen=True)
class EscalateConfig:
    base_run: str
    threshold: float
    model: str
    effort: str
    prompt_version: str = PROMPT_VERSION

    def default_name(self) -> str:
        short = self.model.removeprefix("claude-")
        return f"escalate-{self.base_run}-t{self.threshold:g}-{short}-{self.effort}"


def load_base(run_dir: Path) -> tuple[dict, list[dict]]:
    """A finished classification run's config and successful rows."""
    config = json.loads((run_dir / "config.json").read_text())
    return config, load_done(run_dir / PREDICTIONS)


def below_threshold(rows: Sequence[dict], threshold: float) -> list[dict]:
    return [r for r in rows if r["confidence"] < threshold]


def estimate_cost(config: EscalateConfig, docs: Sequence[DocumentRecord]) -> dict:
    price = PRICES[config.model]
    prefix = len(SYSTEM_PROMPT) // 4 + 1200  # system prompt plus the four tool schemas
    usd = 0.0
    for d in docs:
        page = image_tokens(d.path, DEFAULT_MAX_EDGE) + 100
        # Each turn writes what's new to the cache and reads everything before it.
        new = page + ASSUMED_TOOL_RESULT_TOKENS * (ASSUMED_TURNS - 1)
        read = sum(page + ASSUMED_TOOL_RESULT_TOKENS * i for i in range(ASSUMED_TURNS - 1))
        usd += (
            new * price.cache_write
            + (read + prefix * (ASSUMED_TURNS - 1)) * price.cache_read
            + ASSUMED_OUTPUT_TOKENS * price.output
        )
    usd += prefix * price.cache_write
    return {"docs": len(docs), "usd": usd / 1_000_000}


def run_escalate_eval(
    client: anthropic.Anthropic,
    config: EscalateConfig,
    base_rows: Sequence[dict],
    docs_by_id: dict[str, DocumentRecord],
    run_dir: Path,
    *,
    workers: int = 4,
    on_result: Callable[[dict], None] | None = None,
) -> list[dict]:
    """Escalate every base row below the threshold. Returns all escalation rows."""
    firsts = {r["id"]: r for r in below_threshold(base_rows, config.threshold)}
    examples = load_manifest("fewshot")

    def work(record: DocumentRecord) -> dict:
        base = firsts[record.id]
        first = ClassificationResult(
            reasoning=base["reasoning"], label=DocType(base["pred"]), confidence=base["confidence"]
        )
        row: dict = {
            "id": record.id,
            "true": record.label.value,
            "first_pred": base["pred"],
            "first_confidence": base["confidence"],
        }
        try:
            e = escalate(
                client, record.path, first, model=config.model, effort=config.effort,
                examples=examples,
            )  # fmt: skip
        except anthropic.APIError as err:
            return {**row, "pred": None, "confidence": None, "error": str(err)}
        verdict = e.verdict
        row.update(
            {
                "pred": verdict.label.value if verdict else None,
                "confidence": verdict.confidence if verdict else None,
                "reasoning": verdict.reasoning if verdict else None,
                "resolved": resolved(e, config.threshold),
            }
        )
        row.update({k: val for k, val in asdict(e).items() if k not in ("verdict", "extra")})
        # A model-side failure (refusal, no verdict) is a result, not a retryable error:
        # the document goes to a person, which is what the pipeline would do.
        row["agent_error"] = row.pop("error")
        row["error"] = None
        return row

    docs = [docs_by_id[i] for i in firsts]
    return run_resumable(asdict(config), docs, run_dir, work, workers=workers, on_result=on_result)


# ---------------------------------------------------------------- scoring


def _acc(rows: Sequence[dict], key: str = "pred") -> float | None:
    return sum(r[key] == r["true"] for r in rows) / len(rows) if rows else None


def score(config: EscalateConfig, base_rows: Sequence[dict], rows: Sequence[dict]) -> dict:
    errors = sum(r.get("error") is not None for r in rows)
    rows = [r for r in rows if r.get("error") is None]  # API errors are retried on rerun
    auto = [r for r in base_rows if r["confidence"] >= config.threshold]
    resolved_rows = [r for r in rows if r["resolved"]]
    human = [r for r in rows if not r["resolved"]]
    automated = len(auto) + len(resolved_rows)
    automated_correct = sum(r["pred"] == r["true"] for r in auto) + sum(
        r["pred"] == r["true"] for r in resolved_rows
    )
    n = len(base_rows)
    total_cost = sum(r.get("cost_usd") or 0 for r in rows)
    tools = Counter(c["tool"] for r in rows for c in r.get("tool_calls") or [])
    base_m = [metrics.Row(r["true"], r["pred"], r["confidence"]) for r in base_rows]
    return {
        "n": n,
        "threshold": config.threshold,
        "errors": errors,
        "first_pass_accuracy": metrics.accuracy(base_m),
        "auto": {"n": len(auto), "accuracy": _acc(auto)},
        "escalated": {
            "n": len(rows),
            "first_pass_accuracy": _acc(rows, "first_pred"),
            "agent_accuracy": _acc(rows),
            "fixed": sum(r["first_pred"] != r["true"] and r["pred"] == r["true"] for r in rows),
            "broken": sum(r["first_pred"] == r["true"] and r["pred"] != r["true"] for r in rows),
        },
        "resolved": {"n": len(resolved_rows), "accuracy": _acc(resolved_rows)},
        "human": {
            "n": len(human),
            "flagged": sum(bool(r.get("flagged")) for r in human),
            "failed": sum(bool(r.get("agent_error")) for r in human),
        },
        "pipeline": {
            "automated_share": automated / n if n else 0.0,
            "automated_accuracy": automated_correct / automated if automated else None,
            "human_share": len(human) / n if n else 0.0,
            # Without the agent, everything below the threshold would go to a person.
            "human_share_without_agent": len(rows) / n if n else 0.0,
        },
        "tool_calls": dict(tools.most_common()),
        "turns_mean": sum(r.get("turns") or 0 for r in rows) / len(rows) if rows else None,
        "cost": {
            "total_usd": total_cost,
            "per_escalated_usd": total_cost / len(rows) if rows else None,
        },
    }


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.1%}"


def report(config: EscalateConfig, m: dict, rows: Sequence[dict]) -> str:
    p, e = m["pipeline"], m["escalated"]
    lines = [
        f"# Escalation eval: {config.default_name()}",
        "",
        f"Base run `{config.base_run}`, threshold {config.threshold:g}, agent model "
        f"`{config.model}` at effort `{config.effort}`, prompt `{config.prompt_version}`.",
        "",
        f"**Automated {_pct(p['automated_share'])} of documents at "
        f"{_pct(p['automated_accuracy'])} accuracy; {_pct(p['human_share'])} went to a person "
        f"(without the agent: {_pct(p['human_share_without_agent'])}).**",
        "",
        "| Stage | Documents | Accuracy |",
        "|---|---|---|",
        f"| First pass, all documents | {m['n']} | {_pct(m['first_pass_accuracy'])} |",
        f"| Auto-accepted (confidence ≥ {config.threshold:g}) | {m['auto']['n']} | {_pct(m['auto']['accuracy'])} |",
        f"| Escalated: first-pass label | {e['n']} | {_pct(e['first_pass_accuracy'])} |",
        f"| Escalated: agent label | {e['n']} | {_pct(e['agent_accuracy'])} |",
        f"| Resolved by the agent | {m['resolved']['n']} | {_pct(m['resolved']['accuracy'])} |",
        f"| Sent to a person | {m['human']['n']} ({m['human']['flagged']} flagged, {m['human']['failed']} failed) | |",
        "",
        f"The agent fixed {e['fixed']} first-pass mistakes and broke {e['broken']} correct labels. "
        f"Mean {m['turns_mean'] or 0:.1f} turns per document; cost "
        f"${m['cost']['total_usd']:.4f} (${m['cost']['per_escalated_usd'] or 0:.4f} per "
        "escalated document).",
        "",
        "Tool calls: " + (", ".join(f"{k} {v}" for k, v in m["tool_calls"].items()) or "none"),
        "",
        "## Escalated documents",
        "",
        "| Doc | True | First pass | Agent | Outcome | Tools |",
        "|---|---|---|---|---|---|",
    ]
    for r in sorted(rows, key=lambda r: r["id"]):
        first = f"{r['first_pred']} ({r['first_confidence']:.2f})"
        agent = f"{r['pred']} ({r['confidence']:.2f})" if r["pred"] else "none"
        if r["resolved"]:
            outcome = "resolved, " + ("right" if r["pred"] == r["true"] else "WRONG")
        elif r.get("flagged"):
            outcome = f"flagged: {r.get('flag_reason')}"
        elif r.get("agent_error"):
            outcome = f"failed: {r['agent_error']}"
        else:
            outcome = "still unsure"
        tools = ", ".join(c["tool"] for c in r.get("tool_calls") or [])
        lines.append(f"| {r['id']} | {r['true']} | {first} | {agent} | {outcome} | {tools} |")
    return "\n".join(lines) + "\n"


def write_outputs(
    run_dir: Path, config: EscalateConfig, base_rows: Sequence[dict], rows: Sequence[dict]
) -> dict:
    m = score(config, base_rows, rows)
    (run_dir / "metrics.json").write_text(json.dumps(m, indent=2) + "\n")
    (run_dir / "report.md").write_text(report(config, m, rows))
    return m
