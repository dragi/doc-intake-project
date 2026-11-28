"""Score field extraction on SROIE receipts, which have labeled ground truth.

The extractor is given each document's true type, so these numbers measure extraction
alone; classification mistakes are measured separately by docclass eval.

Runs live in runs/extract-<name>/ with the same layout and resume behavior as the
classification eval.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import anthropic

from docclass import fieldscore, metrics
from docclass.config import ROOT
from docclass.evaluate import image_tokens
from docclass.extraction import PROMPT_VERSION, SYSTEM_PROMPT, extract
from docclass.llm import ModelCallError
from docclass.pricing import PRICES
from docclass.runner import run_resumable
from docclass.schemas import DocumentRecord

RUNS_DIR = ROOT / "runs"
ASSUMED_OUTPUT_TOKENS = 900  # thinking plus a receipt's fields and line items


@dataclass(frozen=True)
class ExtractConfig:
    split: str
    model: str
    effort: str
    max_edge: int
    prompt_version: str = PROMPT_VERSION

    def default_name(self) -> str:
        short = self.model.removeprefix("claude-")
        return f"extract-{self.split}-{short}-{self.effort}"


def labeled_docs(docs: Sequence[DocumentRecord]) -> list[DocumentRecord]:
    """Documents that have ground-truth fields (the SROIE receipts)."""
    return [d for d in docs if d.fields is not None]


def estimate_cost(config: ExtractConfig, docs: Sequence[DocumentRecord]) -> dict:
    price = PRICES[config.model]
    system = len(SYSTEM_PROMPT) // 4 + 400  # prompt plus the schema
    per_doc = [image_tokens(d.path, config.max_edge) + 20 for d in docs]
    n = len(docs)
    usd = (
        system * price.cache_write
        + max(n - 1, 0) * system * price.cache_read
        + sum(per_doc) * price.input
        + n * ASSUMED_OUTPUT_TOKENS * price.output
    ) / 1_000_000
    return {"docs": n, "usd": usd}


def run_extract_eval(
    client: anthropic.Anthropic,
    config: ExtractConfig,
    docs: Sequence[DocumentRecord],
    run_dir: Path,
    *,
    workers: int = 4,
    on_result: Callable[[dict], None] | None = None,
) -> list[dict]:
    def work(record: DocumentRecord) -> dict:
        truth = record.fields.model_dump()
        row: dict = {"id": record.id, "truth": truth}
        try:
            e = extract(
                client,
                record.path,
                record.label,
                model=config.model,
                effort=config.effort,
                max_edge=config.max_edge,
            )
        except (ModelCallError, anthropic.APIError) as err:
            return {**row, "error": str(err)}
        predicted = e.fields.model_dump(mode="json")
        row["predicted"] = predicted
        row["score"] = fieldscore.score_receipt(predicted, truth)
        row.update({k: v for k, v in asdict(e).items() if k not in ("fields", "doc_type")})
        return row

    return run_resumable(
        asdict(config), labeled_docs(docs), run_dir, work, workers=workers, on_result=on_result
    )


def score(rows: Sequence[dict]) -> dict:
    ok = [r for r in rows if r.get("error") is None]
    summary = fieldscore.summarize([r["score"] for r in ok])
    latencies = [r["latency_s"] for r in ok]
    total_cost = sum(r.get("cost_usd") or 0 for r in ok)
    return {
        **summary,
        "errors": len(rows) - len(ok),
        "cost": {"total_usd": total_cost, "per_doc_usd": total_cost / len(ok) if ok else None},
        "latency_s": {
            "p50": metrics.percentile(latencies, 50),
            "p95": metrics.percentile(latencies, 95),
        },
    }


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.1%}"


def report(config: ExtractConfig, m: dict, rows: Sequence[dict]) -> str:
    lines = [
        f"# Extraction eval: {config.default_name()}",
        "",
        f"SROIE receipts from the `{config.split}` split, model `{config.model}`, "
        f"effort `{config.effort}`, images up to {config.max_edge} px, prompt "
        f"`{config.prompt_version}`. The extractor is told each document is a receipt.",
        "",
        f"**{m['n']} receipts, all four fields right on {_pct(m['all_correct'])}.** "
        f"Cost ${m['cost']['total_usd']:.4f} (${m['cost']['per_doc_usd'] or 0:.4f} per receipt), "
        f"latency p50 {m['latency_s']['p50'] or 0:.1f}s, {m['errors']} errors.",
        "",
        "| Field | Exact match | Text similarity | n |",
        "|---|---|---|---|",
    ]
    for name, f in m["fields"].items():
        sim = "" if f["similarity"] is None else f"{f['similarity']:.3f}"
        lines.append(f"| {name} | {_pct(f['accuracy'])} | {sim} | {f['n']} |")

    misses = [
        (r["id"], name, r["truth"].get(name), r["predicted"].get(name))
        for r in rows
        if r.get("error") is None
        for name, ok in r["score"]["correct"].items()
        if not ok
    ]
    if misses:
        lines += [
            "",
            "## Misses",
            "",
            "| Doc | Field | Ground truth | Extracted |",
            "|---|---|---|---|",
        ]
        for doc_id, name, truth, pred in misses:
            lines.append(f"| {doc_id} | {name} | {truth} | {pred} |")
    return "\n".join(lines) + "\n"


def write_outputs(run_dir: Path, config: ExtractConfig, rows: Sequence[dict]) -> dict:
    m = score(rows)
    (run_dir / "metrics.json").write_text(json.dumps(m, indent=2) + "\n")
    (run_dir / "report.md").write_text(report(config, m, rows))
    return m
