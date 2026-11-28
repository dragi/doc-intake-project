"""Run the classifier over a labeled split and score it.

Each run lives in runs/<name>/:
    config.json        what was run (model, effort, few-shot count, prompt version)
    predictions.jsonl  one row per document, appended as results arrive
    metrics.json       computed scores
    report.md          readable summary

Runs resume: rerunning the same name skips documents that already succeeded, so an
interrupted run never pays for the same document twice. Failed documents are retried.
"""

from __future__ import annotations

import json
import math
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

import anthropic
from PIL import Image

from docclass import metrics
from docclass.classifier import (
    FEWSHOT_MAX_EDGE,
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    ClassificationError,
    classify,
    select_fewshot,
)
from docclass.config import ROOT
from docclass.pricing import PRICES
from docclass.schemas import DocumentRecord
from docclass.taxonomy import DocType

RUNS_DIR = ROOT / "runs"
LABELS = [t.value for t in DocType]

# Rough output per call at low effort: adaptive thinking plus the short JSON answer.
# Only used for the pre-run estimate; real runs record actual usage.
ASSUMED_OUTPUT_TOKENS = 400
IMAGE_TOKEN_CAP = 4784  # per-image ceiling on current high-resolution models


@dataclass(frozen=True)
class RunConfig:
    split: str
    model: str
    effort: str
    fewshot: int
    max_edge: int
    prompt_version: str = PROMPT_VERSION

    def default_name(self) -> str:
        short = self.model.removeprefix("claude-")
        return f"{self.split}-{short}-{self.effort}-k{self.fewshot}"


# ---------------------------------------------------------------- cost estimate


def image_tokens(path: str, max_edge: int) -> int:
    """Approximate image tokens: about (width * height) / 750 after downscaling."""
    p = Path(path) if Path(path).is_absolute() else ROOT / path
    with Image.open(p) as img:
        w, h = img.size
    scale = min(1.0, max_edge / max(w, h))
    return min(IMAGE_TOKEN_CAP, math.ceil(w * scale * h * scale / 750))


def estimate_cost(config: RunConfig, docs: Sequence[DocumentRecord]) -> dict:
    """Rough cost of a run, assuming the cached prefix is written once and read after."""
    price = PRICES[config.model]
    prefix = len(SYSTEM_PROMPT) // 4 + 20
    prefix += sum(
        image_tokens(r.path, FEWSHOT_MAX_EDGE) + 10 for r in select_fewshot(config.fewshot)
    )
    per_doc_input = [image_tokens(r.path, config.max_edge) + 20 for r in docs]
    n = len(docs)
    total = (
        prefix * price.cache_write
        + (n - 1) * prefix * price.cache_read
        + sum(per_doc_input) * price.input
        + n * ASSUMED_OUTPUT_TOKENS * price.output
    ) / 1_000_000
    return {"docs": n, "prefix_tokens": prefix, "usd": total}


# ---------------------------------------------------------------- running


def _row(record: DocumentRecord, c=None, error: str | None = None) -> dict:
    row: dict = {"id": record.id, "true": record.label.value, "source_label": record.source_label}
    if c is None:
        return {**row, "pred": None, "confidence": None, "error": error}
    row.update(c.result.model_dump(mode="json"))
    row["pred"] = row.pop("label")
    row.update({k: v for k, v in asdict(c).items() if k not in ("result", "extra")})
    return row


def load_done(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return [r for r in rows if r.get("pred") is not None]


def run_eval(
    client: anthropic.Anthropic,
    config: RunConfig,
    docs: Sequence[DocumentRecord],
    run_dir: Path,
    *,
    workers: int = 4,
    on_result: Callable[[dict], None] | None = None,
) -> list[dict]:
    """Classify every document not already done in run_dir. Returns all rows."""
    run_dir.mkdir(parents=True, exist_ok=True)
    config_path = run_dir / "config.json"
    if config_path.exists():
        saved = json.loads(config_path.read_text())
        if saved != asdict(config):
            raise ValueError(
                f"{run_dir} was run with a different config; pick another --name.\n"
                f"saved: {saved}\nnow:   {asdict(config)}"
            )
    config_path.write_text(json.dumps(asdict(config), indent=2) + "\n")

    pred_path = run_dir / "predictions.jsonl"
    done = load_done(pred_path)
    done_ids = {r["id"] for r in done}
    # Rewrite without old failures so they're retried cleanly.
    with open(pred_path, "w") as f:
        for r in done:
            f.write(json.dumps(r) + "\n")

    pending = [d for d in docs if d.id not in done_ids]
    fewshot = select_fewshot(config.fewshot)
    lock = threading.Lock()
    rows = list(done)

    def work(record: DocumentRecord) -> dict:
        try:
            c = classify(
                client,
                record.path,
                model=config.model,
                effort=config.effort,
                fewshot=fewshot,
                max_edge=config.max_edge,
            )
            row = _row(record, c)
        except (ClassificationError, anthropic.APIError) as e:
            row = _row(record, error=str(e))
        with lock:
            rows.append(row)
            with open(pred_path, "a") as f:
                f.write(json.dumps(row) + "\n")
        if on_result:
            on_result(row)
        return row

    if pending:
        # The first call writes the prompt cache; parallel calls before it would all miss.
        work(pending[0])
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for future in as_completed([pool.submit(work, d) for d in pending[1:]]):
                future.result()
    return rows


# ---------------------------------------------------------------- scoring


def score(rows: Sequence[dict]) -> dict:
    mrows = [metrics.Row(r["true"], r["pred"], r.get("confidence")) for r in rows]
    per_class = metrics.per_class(mrows, LABELS)
    ok = [r for r in rows if r["pred"] is not None]

    def total(key: str) -> float:
        return sum(r.get(key) or 0 for r in ok)

    prompt_tokens = total("input_tokens") + total("cache_read_tokens") + total("cache_write_tokens")
    latencies = [r["latency_s"] for r in ok]
    return {
        "n": len(rows),
        "errors": len(rows) - len(ok),
        "accuracy": metrics.accuracy(mrows),
        "macro_f1": metrics.macro_f1(per_class),
        "per_class": per_class,
        "confusion": metrics.confusion(mrows, LABELS),
        "top_confusions": metrics.top_confusions(mrows),
        "calibration": metrics.calibration(mrows),
        "coverage": metrics.coverage_curve(mrows),
        "cost": {
            "total_usd": total("cost_usd"),
            "per_doc_usd": total("cost_usd") / len(ok) if ok else None,
            "input_tokens": total("input_tokens"),
            "output_tokens": total("output_tokens"),
            "cache_read_tokens": total("cache_read_tokens"),
            "cache_write_tokens": total("cache_write_tokens"),
            "cache_read_share": total("cache_read_tokens") / prompt_tokens if prompt_tokens else 0,
        },
        "latency_s": {
            "p50": metrics.percentile(latencies, 50),
            "p95": metrics.percentile(latencies, 95),
        },
        "models_served": sorted({r["model"] for r in ok}),
    }


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.1%}"


def report(config: RunConfig, m: dict, rows: Sequence[dict]) -> str:
    lines = [
        f"# Eval: {config.default_name()}",
        "",
        f"Split `{config.split}`, model `{config.model}`, effort `{config.effort}`, "
        f"{config.fewshot} few-shot example(s) per type, prompt `{config.prompt_version}`.",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Documents | {m['n']} ({m['errors']} errors) |",
        f"| Accuracy | {_pct(m['accuracy'])} |",
        f"| Macro F1 | {m['macro_f1']:.3f} |",
        f"| Calibration error (ECE) | {m['calibration']['ece']:.3f} |",
        f"| Cost | ${m['cost']['total_usd']:.4f} total, ${m['cost']['per_doc_usd'] or 0:.5f} per doc |",
        f"| Prompt tokens read from cache | {_pct(m['cost']['cache_read_share'])} |",
        f"| Latency p50 / p95 | {m['latency_s']['p50'] or 0:.2f}s / {m['latency_s']['p95'] or 0:.2f}s |",
        "",
        "## Per type",
        "",
        "| Type | Precision | Recall | F1 | Support |",
        "|---|---|---|---|---|",
    ]
    for label, s in m["per_class"].items():
        lines.append(
            f"| {label} | {s['precision']:.2f} | {s['recall']:.2f} | {s['f1']:.2f} | {s['support']} |"
        )

    cols = [*LABELS, "error"]
    lines += ["", "## Confusion matrix (rows: true, columns: predicted)", ""]
    lines.append("| | " + " | ".join(cols) + " |")
    lines.append("|---" * (len(cols) + 1) + "|")
    for t in LABELS:
        cells = [str(m["confusion"][t][p] or "·") for p in cols]
        lines.append(f"| **{t}** | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## Auto-accept threshold",
        "",
        "If results at or above the threshold are accepted and the rest are escalated:",
        "",
        "| Threshold | Accepted | Accuracy of accepted | Escalated |",
        "|---|---|---|---|",
    ]
    for c in m["coverage"]:
        lines.append(
            f"| {c['threshold']:.2f} | {_pct(c['coverage'])} | {_pct(c['accuracy'])} | {c['escalated']} |"
        )

    mistakes = sorted(
        (r for r in rows if r["pred"] is not None and r["pred"] != r["true"]),
        key=lambda r: -(r.get("confidence") or 0),
    )
    if mistakes:
        lines += [
            "",
            "## Mistakes (most confident first)",
            "",
            "| Doc | True | Predicted | Conf | Reasoning |",
            "|---|---|---|---|---|",
        ]
        for r in mistakes[:15]:
            reason = r.get("reasoning", "").replace("|", "/").replace("\n", " ")
            lines.append(
                f"| {r['id']} | {r['true']} | {r['pred']} | {r['confidence']:.2f} | {reason} |"
            )
    failed = [r for r in rows if r["pred"] is None]
    if failed:
        lines += ["", "## Failed calls", ""] + [f"- {r['id']}: {r['error']}" for r in failed]
    return "\n".join(lines) + "\n"


def write_outputs(run_dir: Path, config: RunConfig, rows: Sequence[dict]) -> dict:
    m = score(rows)
    (run_dir / "metrics.json").write_text(json.dumps(m, indent=2) + "\n")
    (run_dir / "report.md").write_text(report(config, m, rows))
    return m


# ---------------------------------------------------------------- comparing runs


def compare(run_dirs: Sequence[Path]) -> str:
    """Markdown table comparing finished runs."""
    lines = [
        "| Run | Model | Effort | Few-shot | Accuracy | Macro F1 | ECE | $ / doc | p50 latency | Accepted @0.9 | Acc. @0.9 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for d in run_dirs:
        cfg = json.loads((d / "config.json").read_text())
        m = json.loads((d / "metrics.json").read_text())
        at90 = next(c for c in m["coverage"] if c["threshold"] == 0.9)
        lines.append(
            f"| {d.name} | {cfg['model']} | {cfg['effort']} | {cfg['fewshot']} "
            f"| {_pct(m['accuracy'])} | {m['macro_f1']:.3f} | {m['calibration']['ece']:.3f} "
            f"| ${m['cost']['per_doc_usd'] or 0:.5f} | {m['latency_s']['p50'] or 0:.2f}s "
            f"| {_pct(at90['coverage'])} | {_pct(at90['accuracy'])} |"
        )
    return "\n".join(lines)
