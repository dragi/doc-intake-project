"""Resumable, parallel runs over a list of documents.

Shared by the classification and extraction evals. A run directory holds the config
it was started with and one JSON row per finished document. Rerunning skips rows that
succeeded and retries rows that recorded an "error", so an interrupted or partly failed
run never pays twice for the same document.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from docclass.schemas import DocumentRecord

PREDICTIONS = "predictions.jsonl"


def load_done(path: Path) -> list[dict]:
    """Rows that finished without an error."""
    if not path.exists():
        return []
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return [r for r in rows if r.get("error") is None]


def check_config(run_dir: Path, config: dict) -> None:
    """Record the run's config, or refuse if the directory was used for a different one."""
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "config.json"
    if path.exists():
        saved = json.loads(path.read_text())
        if saved != config:
            raise ValueError(
                f"{run_dir} was run with a different config; pick another --name.\n"
                f"saved: {saved}\nnow:   {config}"
            )
    path.write_text(json.dumps(config, indent=2) + "\n")


def run_resumable(
    config: dict,
    docs: Sequence[DocumentRecord],
    run_dir: Path,
    work: Callable[[DocumentRecord], dict],
    *,
    workers: int = 4,
    on_result: Callable[[dict], None] | None = None,
) -> list[dict]:
    """Apply work() to every document not already done. Returns all rows.

    work() must catch its own expected failures and return a row with an "error" key.
    The first pending document runs alone so it can write the prompt cache before the
    parallel calls start; otherwise every one of them would miss.
    """
    check_config(run_dir, config)
    pred_path = run_dir / PREDICTIONS
    done = load_done(pred_path)
    done_ids = {r["id"] for r in done}
    with open(pred_path, "w") as f:  # drop old failures so they're retried cleanly
        for r in done:
            f.write(json.dumps(r) + "\n")

    pending = [d for d in docs if d.id not in done_ids]
    rows = list(done)
    lock = threading.Lock()

    def step(record: DocumentRecord) -> None:
        row = work(record)
        with lock:
            rows.append(row)
            with open(pred_path, "a") as f:
                f.write(json.dumps(row) + "\n")
        if on_result:
            on_result(row)

    if pending:
        step(pending[0])
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for future in as_completed([pool.submit(step, d) for d in pending[1:]]):
                future.result()
    return rows
