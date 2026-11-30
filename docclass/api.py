"""HTTP API behind the React app in web/.

    docclass serve              live mode when an API key is set, replay mode otherwise
    docclass serve --replay     never call the API, even with a key

Live mode processes uploads through the real pipeline. Replay mode makes no model calls:
the app plays back the steps already stored for each document (the same rows docclass
run and docclass batch write), so the demo works without a key and costs nothing.
Uploads and extraction after review need live mode; reviews themselves work in both.

Runs locally only. There's no authentication, so don't expose it on a public address.
"""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import anthropic
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from docclass import classifier, escalation, intake, pipeline
from docclass.config import DATA_DIR, ROOT
from docclass.store import Store, file_hash
from docclass.taxonomy import DESCRIPTIONS, DocType

UPLOAD_DIR = DATA_DIR / "uploads"
WEB_DIST = ROOT / "web" / "dist"
RUNS_DIR = ROOT / "runs"
ALLOWED_TYPES = {"image/png": ".png", "image/jpeg": ".jpg", "image/tiff": ".tif"}
MAX_UPLOAD_BYTES = 20 * 1024 * 1024


@dataclass
class Settings:
    db_path: str | Path
    replay: bool = False
    threshold: float = pipeline.DEFAULT_THRESHOLD
    model: str = classifier.DEFAULT_MODEL
    agent_model: str = escalation.DEFAULT_MODEL
    fewshot: int = 1
    upload_dir: Path = UPLOAD_DIR
    runs_dir: Path = RUNS_DIR
    workers: int = 2
    # Steps finished so far for documents being processed right now, by document id.
    progress: dict[int, list[dict]] = field(default_factory=dict)


class ReviewIn(BaseModel):
    label: DocType
    note: str | None = None
    reviewer: str | None = None


def _summary(d: dict) -> dict:
    keys = ("id", "path", "status", "doc_type", "confidence", "review_reason", "cost_usd")
    return {k: d[k] for k in keys} | {"name": Path(d["path"]).name, "updated_at": d["updated_at"]}


def _load_runs(runs_dir: Path) -> list[dict]:
    """Summaries of finished eval runs, for the results page."""
    out = []
    if not runs_dir.is_dir():
        return out
    for d in sorted(runs_dir.iterdir()):
        metrics_path, config_path = d / "metrics.json", d / "config.json"
        if not (metrics_path.exists() and config_path.exists()):
            continue
        m, config = json.loads(metrics_path.read_text()), json.loads(config_path.read_text())
        kind = (
            "escalation"
            if d.name.startswith("escalate-")
            else "extraction"
            if d.name.startswith("extract-")
            else "classification"
        )
        out.append({"name": d.name, "kind": kind, "config": config, "metrics": m})
    return out


def create_app(settings: Settings, client: anthropic.Anthropic | None = None) -> FastAPI:
    """Build the app. Pass client to use a specific (or fake) Anthropic client."""
    store = Store(settings.db_path)
    # Uploads still "processing" when the server last stopped were cut off mid-run.
    for d in store.documents(["processing"]):
        r = store.load_result(d["id"])
        r.status, r.error = "error", "interrupted: the server stopped while processing"
        store.save_result(d["id"], r, [])
    lock = threading.Lock()
    pool = ThreadPoolExecutor(max_workers=settings.workers)
    state: dict[str, Any] = {"client": client}

    def get_client() -> anthropic.Anthropic | None:
        if settings.replay:
            return None
        if state["client"] is None:
            try:
                c = anthropic.Anthropic(max_retries=4)
            except anthropic.CredentialsError:
                return None
            if not (c.api_key or c.auth_token):
                return None  # no key: the SDK would only fail at the first request
            state["client"] = c
        return state["client"]

    def live() -> bool:
        return get_client() is not None

    app = FastAPI(title="docclass", docs_url="/api/docs", openapi_url="/api/openapi.json")

    @app.get("/api/info")
    def info() -> dict:
        return {
            "mode": "live" if live() else "replay",
            "sample_data": store.get_meta("sample_data") == "1",
            "threshold": settings.threshold,
            "model": settings.model,
            "agent_model": settings.agent_model,
            "types": [{"value": t.value, "description": DESCRIPTIONS[t]} for t in DocType],
        }

    @app.get("/api/summary")
    def summary() -> dict:
        return store.summary() | {"open_batches": len(store.open_batches())}

    @app.get("/api/documents")
    def documents(status: str | None = None) -> list[dict]:
        docs = store.documents(status.split(",") if status else None)
        return [_summary(d) for d in reversed(docs)]  # newest first

    @app.get("/api/queue")
    def queue() -> list[dict]:
        return [_summary(d) for d in store.review_queue()]

    def _get(doc_id: int) -> dict:
        d = store.get(doc_id)
        if d is None:
            raise HTTPException(404, f"no document {doc_id}")
        return d

    @app.get("/api/documents/{doc_id}")
    def document(doc_id: int) -> dict:
        d = _get(doc_id)
        with lock:
            in_progress = settings.progress.get(doc_id)
        d["steps"] = in_progress if in_progress is not None else store.steps(doc_id)
        d["reviews"] = store.reviews(doc_id)
        d["name"] = Path(d["path"]).name
        return d

    @app.get("/api/documents/{doc_id}/image")
    def image(doc_id: int) -> FileResponse:
        # Only files the store knows about are served, never an arbitrary path.
        path = Path(_get(doc_id)["path"])
        if not path.is_absolute():
            path = ROOT / path
        if not path.is_file():
            raise HTTPException(404, "image file is missing")
        return FileResponse(path)

    def _process(doc_id: int) -> None:
        doc = store.get(doc_id)

        def on_step(result: pipeline.PipelineResult) -> None:
            with lock:
                settings.progress[doc_id] = [dict(s) for s in result.steps]

        try:
            intake.process_document(
                get_client(), store, doc, threshold=settings.threshold, model=settings.model,
                fewshot=classifier.select_fewshot(settings.fewshot),
                agent_model=settings.agent_model, on_step=on_step,
            )  # fmt: skip
        except Exception as err:  # noqa: BLE001 - a failed upload must not stay "processing"
            result = store.load_result(doc_id)
            result.status, result.error = "error", f"{type(err).__name__}: {err}"
            store.save_result(doc_id, result, [])
        finally:
            with lock:
                settings.progress.pop(doc_id, None)

    @app.post("/api/documents", status_code=201)
    async def upload(file: UploadFile) -> dict:
        if not live():
            raise HTTPException(409, "Uploads need live mode: set ANTHROPIC_API_KEY.")
        suffix = ALLOWED_TYPES.get(file.content_type or "")
        if suffix is None:
            raise HTTPException(415, "Upload a PNG, JPEG or TIFF scan.")
        data = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "File is larger than 20 MB.")
        settings.upload_dir.mkdir(parents=True, exist_ok=True)
        tmp = settings.upload_dir / f".incoming-{threading.get_ident()}{suffix}"
        tmp.write_bytes(data)
        path = settings.upload_dir / f"{file_hash(tmp)[:16]}{suffix}"
        tmp.replace(path)
        doc_id, new = store.add(path)
        doc = store.get(doc_id)
        if new or doc["status"] == "error":
            store.set_status([doc_id], "processing")
            with lock:
                settings.progress[doc_id] = []
            pool.submit(_process, doc_id)
        return {"id": doc_id, "duplicate": not new}

    @app.post("/api/documents/{doc_id}/review")
    def review(doc_id: int, body: ReviewIn) -> dict:
        _get(doc_id)
        d = intake.review(
            get_client(), store, doc_id, body.label, note=body.note, reviewer=body.reviewer,
            model=settings.model,
        )  # fmt: skip
        return _summary(d) | {"fields": d["fields"], "error": d["error"]}

    @app.get("/api/runs")
    def runs() -> list[dict]:
        return _load_runs(settings.runs_dir)

    if WEB_DIST.is_dir():
        app.mount("/", StaticFiles(directory=WEB_DIST, html=True), name="web")

    app.state.store = store
    app.state.pool = pool
    return app
