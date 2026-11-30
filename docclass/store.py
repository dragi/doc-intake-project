"""SQLite storage for intake results, the review queue and open batches.

One file (data/docclass.sqlite by default) holds:

    documents  one row per ingested file: its current status, type, fields and total cost
    steps      every model call made for a document (classify, escalate, extract), with
               tokens and cost, so any result can be traced back to how it was reached
    reviews    decisions people made on documents from the review queue
    batches    Message Batches submitted and not yet collected

A document's status moves through:

    pending ──▶ classifying ──▶ extracting ──▶ auto / escalated
       │        (batch only)    (batch only)
       ├──▶ processing (a live run in the web app) ──▶ auto / escalated / needs_review
       └──────────────────────────────────────▶ needs_review ──▶ reviewed
                                                error (retried on the next run)

Files are identified by content hash, so ingesting the same scan twice doesn't pay to
process it twice.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path

from docclass.pipeline import PipelineResult
from docclass.taxonomy import DocType

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id            INTEGER PRIMARY KEY,
    path          TEXT NOT NULL,
    sha256        TEXT NOT NULL UNIQUE,
    status        TEXT NOT NULL DEFAULT 'pending',
    route         TEXT,                -- 'auto' or 'escalated' once routed
    doc_type      TEXT,
    confidence    REAL,
    reasoning     TEXT,
    fields        TEXT,                -- JSON
    review_reason TEXT,
    error         TEXT,
    cost_usd      REAL NOT NULL DEFAULT 0,
    batch_id      TEXT,                -- the batch the document is waiting on
    added_at      TEXT NOT NULL,
    updated_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS documents_status ON documents (status);

CREATE TABLE IF NOT EXISTS steps (
    id                INTEGER PRIMARY KEY,
    document_id       INTEGER NOT NULL REFERENCES documents (id),
    step              TEXT NOT NULL,
    model             TEXT,
    input_tokens      INTEGER,
    output_tokens     INTEGER,
    cache_read_tokens INTEGER,
    cost_usd          REAL,
    batch             INTEGER NOT NULL DEFAULT 0,
    detail            TEXT,            -- JSON: tool calls, turns, latency, ...
    created_at        TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS steps_document ON steps (document_id);

CREATE TABLE IF NOT EXISTS reviews (
    id            INTEGER PRIMARY KEY,
    document_id   INTEGER NOT NULL REFERENCES documents (id),
    label         TEXT NOT NULL,
    previous_type TEXT,
    note          TEXT,
    reviewer      TEXT,
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS batches (
    id            TEXT PRIMARY KEY,
    kind          TEXT NOT NULL,       -- 'classify' or 'extract'
    request_count INTEGER NOT NULL,
    status        TEXT NOT NULL DEFAULT 'submitted',  -- 'submitted' or 'collected'
    created_at    TEXT NOT NULL,
    collected_at  TEXT
);
"""

STEP_COLUMNS = ("step", "model", "input_tokens", "output_tokens", "cache_read_tokens", "cost_usd")
FINISHED = ("auto", "escalated", "reviewed")


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def file_hash(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Store:
    """A thin wrapper over one SQLite file. Safe to share between threads."""

    def __init__(self, path: str | Path = ":memory:"):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(SCHEMA)
        self.lock = threading.Lock()

    def close(self) -> None:
        self.conn.close()

    def _read(self, sql: str, params: Sequence = ()) -> list[sqlite3.Row]:
        # One connection is shared by every thread, so reads take the lock too.
        with self.lock:
            return self.conn.execute(sql, params).fetchall()

    def _write(self, sql: str, params: Sequence = ()) -> sqlite3.Cursor:
        with self.lock, self.conn:
            return self.conn.execute(sql, params)

    # ------------------------------------------------------------ documents

    def add(self, path: str | Path) -> tuple[int, bool]:
        """Ingest a file. Returns (document id, whether it was new)."""
        digest = file_hash(path)
        row = next(iter(self._read("SELECT id FROM documents WHERE sha256 = ?", (digest,))), None)
        if row:
            return row["id"], False
        now = _now()
        cur = self._write(
            "INSERT INTO documents (path, sha256, added_at, updated_at) VALUES (?, ?, ?, ?)",
            (str(path), digest, now, now),
        )
        return cur.lastrowid, True

    def get(self, doc_id: int) -> dict | None:
        row = next(iter(self._read("SELECT * FROM documents WHERE id = ?", (doc_id,))), None)
        return _doc(row) if row else None

    def documents(self, statuses: Iterable[str] | None = None) -> list[dict]:
        if statuses is None:
            rows = self._read("SELECT * FROM documents ORDER BY id")
        else:
            statuses = list(statuses)
            marks = ",".join("?" * len(statuses))
            rows = self._read(
                f"SELECT * FROM documents WHERE status IN ({marks}) ORDER BY id", statuses
            )
        return [_doc(r) for r in rows]

    def to_process(self) -> list[dict]:
        """Documents a run should pick up: new ones and ones that failed last time."""
        return self.documents(["pending", "error"])

    def review_queue(self) -> list[dict]:
        """Documents waiting for a person, oldest first."""
        return self.documents(["needs_review"])

    def set_status(self, doc_ids: Iterable[int], status: str, batch_id: str | None = None) -> None:
        now = _now()
        with self.lock, self.conn:
            self.conn.executemany(
                "UPDATE documents SET status = ?, batch_id = ?, updated_at = ? WHERE id = ?",
                [(status, batch_id, now, i) for i in doc_ids],
            )

    def load_result(self, doc_id: int) -> PipelineResult:
        """The document's stored state as a PipelineResult, without its steps."""
        d = self.get(doc_id)
        return PipelineResult(
            path=d["path"],
            status=d["status"],
            doc_type=DocType(d["doc_type"]) if d["doc_type"] else None,
            confidence=d["confidence"],
            reasoning=d["reasoning"],
            fields=d["fields"],
            review_reason=d["review_reason"],
            error=d["error"],
            cost_usd=d["cost_usd"],
        )

    def save_result(
        self,
        doc_id: int,
        result: PipelineResult,
        new_steps: Sequence[dict] | None = None,
        *,
        route: str | None = None,
        batch: bool = False,
    ) -> None:
        """Store a document's state and append the model calls made since the last save."""
        now = _now()
        steps = result.steps if new_steps is None else new_steps
        with self.lock, self.conn:
            self.conn.execute(
                """UPDATE documents SET status = ?, doc_type = ?, confidence = ?, reasoning = ?,
                   fields = ?, review_reason = ?, error = ?, cost_usd = ?, batch_id = NULL,
                   route = COALESCE(?, route), updated_at = ? WHERE id = ?""",
                (
                    result.status,
                    result.doc_type.value if result.doc_type else None,
                    result.confidence,
                    result.reasoning,
                    json.dumps(result.fields) if result.fields is not None else None,
                    result.review_reason,
                    result.error,
                    result.cost_usd,
                    route,
                    now,
                    doc_id,
                ),
            )
            self.conn.executemany(
                f"""INSERT INTO steps (document_id, {", ".join(STEP_COLUMNS)}, batch, detail,
                    created_at) VALUES (?, {", ".join("?" * len(STEP_COLUMNS))}, ?, ?, ?)""",
                [
                    (
                        doc_id,
                        *(s.get(k) for k in STEP_COLUMNS),
                        int(s.get("batch", batch)),
                        json.dumps({k: v for k, v in s.items() if k not in STEP_COLUMNS}),
                        now,
                    )
                    for s in steps
                ],
            )

    def steps(self, doc_id: int) -> list[dict]:
        rows = self._read("SELECT * FROM steps WHERE document_id = ? ORDER BY id", (doc_id,))
        out = []
        for r in rows:
            d = dict(r)
            raw = d.pop("detail")
            detail = json.loads(raw) if raw else {}
            d["batch"] = bool(d["batch"])
            out.append(detail | d)  # same shape as PipelineResult.steps, plus row metadata
        return out

    # ------------------------------------------------------------ reviews

    def review(
        self, doc_id: int, label: DocType, *, note: str | None = None, reviewer: str | None = None
    ) -> None:
        """Record a person's decision. A changed type clears fields extracted for the old one."""
        d = self.get(doc_id)
        if d is None:
            raise KeyError(f"no document {doc_id}")
        changed = d["doc_type"] != label.value
        now = _now()
        with self.lock, self.conn:
            self.conn.execute(
                """INSERT INTO reviews (document_id, label, previous_type, note, reviewer,
                   created_at) VALUES (?, ?, ?, ?, ?, ?)""",
                (doc_id, label.value, d["doc_type"], note, reviewer, now),
            )
            self.conn.execute(
                """UPDATE documents SET status = 'reviewed', doc_type = ?, confidence = 1.0,
                   fields = CASE WHEN ? THEN NULL ELSE fields END, review_reason = NULL,
                   updated_at = ? WHERE id = ?""",
                (label.value, changed, now, doc_id),
            )

    def reviews(self, doc_id: int) -> list[dict]:
        rows = self._read("SELECT * FROM reviews WHERE document_id = ? ORDER BY id", (doc_id,))
        return [dict(r) for r in rows]

    # ------------------------------------------------------------ batches

    def add_batch(self, batch_id: str, kind: str, doc_ids: Sequence[int]) -> None:
        status = "classifying" if kind == "classify" else "extracting"
        with self.lock, self.conn:
            self.conn.execute(
                "INSERT INTO batches (id, kind, request_count, created_at) VALUES (?, ?, ?, ?)",
                (batch_id, kind, len(doc_ids), _now()),
            )
        self.set_status(doc_ids, status, batch_id)

    def open_batches(self) -> list[dict]:
        rows = self._read("SELECT * FROM batches WHERE status = 'submitted' ORDER BY created_at")
        return [dict(r) for r in rows]

    def close_batch(self, batch_id: str) -> None:
        self._write(
            "UPDATE batches SET status = 'collected', collected_at = ? WHERE id = ?",
            (_now(), batch_id),
        )

    # ------------------------------------------------------------ metadata

    def get_meta(self, key: str) -> str | None:
        rows = self._read("SELECT value FROM meta WHERE key = ?", (key,))
        return rows[0]["value"] if rows else None

    def set_meta(self, key: str, value: str) -> None:
        self._write(
            "INSERT INTO meta (key, value) VALUES (?, ?) "
            "ON CONFLICT (key) DO UPDATE SET value = excluded.value",
            (key, value),
        )

    # ------------------------------------------------------------ reporting

    def summary(self) -> dict:
        counts = dict(self._read("SELECT status, COUNT(*) FROM documents GROUP BY status"))
        by_step = {
            r["step"]: {"calls": r["calls"], "cost_usd": r["cost"]}
            for r in self._read(
                "SELECT step, COUNT(*) AS calls, SUM(cost_usd) AS cost FROM steps GROUP BY step"
            )
        }
        total = self._read("SELECT COALESCE(SUM(cost_usd), 0) FROM documents")[0][0]
        return {"documents": counts, "steps": by_step, "total_cost_usd": total}


def _doc(row: sqlite3.Row) -> dict:
    d = dict(row)
    d["fields"] = json.loads(d["fields"]) if d["fields"] else None
    return d
