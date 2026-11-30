import io
import json

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from docclass.api import Settings, create_app
from docclass.pipeline import PipelineResult
from docclass.store import Store
from docclass.taxonomy import DocType
from tests.conftest import message_json

RECEIPT = {
    "company": "YONG CEN ENTERPRISE", "address": "9 JALAN", "date": "2017-05-21", "time": None,
    "total": 108.0, "payment_method": None, "items": [],
}  # fmt: skip


def png_bytes(shade=255) -> bytes:
    buf = io.BytesIO()
    Image.new("L", (300, 400), color=shade).save(buf, "PNG")
    return buf.getvalue()


@pytest.fixture
def settings(tmp_path):
    return Settings(
        db_path=tmp_path / "q.sqlite", upload_dir=tmp_path / "uploads", runs_dir=tmp_path / "runs",
        fewshot=0,
    )  # fmt: skip


def finish(app):
    app.state.pool.shutdown(wait=True)


def test_upload_is_processed_in_the_background(fake_api, settings):
    fake_api.script(
        [message_json({"reasoning": "till slip", "label": "receipt", "confidence": 0.97}),
         message_json(RECEIPT)]
    )  # fmt: skip
    app = create_app(settings, client=fake_api.client)
    api = TestClient(app)
    assert api.get("/api/info").json()["mode"] == "live"

    r = api.post("/api/documents", files={"file": ("scan.png", png_bytes(), "image/png")})
    assert r.status_code == 201
    doc_id = r.json()["id"]
    finish(app)

    d = api.get(f"/api/documents/{doc_id}").json()
    assert d["status"] == "auto" and d["doc_type"] == "receipt" and d["fields"]["total"] == 108.0
    assert [s["step"] for s in d["steps"]] == ["classify", "extract"]
    assert d["steps"][0]["label"] == "receipt"  # first-pass answer kept on the step
    assert api.get(f"/api/documents/{doc_id}/image").headers["content-type"] == "image/png"

    again = api.post("/api/documents", files={"file": ("copy.png", png_bytes(), "image/png")})
    assert again.json() == {"id": doc_id, "duplicate": True}


def test_replay_mode_refuses_uploads_but_allows_reviews(settings, tmp_path):
    settings.replay = True
    store = Store(settings.db_path)
    page = tmp_path / "p.png"
    page.write_bytes(png_bytes())
    doc_id, _ = store.add(page)
    store.save_result(
        doc_id,
        PipelineResult(path=str(page), status="needs_review", doc_type=DocType.MEMO,
                       confidence=0.5, review_reason="Faded scan."),
    )  # fmt: skip
    store.close()

    api = TestClient(create_app(settings))
    assert api.get("/api/info").json()["mode"] == "replay"
    r = api.post("/api/documents", files={"file": ("scan.png", png_bytes(1), "image/png")})
    assert r.status_code == 409

    assert [d["id"] for d in api.get("/api/queue").json()] == [doc_id]
    r = api.post(f"/api/documents/{doc_id}/review", json={"label": "letter", "note": "signed"})
    assert r.status_code == 200 and r.json()["status"] == "reviewed"
    assert api.get("/api/queue").json() == []
    assert api.get(f"/api/documents/{doc_id}").json()["reviews"][0]["previous_type"] == "memo"


def test_bad_uploads_and_unknown_documents(fake_api, settings):
    api = TestClient(create_app(settings, client=fake_api.client))
    r = api.post("/api/documents", files={"file": ("x.pdf", b"%PDF", "application/pdf")})
    assert r.status_code == 415
    assert api.get("/api/documents/999").status_code == 404
    assert api.post("/api/documents/999/review", json={"label": "memo"}).status_code == 404
    assert api.post("/api/documents/1/review", json={"label": "nonsense"}).status_code == 422


def test_failed_processing_ends_as_error_not_stuck(fake_api, settings):
    fake_api.script([500])
    app = create_app(settings, client=fake_api.client)
    api = TestClient(app)
    doc_id = api.post("/api/documents", files={"file": ("s.png", png_bytes(), "image/png")}).json()[
        "id"
    ]
    finish(app)
    d = api.get(f"/api/documents/{doc_id}").json()
    assert d["status"] == "error" and "boom" in d["error"]


def test_runs_lists_finished_evals(settings):
    run = settings.runs_dir / "dev-opus-5-5-low-k1"
    run.mkdir(parents=True)
    (run / "config.json").write_text(json.dumps({"split": "dev"}))
    (run / "metrics.json").write_text(json.dumps({"accuracy": 0.9}))
    (settings.runs_dir / "unfinished").mkdir()
    api = TestClient(create_app(settings))
    [r] = api.get("/api/runs").json()
    assert r["name"] == "dev-opus-5-5-low-k1" and r["kind"] == "classification"
