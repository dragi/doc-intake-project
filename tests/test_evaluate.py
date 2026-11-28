import json

import httpx2 as httpx
import pytest
from PIL import Image

from docclass import evaluate
from docclass.evaluate import RunConfig, compare, estimate_cost, load_done, run_eval, write_outputs
from docclass.schemas import DocumentRecord
from docclass.taxonomy import DocType
from tests.conftest import message_json

CONFIG = RunConfig(split="dev", model="claude-opus-5-5", effort="low", fewshot=0, max_edge=1568)


@pytest.fixture
def docs(tmp_path):
    out = []
    for i, label in enumerate([DocType.INVOICE, DocType.MEMO, DocType.LETTER]):
        path = tmp_path / f"d{i}.png"
        Image.new("L", (750, 1000), color=255).save(path)
        out.append(
            DocumentRecord(
                id=f"d{i}",
                split="dev",
                label=label,
                source="rvl_cdip",
                source_label=label.value,
                path=str(path),
            )
        )
    return out


def answer(label, conf=0.9):
    return message_json({"reasoning": "r", "label": label, "confidence": conf})


def scripted(fake_api, responses):
    """Make fake_api return the given responses in order (a dict, or an int status code)."""
    queue = list(responses)

    def handle(request):
        fake_api.requests.append(request)
        nxt = queue.pop(0)
        if isinstance(nxt, int):
            return httpx.Response(
                nxt, json={"type": "error", "error": {"type": "api_error", "message": "boom"}}
            )
        return httpx.Response(200, json=nxt)

    fake_api._handle = handle
    fake_api.client._client._transport = httpx.MockTransport(handle)


def test_run_scores_and_writes_outputs(fake_api, docs, tmp_path):
    scripted(fake_api, [answer("invoice", 0.95), answer("letter", 0.6), answer("letter", 0.9)])
    run_dir = tmp_path / "run"
    rows = run_eval(fake_api.client, CONFIG, docs, run_dir, workers=1)
    m = write_outputs(run_dir, CONFIG, rows)

    assert m["n"] == 3 and m["errors"] == 0
    assert m["accuracy"] == pytest.approx(2 / 3)
    assert m["top_confusions"] == [("memo", "letter", 1)]
    assert m["cost"]["total_usd"] > 0
    report = (run_dir / "report.md").read_text()
    assert "| Accuracy | 66.7% |" in report
    assert "memo | letter | 0.60" in report  # listed under mistakes
    assert json.loads((run_dir / "config.json").read_text())["model"] == "claude-opus-5-5"


def test_failed_docs_are_retried_and_finished_ones_are_not(fake_api, docs, tmp_path):
    run_dir = tmp_path / "run"
    scripted(fake_api, [answer("invoice"), 500, answer("letter")])
    rows = run_eval(fake_api.client, CONFIG, docs, run_dir, workers=1)
    assert sum(r["pred"] is None for r in rows) == 1

    scripted(fake_api, [answer("memo")])  # only one response available: the retry
    rows = run_eval(fake_api.client, CONFIG, docs, run_dir, workers=1)
    assert len(rows) == 3 and all(r["pred"] is not None for r in rows)
    assert len(load_done(run_dir / "predictions.jsonl")) == 3


def test_reusing_a_run_name_with_different_settings_is_refused(fake_api, docs, tmp_path):
    run_dir = tmp_path / "run"
    scripted(fake_api, [answer("invoice")] * 3)
    run_eval(fake_api.client, CONFIG, docs, run_dir, workers=1)
    other = RunConfig(**{**CONFIG.__dict__, "effort": "high"})
    with pytest.raises(ValueError, match="different config"):
        run_eval(fake_api.client, other, docs, run_dir, workers=1)


def test_estimate_scales_with_model_price(docs):
    opus = estimate_cost(CONFIG, docs)["usd"]
    haiku = estimate_cost(RunConfig(**{**CONFIG.__dict__, "model": "claude-haiku-5-5"}), docs)[
        "usd"
    ]
    assert opus == pytest.approx(haiku * 40, rel=0.01)


def test_image_tokens_follow_downscaling(tmp_path):
    path = tmp_path / "big.png"
    Image.new("L", (3000, 6000)).save(path)
    # downscaled to 784 x 1568 -> about 1639 tokens
    assert evaluate.image_tokens(str(path), 1568) == pytest.approx(784 * 1568 / 750, abs=2)


def test_compare_table(fake_api, docs, tmp_path):
    scripted(fake_api, [answer("invoice"), answer("memo"), answer("letter")])
    run_dir = tmp_path / "dev-opus"
    write_outputs(run_dir, CONFIG, run_eval(fake_api.client, CONFIG, docs, run_dir, workers=1))
    table = compare([run_dir])
    assert "| dev-opus | claude-opus-5-5 | low | 0 | 100.0% |" in table
