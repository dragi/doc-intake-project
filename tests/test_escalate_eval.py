import json

import pytest
from PIL import Image

from docclass import cli
from docclass.escalate_eval import EscalateConfig, run_escalate_eval, write_outputs
from docclass.metrics import Row, pick_threshold
from docclass.schemas import DocumentRecord
from docclass.taxonomy import DocType
from tests.conftest import message_json, tool_use_json


def test_pick_threshold_takes_the_lowest_that_meets_the_target():
    rows = (
        [Row("memo", "memo", 0.99)] * 8
        + [Row("memo", "letter", 0.82)]  # confident-ish mistake
        + [Row("memo", "memo", 0.75)]
        + [Row("memo", "email", 0.55)]
    )
    pick = pick_threshold(rows, target=0.95)
    assert pick["threshold"] == 0.85 and pick["accuracy"] == 1.0 and pick["escalated"] == 3
    assert pick_threshold(rows, target=0.8)["threshold"] == 0.5
    assert pick_threshold([Row("memo", "letter", 0.99)], target=0.9) is None


def base_row(doc_id, true, pred, conf):
    return {
        "id": doc_id,
        "true": true,
        "pred": pred,
        "confidence": conf,
        "reasoning": "r",
        "error": None,
    }


@pytest.fixture
def setup(tmp_path):
    docs = {}
    for doc_id, label in [("a", "memo"), ("b", "letter"), ("c", "invoice"), ("d", "email")]:
        path = tmp_path / f"{doc_id}.png"
        Image.new("L", (300, 400), color=255).save(path)
        docs[doc_id] = DocumentRecord(
            id=doc_id, split="dev", label=DocType(label), source="rvl_cdip",
            source_label=label, path=str(path),
        )  # fmt: skip
    base = [
        base_row("a", "memo", "memo", 0.99),  # auto-accepted
        base_row("b", "letter", "memo", 0.6),  # wrong, agent fixes it
        base_row("c", "invoice", "invoice", 0.7),  # right, agent flags it
        base_row("d", "email", "email", 0.97),  # auto-accepted
    ]
    return docs, base


def verdict(label, conf):
    return message_json({"reasoning": "Checked the header.", "label": label, "confidence": conf})


def test_escalation_eval_reports_the_whole_pipeline(fake_api, setup, tmp_path, monkeypatch):
    docs, base = setup
    monkeypatch.setattr("docclass.escalate_eval.load_manifest", lambda split: [])
    fake_api.script(
        [
            tool_use_json(("get_page", {"region": "top", "rotate": 0})),
            verdict("letter", 0.93),
            tool_use_json(("flag_for_review", {"reason": "Faded scan."})),
            verdict("invoice", 0.5),
        ]
    )
    config = EscalateConfig(
        base_run="dev-x", threshold=0.85, model="claude-opus-5-5", effort="medium"
    )
    run_dir = tmp_path / "esc"
    rows = run_escalate_eval(fake_api.client, config, base, docs, run_dir, workers=1)
    m = write_outputs(run_dir, config, base, rows)

    assert (
        m["escalated"]["n"] == 2 and m["escalated"]["fixed"] == 1 and m["escalated"]["broken"] == 0
    )
    assert m["resolved"] == {"n": 1, "accuracy": 1.0}
    assert m["human"] == {"n": 1, "flagged": 1, "failed": 0}
    assert m["pipeline"]["automated_share"] == 0.75
    assert m["pipeline"]["automated_accuracy"] == 1.0
    assert m["pipeline"]["human_share_without_agent"] == 0.5
    assert m["tool_calls"] == {"get_page": 1, "flag_for_review": 1}
    report = (run_dir / "report.md").read_text()
    assert "flagged: Faded scan." in report and "resolved, right" in report


def test_threshold_command_prints_the_pick(tmp_path, capsys):
    run = tmp_path / "dev-x"
    run.mkdir()
    (run / "config.json").write_text("{}")
    rows = [base_row(str(i), "memo", "memo", 0.99) for i in range(9)]
    rows.append(base_row("9", "memo", "letter", 0.65))
    (run / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert cli.main(["threshold", str(run), "--target", "0.98"]) == 0
    out = capsys.readouterr().out
    assert "pick --threshold 0.7" in out and "escalates 1" in out
