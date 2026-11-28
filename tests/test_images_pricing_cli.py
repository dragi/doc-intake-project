import base64
import io

import pytest
from PIL import Image

from docclass.cli import main
from docclass.images import encode_image
from docclass.pricing import cost_usd


def _decode(data: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.standard_b64decode(data)))


def test_large_color_photo_is_downscaled_to_jpeg(big_color_photo):
    media_type, data = encode_image(big_color_photo, 1568)
    img = _decode(data)
    assert media_type == "image/jpeg"
    assert max(img.size) == 1568
    assert img.size[0] / img.size[1] == pytest.approx(0.5, abs=0.01)  # aspect kept


def test_small_grayscale_scan_stays_png_at_full_size(gray_page):
    media_type, data = encode_image(gray_page, 1568)
    assert media_type == "image/png"
    assert _decode(data).size == (760, 1000)


def test_cost_for_unknown_model_is_none():
    assert cost_usd("some-future-model", 100, 100) is None


def test_haiku_is_forty_times_cheaper_than_opus_on_input():
    assert cost_usd("claude-opus-5-5", 1_000_000, 0) == pytest.approx(4.0)
    assert cost_usd("claude-haiku-5-5", 1_000_000, 0) == pytest.approx(0.1)


def test_dry_run_prints_request_without_calling_api(gray_page, capsys, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert main(["classify", gray_page, "--fewshot", "0", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "model: claude-opus-5-5" in out
    assert "<image image/png" in out
    assert "Classify this document." in out


def test_missing_api_key_gives_a_clear_error(gray_page, capsys, monkeypatch, tmp_path):
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("ANTHROPIC_CONFIG_DIR", str(tmp_path / "empty-config"))
    assert main(["classify", gray_page, "--fewshot", "0"]) == 2
    assert "No valid Anthropic API key" in capsys.readouterr().err


def test_missing_file_is_reported(capsys):
    assert main(["classify", "does-not-exist.png"]) == 2
    assert "file not found" in capsys.readouterr().err
