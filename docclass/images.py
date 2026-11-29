"""Turn document images into Claude image content blocks."""

from __future__ import annotations

import base64
import io
from functools import lru_cache
from pathlib import Path

from PIL import Image

from docclass.config import ROOT

# Long edge in pixels. Document type is a layout question, so 1568 px is plenty for
# classification and keeps each page around 1-1.6K image tokens. Extraction may want more.
DEFAULT_MAX_EDGE = 1568


def _encode(img: Image.Image) -> tuple[str, str]:
    """Grayscale scans stay PNG (small and lossless for text); color photos become JPEG."""
    buf = io.BytesIO()
    if img.mode in ("1", "L"):
        img.convert("L").save(buf, "PNG", optimize=True)
        media_type = "image/png"
    else:
        img.convert("RGB").save(buf, "JPEG", quality=90)
        media_type = "image/jpeg"
    return media_type, base64.standard_b64encode(buf.getvalue()).decode("ascii")


@lru_cache(maxsize=512)
def encode_image(path: str, max_edge: int = DEFAULT_MAX_EDGE) -> tuple[str, str]:
    """Downscale so the long edge is at most max_edge and return (media_type, base64)."""
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    with Image.open(p) as img:
        img.load()
    if max(img.size) > max_edge:
        img.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
    return _encode(img)


def image_block(path: str, max_edge: int = DEFAULT_MAX_EDGE) -> dict:
    media_type, data = encode_image(str(path), max_edge)
    return {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": data}}


# Fractions of the page (left, top, right, bottom) for each named region.
REGIONS: dict[str, tuple[float, float, float, float]] = {
    "full": (0, 0, 1, 1),
    "top": (0, 0, 1, 0.4),
    "middle": (0, 0.3, 1, 0.7),
    "bottom": (0, 0.6, 1, 1),
    "left": (0, 0, 0.55, 1),
    "right": (0.45, 0, 1, 1),
}


def region_block(path: str, region: str, rotate: int, max_edge: int) -> dict:
    """An image block of one region of the page, rotated clockwise by `rotate` degrees.

    Cropping before downscaling is the point: a crop of the header keeps the small print
    that a full-page image at the same size would lose.
    """
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    with Image.open(p) as img:
        img.load()
    left, top, right, bottom = REGIONS[region]
    w, h = img.size
    img = img.crop((round(left * w), round(top * h), round(right * w), round(bottom * h)))
    if rotate:
        img = img.rotate(-rotate, expand=True, fillcolor=255 if img.mode == "L" else None)
    if max(img.size) > max_edge:
        img.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
    media_type, data = _encode(img)
    return {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": data}}
