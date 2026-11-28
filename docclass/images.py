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


@lru_cache(maxsize=512)
def encode_image(path: str, max_edge: int = DEFAULT_MAX_EDGE) -> tuple[str, str]:
    """Downscale so the long edge is at most max_edge and return (media_type, base64).

    Grayscale scans stay PNG (small and lossless for text); color photos become JPEG.
    """
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    with Image.open(p) as img:
        img.load()
    if max(img.size) > max_edge:
        img.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    if img.mode in ("1", "L"):
        img.convert("L").save(buf, "PNG", optimize=True)
        media_type = "image/png"
    else:
        img.convert("RGB").save(buf, "JPEG", quality=90)
        media_type = "image/jpeg"
    return media_type, base64.standard_b64encode(buf.getvalue()).decode("ascii")


def image_block(path: str, max_edge: int = DEFAULT_MAX_EDGE) -> dict:
    media_type, data = encode_image(str(path), max_edge)
    return {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": data}}
