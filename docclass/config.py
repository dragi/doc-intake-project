"""Project paths."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
DOCS_DIR = DATA_DIR / "docs"
MANIFEST_DIR = DATA_DIR / "manifests"

SEED = 42

DB_PATH = DATA_DIR / "docclass.sqlite"  # results and the review queue (not committed)
