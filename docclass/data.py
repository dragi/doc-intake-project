"""Download the public datasets and build the fewshot / dev / test splits.

Usage:
    python -m docclass.data            # download, extract images, write manifests
    python -m docclass.data --stats    # print split counts from existing manifests

Sources:
- RVL-CDIP, 100-examples-per-class subset (jordyvl/rvl_cdip_100_examples_per_class)
- SROIE 2019 v2 scanned receipts with labeled fields (rth/sroie-2019-v2)

Splits per document type:
- fewshot: examples shown to the model in the prompt
- dev: used while iterating on prompts and thresholds
- test: held out, only used for the final reported numbers

fewshot and dev come from the RVL-CDIP train split and test from its test split, so
no image is in more than one split.
"""

from __future__ import annotations

import argparse
import io
import random
from collections import Counter, defaultdict
from collections.abc import Callable, Hashable, Iterable
from pathlib import Path
from typing import TypeVar

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image

from docclass.config import DOCS_DIR, MANIFEST_DIR, RAW_DIR, ROOT, SEED
from docclass.schemas import DocumentRecord, ReceiptFields, Split
from docclass.taxonomy import RVL_CDIP_MAP, DocType

N_FEWSHOT = 3
N_DEV = 10
N_TEST = 25

RVL_REPO = "jordyvl/rvl_cdip_100_examples_per_class"
RVL_FILES = {
    "train": "data/train-00000-of-00001-81f1d229db782541.parquet",
    "test": "data/test-00000-of-00001-d5e0db6590d27073.parquet",
}
RVL_LABELS = [
    "letter", "form", "email", "handwritten", "advertisement", "scientific report",
    "scientific publication", "specification", "file folder", "news article", "budget",
    "invoice", "presentation", "questionnaire", "resume", "memo",
]  # fmt: skip

SROIE_REPO = "rth/sroie-2019-v2"
SROIE_FILE = "data/test-00000-of-00001.parquet"

T = TypeVar("T")


def balanced_sample(
    items: Iterable[T], n: int, key: Callable[[T], Hashable], rng: random.Random
) -> list[T]:
    """Take n items, round-robin across groups so no single group dominates.

    Used for "other", which pools several RVL-CDIP classes: without this, a random
    sample could be mostly advertisements and the eval would say little about the rest.
    """
    groups: dict[Hashable, list[T]] = defaultdict(list)
    for item in items:
        groups[key(item)].append(item)
    order = sorted(groups)
    for k in order:
        rng.shuffle(groups[k])
    out: list[T] = []
    while len(out) < n and any(groups[k] for k in order):
        for k in order:
            if groups[k] and len(out) < n:
                out.append(groups[k].pop())
    if len(out) < n:
        raise ValueError(f"wanted {n} items, only {len(out)} available")
    return out


def _download(repo: str, filename: str) -> Path:
    return Path(
        hf_hub_download(repo_id=repo, filename=filename, repo_type="dataset", local_dir=RAW_DIR)
    )


def _save_image(raw: bytes, doc_id: str) -> str:
    """Write the image as PNG (Claude doesn't accept TIFF) and return its relative path."""
    out = DOCS_DIR / f"{doc_id}.png"
    if not out.exists():
        with Image.open(io.BytesIO(raw)) as img:
            img.convert("L" if img.mode in ("1", "L", "I;16") else "RGB").save(out, "PNG")
    return str(out.relative_to(ROOT))


def _rvl_rows(path: Path) -> list[tuple[int, str, DocType]]:
    """(row index, source label, our type) for every RVL-CDIP row we keep."""
    labels = pq.read_table(path, columns=["label"]).column("label").to_pylist()
    rows = []
    for i, label_id in enumerate(labels):
        source = RVL_LABELS[label_id]
        mapped = RVL_CDIP_MAP[source]
        if mapped is not None:
            rows.append((i, source, mapped))
    return rows


def _assign(
    rows: list[tuple[int, str, DocType]], sizes: list[tuple[Split, int]], rng: random.Random
) -> dict[int, tuple[Split, str, DocType]]:
    """Pick rows per type and hand them out to splits in order."""
    by_type: dict[DocType, list[tuple[int, str, DocType]]] = defaultdict(list)
    for row in rows:
        by_type[row[2]].append(row)
    total = sum(n for _, n in sizes)
    picked: dict[int, tuple[Split, str, DocType]] = {}
    for doc_type in sorted(by_type):
        sample = balanced_sample(by_type[doc_type], total, key=lambda r: r[1], rng=rng)
        start = 0
        for split, n in sizes:
            for idx, source, mapped in sample[start : start + n]:
                picked[idx] = (split, source, mapped)
            start += n
    return picked


def build_rvl(rng: random.Random) -> list[DocumentRecord]:
    records = []
    plan: dict[str, list[tuple[Split, int]]] = {
        "train": [("fewshot", N_FEWSHOT), ("dev", N_DEV)],
        "test": [("test", N_TEST)],
    }
    for hf_split, sizes in plan.items():
        path = _download(RVL_REPO, RVL_FILES[hf_split])
        picked = _assign(_rvl_rows(path), sizes, rng)
        images = pq.read_table(path, columns=["image"]).column("image")
        for idx in sorted(picked):
            split, source, mapped = picked[idx]
            doc_id = f"rvl-{hf_split}-{idx:04d}"
            records.append(
                DocumentRecord(
                    id=doc_id,
                    split=split,
                    label=mapped,
                    source="rvl_cdip",
                    source_label=source,
                    path=_save_image(images[idx].as_py()["bytes"], doc_id),
                )
            )
    return records


def build_sroie(rng: random.Random) -> list[DocumentRecord]:
    path = _download(SROIE_REPO, SROIE_FILE)
    table = pq.read_table(path, columns=["image", "objects"])
    indices = list(range(table.num_rows))
    rng.shuffle(indices)
    sizes: list[tuple[Split, int]] = [("fewshot", N_FEWSHOT), ("dev", N_DEV), ("test", N_TEST)]
    records = []
    start = 0
    for split, n in sizes:
        for idx in sorted(indices[start : start + n]):
            row = table.slice(idx, 1).to_pylist()[0]
            doc_id = f"sroie-{idx:04d}"
            records.append(
                DocumentRecord(
                    id=doc_id,
                    split=split,
                    label=DocType.RECEIPT,
                    source="sroie",
                    source_label="receipt",
                    path=_save_image(row["image"]["bytes"], doc_id),
                    fields=ReceiptFields(**row["objects"]["entities"]),
                )
            )
        start += n
    return records


def write_manifests(records: list[DocumentRecord]) -> None:
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    by_split: dict[str, list[DocumentRecord]] = defaultdict(list)
    for r in records:
        by_split[r.split].append(r)
    for split, rows in by_split.items():
        rows.sort(key=lambda r: (r.label, r.id))
        with open(MANIFEST_DIR / f"{split}.jsonl", "w") as f:
            for r in rows:
                f.write(r.model_dump_json(exclude_none=True) + "\n")


def load_manifest(split: Split) -> list[DocumentRecord]:
    with open(MANIFEST_DIR / f"{split}.jsonl") as f:
        return [DocumentRecord.model_validate_json(line) for line in f if line.strip()]


def print_stats() -> None:
    for split in ("fewshot", "dev", "test"):
        records = load_manifest(split)
        counts = Counter(r.label.value for r in records)
        detail = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
        print(f"{split:8} {len(records):4} docs  {detail}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stats", action="store_true", help="only print split counts")
    args = parser.parse_args()
    if not args.stats:
        DOCS_DIR.mkdir(parents=True, exist_ok=True)
        rng = random.Random(SEED)
        records = build_rvl(rng) + build_sroie(rng)
        write_manifests(records)
    print_stats()


if __name__ == "__main__":
    main()
