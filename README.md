# docclass

A back-office intake pipeline built on the Claude API. It sorts incoming scanned documents into types (invoice, receipt, form, letter, memo, email, budget, resume, other) and extracts the key fields from each.

> Work in progress. Results, architecture diagram and demo come in later milestones.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Data

```bash
python -m docclass.data
```

This downloads two public datasets from Hugging Face (about 270 MB), extracts the sampled images to `data/docs/`, and writes the split manifests to `data/manifests/`.

| Source | What it provides |
|---|---|
| [RVL-CDIP](https://adamharley.com/rvl-cdip/) (100-per-class subset) | Scanned letters, forms, emails, memos, budgets, invoices, resumes, plus several classes pooled into `other` |
| [SROIE 2019](https://rrc.cvc.uab.es/?ch=13) | Scanned receipts with labeled company, date, address and total, used to score field extraction |

Each document type gets 3 few-shot examples, 10 dev documents and 25 held-out test documents, sampled with a fixed seed. RVL-CDIP's `handwritten` and `questionnaire` classes are left out because they overlap with `letter` and `form`.

The manifests are committed; the images are not. Rerunning the script reproduces the same splits.

## Tests

```bash
pytest
```
