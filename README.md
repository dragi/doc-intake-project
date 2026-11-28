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

## Classify a document

```bash
export ANTHROPIC_API_KEY=...        # see .env.example
docclass classify data/docs/rvl-test-0250.png
docclass classify data/docs/*.png --fewshot 1 --json > results.jsonl
docclass classify data/docs/sroie-0000.png --dry-run   # show the request, no API call
```

Each document is classified in one Claude call (`claude-opus-5-5` by default; `--model` switches it). The response comes back through **structured outputs** as `{reasoning, label, confidence}`, validated against a Pydantic model.

- **Few-shot examples** (`--fewshot K`, default 1 per type) are sent ahead of the document as labeled images.
- **Prompt caching:** the system prompt and examples are identical on every call, so they sit before a cache breakpoint. After the first call they're read from cache at a small fraction of the normal input price.
- **Effort** (`--effort`, default `low`) sets how much the model thinks before answering. Classification rarely needs more; the eval in the next milestone measures whether it does.
- **Cost tracking:** every call records tokens (including cache reads and writes), latency and dollar cost.
- **Refusal fallback:** on models that support it, a refused request is retried server-side on a fallback model instead of failing.

## Tests

```bash
pytest
```

The tests need no API key and no network: they run the real SDK against a fake HTTP transport and check the exact request body sent (schema, effort, cache breakpoints, fallbacks) and how responses, refusals and truncated outputs are handled.
