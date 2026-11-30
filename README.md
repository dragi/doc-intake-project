# AI Document Intake Agent

A back-office intake pipeline built on the Claude API. It sorts scanned documents into nine types (invoice, receipt, form, letter, memo, email, budget, resume, other), extracts the key fields from each, and hands documents it can't settle to a human review queue.

**Stack:** Python, Claude API (structured outputs, tool use, prompt caching, Message Batches), Pydantic, FastAPI, SQLite, React, TypeScript, Vite

> Results and the demo video are coming. Every number below the Evaluation heading will come from real runs on the held-out test set.

## How it works

```
document ──▶ classify ──▶ confidence ≥ threshold? ──yes──────────────────▶ extract ──▶ "auto"
                                  │no
                                  ▼
                         escalation agent ──▶ resolved? ──yes──▶ extract ──▶ "escalated"
                                                  │no
                                                  ▼
                                           "needs_review"
```

1. **Classify.** One Claude call returns `{reasoning, label, confidence}` through structured outputs. Labeled few-shot example images and the system prompt sit before a cache breakpoint, so they're read from cache on every call after the first.
2. **Escalate.** Documents below the confidence threshold go to an agent that takes a closer look using four tools:
   - `get_page`: zoom into a region of the page at full resolution
   - `lookup_types`: rules for telling commonly confused types apart
   - `compare_to_examples`: labeled pages of the candidate types
   - `flag_for_review`: send the document to a person with a reason

   It resolves a document only if it doesn't flag it and its confidence clears the threshold.
3. **Extract.** Each type has its own Pydantic schema, such as an invoice's vendor, dates, totals and line items. Every field is required but nullable, so the model says `null` instead of guessing. Documents in review aren't extracted, so no money is spent on fields for the wrong type.

Every model call records its tokens, cache hits, latency and dollar cost.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m docclass.data                     # download and split the datasets (~270 MB)
export ANTHROPIC_API_KEY=...                # see .env.example

docclass process data/docs/rvl-test-0250.png     # classify, escalate, extract
```

### Web app

```bash
cd web && npm install && npm run build && cd ..
docclass serve                              # http://127.0.0.1:8000
```

The React + TypeScript app has three pages:

- **Documents:** upload scans and watch each one move through the pipeline. You see the first-pass answer, every tool call the agent makes, its verdict and the extracted fields, with the cost of each step.
- **Review queue:** confirm or correct the documents the agent couldn't settle.
- **Results:** eval runs, the auto-accept curve and per-type scores.

Without an API key (or with `--replay`), the app makes no model calls. Instead it replays the stored steps for each document, so the demo is free. Run `python scripts/sample_data.py` to try the UI before you have a key. That sample data is made up, and the app labels it as such.

### Intake queue and batch mode

```bash
docclass ingest data/docs/*.png      # add to the SQLite queue (duplicates skipped by content hash)
docclass run                         # process now with live calls
docclass batch submit                # or at half price through the Message Batches API
docclass batch collect --wait
docclass queue                       # documents waiting for a person
docclass review 12 --label letter    # decide one; fields are extracted for that type
```

Every model call is logged in SQLite, so you can trace how any result was reached. Batch mode suits an overnight backlog. The escalation agent's multi-turn loop can't run in a batch, so the few unsure documents get live calls during `collect`.

## Evaluation

The data is public: [RVL-CDIP](https://adamharley.com/rvl-cdip/) scans for classification, and [SROIE 2019](https://rrc.cvc.uab.es/?ch=13) receipts, whose labeled company, date, address and total are used to score extraction. Each type gets 10 dev and 25 held-out test documents, sampled with a fixed seed. Dev is for choosing settings, and test is run once.

```bash
bash scripts/experiments.sh                          # dev sweep: models, few-shot count, effort
docclass threshold runs/dev-opus-5-5-low-k1          # pick the auto-accept threshold
docclass eval-escalation runs/dev-opus-5-5-low-k1 --threshold 0.9
docclass eval-extract --split dev
```

| Metric | Why it matters |
|---|---|
| Accuracy, per-type F1, macro F1, top confusions | Overall quality, and which types get mixed up |
| Calibration error (ECE) | Whether a stated 0.9 confidence is right 90% of the time, which the escalation step relies on |
| Auto-accept curve | Share accepted automatically, and their accuracy, at each threshold. The threshold is the lowest one that keeps accepted documents at least 97% accurate. |
| Escalation | Share automated, mistakes the agent fixed or introduced, and documents left for a person |
| Extraction | Field accuracy on receipts, compared by meaning (`21/05/2017` = `2017-05-21`) |
| Cost and latency | Cost per document, cache read share, p50 / p95 latency |

Each run asks before spending. If a run is interrupted, it resumes where it stopped.

## Tests

```bash
pytest                    # 96 tests: pipeline, agent, batches, store, API
cd web && npm test        # 7 component tests
```

The tests need no API key or network. They run the real SDK against a fake HTTP transport and check the exact requests sent, plus how refusals, truncated outputs and failures are handled.
