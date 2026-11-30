# docclass

A back-office intake pipeline built on the Claude API. It sorts incoming scanned documents into types (invoice, receipt, form, letter, memo, email, budget, resume, other) and extracts the key fields from each.

> Work in progress. Results, the architecture diagram and the demo come in later milestones.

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
- **Effort** (`--effort`, default `low`) sets how much the model thinks before answering. Classification rarely needs more; the dev sweep measures whether it does.
- **Cost tracking:** every call records tokens (including cache reads and writes), latency and dollar cost.
- **Refusal fallback:** on models that support it, a refused request is retried server-side on a fallback model instead of failing.

## Extract fields and run the pipeline

```bash
docclass extract data/docs/sroie-0000.png --type receipt      # fields as JSON
docclass extract data/docs/sroie-0000.png --type receipt --dry-run   # show the schema
docclass process data/docs/*.png > results.jsonl              # classify, escalate, extract
docclass process data/docs/*.png --no-escalate                # unsure docs go straight to review
```

Each document type has its own Pydantic schema (invoice: vendor, number, dates, totals, line items; receipt: company, address, date, total; memo: sender, recipients, subject; and so on). Every field is required but nullable, so the model must address each one and say `null` when a field isn't on the page, rather than leaving it out or inventing a value. Dates come back as ISO dates and amounts as numbers.

Extraction sends images at up to 2576 px, the most current models accept, because it has to read small print that classification doesn't need.

`docclass process` runs the pipeline:

```
document ──▶ classify ──▶ confidence ≥ threshold? ──yes──────────────────▶ extract ──▶ "auto"
                                  │no
                                  ▼
                         escalation agent ──▶ resolved? ──yes──▶ extract ──▶ "escalated"
                                                  │no
                                                  ▼
                                           "needs_review"
```

Documents that end up in review aren't extracted, so no money is spent extracting the wrong fields for a misclassified document. Each result says why a person needs to look (`review_reason`) and keeps the agent's best guess.

## Escalation agent

The first pass sees a downscaled page once. When its confidence is below the threshold, an agent takes a second, closer look. It gets the page and the first pass's answer, and can use four tools before giving a verdict:

| Tool | What it does |
|---|---|
| `get_page(region, rotate)` | Crops part of the page (top, bottom, left half, ...) and sends it at full resolution, optionally rotated. Letterheads, memo headers and small print are often unreadable in the overview, and they usually decide the type. |
| `lookup_types(doc_types)` | Definitions of the candidate types plus written rules for telling the commonly confused pairs apart (invoice vs. receipt, memo vs. email, ...). |
| `compare_to_examples(doc_types)` | Labeled example pages of the candidate types, to compare layouts side by side. |
| `flag_for_review(reason)` | Sends the document to a person instead of guessing, with a reason for the reviewer. |

The agent ends with a structured verdict (`label`, `confidence`, `reasoning`). A document counts as resolved only if the agent didn't flag it and its confidence clears the same threshold; otherwise it goes to review.

- The loop runs on the SDK's **tool runner**, which sends tool results back to the model and stops when it answers. The turn limit is 8. Tool inputs are schema-checked (`strict`).
- It runs at **medium effort** (the first pass uses low), since these are the hard cases.
- **Caching:** the system prompt and tool definitions are cached across documents. An automatic breakpoint caches the growing conversation, so each turn reads the previous ones from cache instead of paying for them again.
- **Costs** from every turn are added into the document's total.

### Picking the threshold

```bash
docclass threshold runs/dev-opus-5-5-low-k1 --target 0.97
docclass eval-escalation runs/dev-opus-5-5-low-k1 --threshold 0.9
```

`threshold` reads a finished dev run's auto-accept curve and picks the lowest threshold whose auto-accepted documents are at least 97% accurate. The lowest such threshold accepts the most documents automatically. It chooses from a coarse grid (0.5, 0.6, ..., 0.95) on purpose, because tuning to exact confidence values on 90 documents would overfit.

`eval-escalation` runs the agent on that run's documents below the threshold and reports on the whole pipeline:

- the share automated and how accurate it is
- the share sent to a person, with and without the agent
- how many first-pass mistakes the agent fixed, and how many correct labels it broke
- which tools it used
- cost per escalated document (about $0.09 at Opus medium, estimated)

The default threshold in `pipeline.py` (0.85) is a placeholder until the dev runs are in.

## Intake queue and batch processing

Documents can also go through a persistent queue stored in SQLite (`data/docclass.sqlite`, not committed):

```bash
docclass ingest data/docs/*.png      # add files to the queue (the same file twice is skipped)
docclass run                         # process the queue now with live calls
docclass queue                       # documents waiting for a person
docclass review 12 --label letter    # decide one; fields are extracted for that type
docclass review 13                   # or accept the pipeline's best guess
docclass show 12                     # everything stored about a document
docclass status                      # counts by status and money spent
```

The database holds:

| Table | What it records |
|---|---|
| `documents` | Each document's current status, type, confidence, fields, review reason and total cost |
| `steps` | Every model call made for a document (classify, escalate, extract) with model, tokens, cost and the agent's tool calls, so any result can be traced to how it was reached |
| `reviews` | Who changed what in the review queue, and the type before the change |
| `batches` | Message Batches submitted but not yet collected |

Files are identified by content hash, so the same scan arriving twice isn't paid for twice. Documents that fail are retried on the next run.

### Batch mode (half price)

```bash
docclass batch submit                # classification requests for every pending document
docclass batch collect --wait        # wait, then route results and submit extraction
docclass batch collect --wait        # collect the extraction batch
```

The **Message Batches API** costs half as much per token. Most batches finish within an hour, and every batch finishes within 24 hours. That makes batch mode the right fit for an overnight backlog, while `docclass run` is for documents someone is waiting on. Collecting a classification batch does three things:

- stores each answer
- runs the escalation agent on documents below the threshold
- submits one extraction batch for everything that's settled

Some parts of the pipeline can't use batches:

- **The escalation agent** is a multi-turn tool loop, and a batch request is a single turn. Unsure documents are therefore escalated with normal calls during collect. They're a minority by design.
- **Refusal fallbacks** aren't accepted on batches. A refused document is marked as an error and retried on the next run.
- **Structured outputs** work in batches, but the SDK's `parse()` helper doesn't. Batch requests therefore carry the same JSON schema in `output_config.format`, and the answers are validated against the same Pydantic models.

Few-shot images repeat in every classification request, so a large queue is split across several batches to stay under the 256 MB limit. Each step's cost is recorded at the rate actually paid.

## Web app

A React + TypeScript app (`web/`) on a FastAPI backend (`docclass/api.py`). Both run locally only, and the API has no authentication.

```bash
cd web && npm install && npm run build && cd ..
docclass serve                       # http://127.0.0.1:8000
```

It has three pages:

- **Documents:** upload scans and watch each one go through the pipeline. The page shows the first-pass answer and the routing decision. For escalated documents it also shows every tool call the agent made and its verdict, then the extracted fields, with tokens, cache share, latency and cost for each step.
- **Review queue:** the documents the agent couldn't settle, oldest first, each with the reason a person is needed. Confirm the best guess or pick another type. In live mode, fields are then extracted for the chosen type.
- **Results:** the eval runs in `runs/`. It shows a comparison table, the auto-accept curve with the current threshold marked, F1 per type, the most common mix-ups, escalation and extraction results, and how much the database's processing has cost so far.

**Live and replay modes.** With `ANTHROPIC_API_KEY` set, uploads are processed for real, and the page updates as each step finishes. Without a key, or with `docclass serve --replay`, no model is ever called. The app instead plays back the steps already stored for each document, one at a time, so the demo works offline and costs nothing. Reviews work in both modes.

**Sample data.** To work on the UI before having a key:

```bash
python scripts/sample_data.py
docclass serve --replay --db data/sample.sqlite
```

The labels come from the dataset, and the confidences, tool calls and costs are made up. No model output is involved. The database is marked as sample data, and the app shows a banner saying so the whole time.

**Development:** `npm run dev` in `web/` starts Vite with hot reload and forwards `/api` to `docclass serve` on port 8000. `npm test` runs the component tests (Vitest and Testing Library), and `npm run typecheck` runs the TypeScript compiler.

## Evaluation

```bash
docclass eval --split dev --model claude-haiku-5-5 --fewshot 1   # one experiment
docclass eval --split dev --per-type 2                            # quick 18-doc smoke test
bash scripts/experiments.sh                                       # the full dev sweep
docclass compare runs/dev-*                                       # side-by-side table
```

Each run prints a cost estimate and asks before spending. Results go to `runs/<name>/`: every prediction as it arrives (`predictions.jsonl`), the scores (`metrics.json`), and a readable `report.md`. An interrupted run picks up where it stopped and only retries documents that failed.

What gets measured:

| Metric | Why it matters here |
|---|---|
| Accuracy, per-type precision / recall / F1, macro F1 | Overall quality, and which types are weak |
| Confusion matrix and top confusions | Which types get mixed up (invoice vs. receipt, memo vs. letter) |
| Calibration error (ECE) | Whether a stated 0.9 confidence really means right 90% of the time. The escalation step trusts these numbers. |
| Auto-accept curve | For each confidence threshold, the share of documents accepted automatically and how accurate those are. This is how the escalation threshold gets chosen. |
| Cost per document, cache read share, p50 / p95 latency | What it costs to run, and proof the prompt cache is working |

### Extraction

```bash
docclass eval-extract --split dev
```

SROIE receipts come with labeled company, address, date and total, so extraction is scored against them. The extractor is told the true document type, which keeps classification mistakes out of these numbers. Values are compared by meaning, not by formatting: `21/05/2017` matches `2017-05-21` and `RM 108.00` matches `108.0`. Company and address must match after ignoring case, punctuation and spacing; a similarity score shows how close the misses were. The report lists every miss next to the ground truth.

The other types have no public ground truth, so their extraction is checked by hand.

### Splits

The dev split (90 docs) is for choosing settings; the test split (225 docs) is run once with the chosen settings to produce the reported numbers.

## Tests

```bash
pytest                    # Python: pipeline, agent, batches, store, API
cd web && npm test        # React components
```

The tests need no API key and no network: they run the real SDK against a fake HTTP transport and check the exact request body sent (schema, effort, cache breakpoints, fallbacks) and how responses, refusals and truncated outputs are handled.
