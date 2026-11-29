#!/usr/bin/env bash
# Classifier, extraction and escalation experiments on the dev split. Estimated total: about $10,
# depending on how many documents fall below the threshold.
# Each run resumes if interrupted, so rerunning this script only pays for what's missing.
set -euo pipefail

run() { docclass eval --split dev --yes "$@"; }

# 1. How many few-shot examples help? (Opus, low effort)
run --model claude-opus-5-5 --fewshot 0
run --model claude-opus-5-5 --fewshot 1
run --model claude-opus-5-5 --fewshot 3

# 2. Does a cheaper model hold up? (1 example per type)
run --model claude-sonnet-5-5 --fewshot 1
run --model claude-haiku-5-5 --fewshot 0
run --model claude-haiku-5-5 --fewshot 1
run --model claude-haiku-5-5 --fewshot 3

# 3. Does more thinking help?
run --model claude-opus-5-5 --fewshot 1 --effort medium

docclass compare runs/dev-*

# 4. Field extraction on the labeled receipts
extract() { docclass eval-extract --split dev --yes "$@"; }
extract --model claude-opus-5-5
extract --model claude-opus-5-5 --effort medium
extract --model claude-haiku-5-5

# 5. Escalation: pick the threshold from the default classifier run, then see what the
#    agent does with the documents below it. Swap BASE for the winner of step 1-3.
BASE=runs/dev-opus-5-5-low-k1
docclass threshold "$BASE" --target 0.97
THRESHOLD=${THRESHOLD:-0.85}  # set from the line above: THRESHOLD=0.9 bash scripts/experiments.sh
docclass eval-escalation "$BASE" --threshold "$THRESHOLD" --yes
