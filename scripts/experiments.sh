#!/usr/bin/env bash
# Classifier and extraction experiments on the dev split. Estimated total: about $8.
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
