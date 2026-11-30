"""Command-line entry point.

docclass classify data/docs/rvl-test-0250.png
docclass classify data/docs/*.png --fewshot 1 --json
docclass classify data/docs/sroie-0000.png --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import anthropic

from docclass.classifier import (
    DEFAULT_EFFORT,
    DEFAULT_MODEL,
    ClassificationError,
    build_request,
    classify,
    select_fewshot,
)
from docclass.config import DB_PATH
from docclass.data import load_manifest
from docclass.escalation import DEFAULT_EFFORT as AGENT_EFFORT
from docclass.extraction import EXTRACT_MAX_EDGE
from docclass.images import DEFAULT_MAX_EDGE
from docclass.pipeline import DEFAULT_THRESHOLD
from docclass.pricing import PRICES
from docclass.runner import load_done
from docclass.taxonomy import DocType

EFFORTS = ["low", "medium", "high", "xhigh", "max"]

NO_KEY_MESSAGE = (
    "No valid Anthropic API key. Set ANTHROPIC_API_KEY (see .env.example), "
    "or use --dry-run to see the request without sending it."
)


def _describe_request(request: dict) -> str:
    """Readable summary of a request, with image data left out."""
    lines = [f"model: {request['model']}", f"effort: {request['output_config']['effort']}"]
    if "fallbacks" in request:
        lines.append(f"fallbacks: {request['fallbacks']}")
    lines.append(f"output schema: {request['output_format'].__name__}")
    lines.append("system prompt:")
    lines += ["  " + line for line in request["system"][0]["text"].splitlines()]
    lines.append("user content:")
    for block in request["messages"][0]["content"]:
        cached = "  [cache breakpoint]" if "cache_control" in block else ""
        if block["type"] == "image":
            kb = len(block["source"]["data"]) * 3 / 4 / 1024
            lines.append(f"  <image {block['source']['media_type']}, {kb:.0f} KB>{cached}")
        else:
            lines.append(f"  {block['text']}{cached}")
    return "\n".join(lines)


def cmd_classify(args: argparse.Namespace) -> int:
    missing = [p for p in args.paths if not Path(p).is_file()]
    if missing:
        print(f"file not found: {', '.join(missing)}", file=sys.stderr)
        return 2
    fewshot = select_fewshot(args.fewshot)
    opts = dict(model=args.model, effort=args.effort, fewshot=fewshot, max_edge=args.max_edge)

    if args.dry_run:
        print(_describe_request(build_request(args.paths[0], **opts)))
        return 0

    client = _make_client()
    if client is None:
        return 2
    failures = 0
    total_cost = 0.0
    for path in args.paths:
        try:
            c = classify(client, path, **opts)
        except (anthropic.AuthenticationError, anthropic.CredentialsError):
            print(NO_KEY_MESSAGE, file=sys.stderr)
            return 2
        except TypeError as e:
            # With no credentials at all, the SDK raises TypeError when the request is built.
            if "authentication method" not in str(e):
                raise
            print(NO_KEY_MESSAGE, file=sys.stderr)
            return 2
        except (ClassificationError, anthropic.APIError) as e:
            failures += 1
            print(f"{path}: error: {e}", file=sys.stderr)
            continue
        total_cost += c.cost_usd or 0.0
        if args.json:
            row = {"path": path, **c.result.model_dump(mode="json")}
            row.update({k: v for k, v in asdict(c).items() if k not in ("result", "extra")})
            print(json.dumps(row))
        else:
            r = c.result
            cost = f"${c.cost_usd:.4f}" if c.cost_usd is not None else "n/a"
            print(f"{path}: {r.label.value} ({r.confidence:.2f})  {cost}  {r.reasoning}")
    if not args.json and len(args.paths) > 1:
        print(f"{len(args.paths) - failures}/{len(args.paths)} classified, ${total_cost:.4f}")
    return 1 if failures else 0


def _pick_docs(split: str, per_type: int | None) -> list:
    docs = load_manifest(split)
    if per_type is None:
        return docs
    picked, seen = [], Counter()
    for d in sorted(docs, key=lambda d: d.id):
        if seen[d.label] < per_type:
            picked.append(d)
            seen[d.label] += 1
    return picked


def cmd_eval(args: argparse.Namespace) -> int:
    from docclass import evaluate

    if args.model not in PRICES:
        print(f"unknown model {args.model}; known: {', '.join(PRICES)}", file=sys.stderr)
        return 2
    config = evaluate.RunConfig(
        split=args.split,
        model=args.model,
        effort=args.effort,
        fewshot=args.fewshot,
        max_edge=args.max_edge,
    )
    name = args.name or config.default_name() + (f"-n{args.per_type}" if args.per_type else "")
    run_dir = evaluate.RUNS_DIR / name
    docs = _pick_docs(args.split, args.per_type)
    pred_path = run_dir / "predictions.jsonl"
    done = {r["id"] for r in load_done(pred_path)} if pred_path.exists() else set()
    todo = [d for d in docs if d.id not in done]

    est = evaluate.estimate_cost(config, todo) if todo else {"docs": 0, "usd": 0.0}
    print(f"run: {run_dir.relative_to(evaluate.ROOT)}")
    print(f"{len(docs)} docs in {args.split}, {len(done)} already done, {len(todo)} to classify")
    if todo:
        abort = _confirm_spend(est["usd"], args.yes)
        if abort is not None:
            return abort
        client = _make_client()
        if client is None:
            return 2
        count = len(done)

        def progress(row: dict) -> None:
            nonlocal count
            count += 1
            mark = "ok" if row["pred"] == row["true"] else ("ERR" if row["pred"] is None else "x")
            print(f"  [{count}/{len(docs)}] {row['id']}: {row['pred']} ({mark})", flush=True)

        try:
            rows = evaluate.run_eval(
                client, config, docs, run_dir, workers=args.workers, on_result=progress
            )
        except (anthropic.AuthenticationError, anthropic.CredentialsError):
            print(NO_KEY_MESSAGE, file=sys.stderr)
            return 2
    else:
        rows = load_done(pred_path)

    if not rows:
        print("nothing to score")
        return 1
    m = evaluate.write_outputs(run_dir, config, rows)
    print(
        f"\naccuracy {m['accuracy']:.1%}  macro F1 {m['macro_f1']:.3f}  "
        f"ECE {m['calibration']['ece']:.3f}  cost ${m['cost']['total_usd']:.4f}  "
        f"errors {m['errors']}"
    )
    print(f"report: {(run_dir / 'report.md').relative_to(evaluate.ROOT)}")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    from docclass import evaluate

    dirs = [Path(p) for p in args.runs]
    missing = [str(d) for d in dirs if not (d / "metrics.json").exists()]
    if missing:
        print(f"no metrics.json in: {', '.join(missing)}", file=sys.stderr)
        return 2
    print(evaluate.compare(dirs))
    return 0


def cmd_extract(args: argparse.Namespace) -> int:
    from docclass import extraction

    if not Path(args.path).is_file():
        print(f"file not found: {args.path}", file=sys.stderr)
        return 2
    doc_type = DocType(args.type)
    opts = dict(model=args.model, effort=args.effort, max_edge=args.max_edge)
    if args.dry_run:
        request = extraction.build_request(args.path, doc_type, **opts)
        print(f"model: {request['model']}, effort: {args.effort}, schema: {doc_type.value}")
        print(json.dumps(request["output_format"].model_json_schema(), indent=2))
        return 0
    client = _make_client()
    if client is None:
        return 2
    try:
        e = extraction.extract(client, args.path, doc_type, **opts)
    except (anthropic.AuthenticationError, anthropic.CredentialsError):
        print(NO_KEY_MESSAGE, file=sys.stderr)
        return 2
    except (ClassificationError, anthropic.APIError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    print(json.dumps(e.fields.model_dump(mode="json"), indent=2))
    print(f"${e.cost_usd or 0:.4f}, {e.latency_s:.1f}s", file=sys.stderr)
    return 0


def cmd_process(args: argparse.Namespace) -> int:
    from docclass import pipeline

    missing = [p for p in args.paths if not Path(p).is_file()]
    if missing:
        print(f"file not found: {', '.join(missing)}", file=sys.stderr)
        return 2
    client = _make_client()
    if client is None:
        return 2
    fewshot = select_fewshot(args.fewshot)
    errors = 0
    for path in args.paths:
        try:
            r = pipeline.process(
                client,
                path,
                threshold=args.threshold,
                model=args.model,
                fewshot=fewshot,
                escalate=not args.no_escalate,
                agent_model=args.agent_model,
            )
        except (anthropic.AuthenticationError, anthropic.CredentialsError):
            print(NO_KEY_MESSAGE, file=sys.stderr)
            return 2
        errors += r.status == "error"
        print(json.dumps(r.to_dict()))
    return 1 if errors else 0


def cmd_eval_extract(args: argparse.Namespace) -> int:
    from docclass import extract_eval

    if args.model not in PRICES:
        print(f"unknown model {args.model}; known: {', '.join(PRICES)}", file=sys.stderr)
        return 2
    config = extract_eval.ExtractConfig(
        split=args.split, model=args.model, effort=args.effort, max_edge=args.max_edge
    )
    run_dir = extract_eval.RUNS_DIR / (args.name or config.default_name())
    docs = extract_eval.labeled_docs(load_manifest(args.split))
    pred_path = run_dir / "predictions.jsonl"
    done = {r["id"] for r in load_done(pred_path)}
    todo = [d for d in docs if d.id not in done]

    print(f"run: {run_dir.relative_to(extract_eval.ROOT)}")
    print(f"{len(docs)} labeled receipts in {args.split}, {len(done)} done, {len(todo)} to extract")
    if todo:
        abort = _confirm_spend(extract_eval.estimate_cost(config, todo)["usd"], args.yes)
        if abort is not None:
            return abort
        client = _make_client()
        if client is None:
            return 2

        def progress(row: dict) -> None:
            if row.get("error"):
                print(f"  {row['id']}: ERROR {row['error']}", flush=True)
            else:
                marks = " ".join(
                    f"{k}={'ok' if v else 'x'}" for k, v in row["score"]["correct"].items()
                )
                print(f"  {row['id']}: {marks}", flush=True)

        try:
            rows = extract_eval.run_extract_eval(
                client, config, docs, run_dir, workers=args.workers, on_result=progress
            )
        except (anthropic.AuthenticationError, anthropic.CredentialsError):
            print(NO_KEY_MESSAGE, file=sys.stderr)
            return 2
    else:
        rows = load_done(pred_path)
    if not rows:
        print("nothing to score")
        return 1
    m = extract_eval.write_outputs(run_dir, config, rows)
    fields = "  ".join(
        f"{k} {v['accuracy']:.0%}" for k, v in m["fields"].items() if v["accuracy"] is not None
    )
    print(
        f"\nall fields right {m['all_correct']:.1%}   {fields}   cost ${m['cost']['total_usd']:.4f}"
    )
    print(f"report: {(run_dir / 'report.md').relative_to(extract_eval.ROOT)}")
    return 0


def cmd_threshold(args: argparse.Namespace) -> int:
    from docclass import metrics
    from docclass.escalate_eval import load_base

    run_dir = Path(args.run)
    if not (run_dir / "config.json").exists():
        print(f"not a run directory: {run_dir}", file=sys.stderr)
        return 2
    _, rows = load_base(run_dir)
    if not rows:
        print("the run has no finished predictions", file=sys.stderr)
        return 1
    mrows = [metrics.Row(r["true"], r["pred"], r["confidence"]) for r in rows]
    print(f"{len(rows)} documents, first-pass accuracy {metrics.accuracy(mrows):.1%}\n")
    print("threshold  auto-accepted  accuracy  escalated")
    for c in metrics.coverage_curve(mrows):
        acc = "n/a" if c["accuracy"] is None else f"{c['accuracy']:.1%}"
        print(f"{c['threshold']:>9.2f}  {c['coverage']:>13.1%}  {acc:>8}  {c['escalated']:>9}")
    pick = metrics.pick_threshold(mrows, args.target)
    if pick is None:
        print(f"\nno threshold reaches {args.target:.0%} accuracy on the auto-accepted docs")
        return 1
    print(
        f"\npick --threshold {pick['threshold']:g}: auto-accepts {pick['coverage']:.0%} of documents "
        f"at {pick['accuracy']:.1%} accuracy (target {args.target:.0%}), escalates {pick['escalated']}"
    )
    return 0


def cmd_eval_escalation(args: argparse.Namespace) -> int:
    from docclass import escalate_eval

    if args.model not in PRICES:
        print(f"unknown model {args.model}; known: {', '.join(PRICES)}", file=sys.stderr)
        return 2
    base_dir = Path(args.run)
    if not (base_dir / "config.json").exists():
        print(f"not a run directory: {base_dir}", file=sys.stderr)
        return 2
    base_config, base_rows = escalate_eval.load_base(base_dir)
    config = escalate_eval.EscalateConfig(
        base_run=base_dir.name, threshold=args.threshold, model=args.model, effort=args.effort
    )
    run_dir = escalate_eval.RUNS_DIR / (args.name or config.default_name())
    docs_by_id = {d.id: d for d in load_manifest(base_config["split"])}
    unsure = escalate_eval.below_threshold(base_rows, args.threshold)
    done = {r["id"] for r in load_done(run_dir / "predictions.jsonl")}
    todo = [docs_by_id[r["id"]] for r in unsure if r["id"] not in done]

    print(f"run: {run_dir.relative_to(escalate_eval.ROOT)}")
    print(
        f"{len(base_rows)} docs in {base_dir.name}, {len(unsure)} below {args.threshold:g}, "
        f"{len(done)} done, {len(todo)} to escalate"
    )
    if todo:
        abort = _confirm_spend(escalate_eval.estimate_cost(config, todo)["usd"], args.yes)
        if abort is not None:
            return abort
        client = _make_client()
        if client is None:
            return 2

        def progress(row: dict) -> None:
            if row.get("error"):
                print(f"  {row['id']}: ERROR {row['error']}", flush=True)
                return
            mark = "ok" if row["pred"] == row["true"] else "x"
            outcome = "resolved" if row["resolved"] else "to a person"
            print(
                f"  {row['id']}: {row['first_pred']} -> {row['pred']} ({mark}, {outcome})",
                flush=True,
            )

        try:
            rows = escalate_eval.run_escalate_eval(
                client, config, base_rows, docs_by_id, run_dir, workers=args.workers,
                on_result=progress,
            )  # fmt: skip
        except (anthropic.AuthenticationError, anthropic.CredentialsError):
            print(NO_KEY_MESSAGE, file=sys.stderr)
            return 2
    else:
        rows = load_done(run_dir / "predictions.jsonl")
    if not unsure:
        print("nothing below the threshold; nothing to escalate")
        return 0
    run_dir.mkdir(parents=True, exist_ok=True)
    m = escalate_eval.write_outputs(run_dir, config, base_rows, rows)
    p = m["pipeline"]
    acc = "n/a" if p["automated_accuracy"] is None else f"{p['automated_accuracy']:.1%}"
    print(
        f"\nautomated {p['automated_share']:.1%} at {acc} accuracy, to a person "
        f"{p['human_share']:.1%} (without agent {p['human_share_without_agent']:.1%}), "
        f"cost ${m['cost']['total_usd']:.4f}, errors {m['errors']}"
    )
    print(f"report: {(run_dir / 'report.md').relative_to(escalate_eval.ROOT)}")
    return 0


# ---------------------------------------------------------------- intake queue (SQLite)


def _store(args: argparse.Namespace):
    from docclass.store import Store

    return Store(args.db)


def cmd_ingest(args: argparse.Namespace) -> int:
    missing = [p for p in args.paths if not Path(p).is_file()]
    if missing:
        print(f"file not found: {', '.join(missing)}", file=sys.stderr)
        return 2
    store = _store(args)
    new = sum(store.add(p)[1] for p in args.paths)
    print(f"added {new} document(s), {len(args.paths) - new} already in the queue")
    print(f"{len(store.to_process())} waiting to be processed")
    return 0


def _estimate_queue(docs: list[dict], fewshot: int, model: str, batch: bool) -> float:
    from docclass import evaluate

    config = evaluate.RunConfig(
        split="queue", model=model, effort=DEFAULT_EFFORT, fewshot=fewshot,
        max_edge=DEFAULT_MAX_EDGE,
    )  # fmt: skip
    records = [_record(d) for d in docs]
    classify = evaluate.estimate_cost(config, records)["usd"]
    # Extraction runs on most documents and reads the page at higher resolution.
    price = PRICES[model]
    extract = (
        sum(
            evaluate.image_tokens(d["path"], EXTRACT_MAX_EDGE) * price.input + 900 * price.output
            for d in docs
        )
        / 1_000_000
    )
    usd = classify + extract
    return usd / 2 if batch else usd


def _record(d: dict):
    from docclass.schemas import DocumentRecord

    return DocumentRecord(
        id=str(d["id"]), split="dev", label=DocType.OTHER, source="rvl_cdip",
        source_label="", path=d["path"],
    )  # fmt: skip


def cmd_run(args: argparse.Namespace) -> int:
    from docclass import intake

    store = _store(args)
    docs = store.to_process()
    if not docs:
        print("nothing to process; add documents with docclass ingest")
        return 0
    print(f"{len(docs)} document(s) to process (live calls; see docclass batch for half price)")
    usd = _estimate_queue(docs, args.fewshot, args.model, batch=False)
    abort = _confirm_spend(usd, args.yes)
    if abort is not None:
        return abort
    client = _make_client()
    if client is None:
        return 2

    def progress(doc_id: int, r) -> None:
        kind = r.doc_type.value if r.doc_type else "?"
        extra = f" ({r.review_reason})" if r.review_reason else f" ({r.error})" if r.error else ""
        print(f"  #{doc_id} {kind}: {r.status}{extra}", flush=True)

    try:
        intake.run(
            client, store, threshold=args.threshold, model=args.model,
            fewshot=select_fewshot(args.fewshot), escalate=not args.no_escalate,
            agent_model=args.agent_model, workers=args.workers, on_result=progress,
        )  # fmt: skip
    except (anthropic.AuthenticationError, anthropic.CredentialsError):
        print(NO_KEY_MESSAGE, file=sys.stderr)
        return 2
    _print_summary(store)
    return 0


def cmd_batch_submit(args: argparse.Namespace) -> int:
    from docclass import batch

    store = _store(args)
    docs = store.to_process()
    if not docs:
        print("nothing to submit; add documents with docclass ingest")
        return 0
    print(f"{len(docs)} document(s) to classify in a batch (half price, results within 24h)")
    abort = _confirm_spend(_estimate_queue(docs, args.fewshot, args.model, batch=True), args.yes)
    if abort is not None:
        return abort
    client = _make_client()
    if client is None:
        return 2
    try:
        ids = batch.submit_classify(
            client, store, docs, model=args.model, fewshot=select_fewshot(args.fewshot)
        )
    except (anthropic.AuthenticationError, anthropic.CredentialsError):
        print(NO_KEY_MESSAGE, file=sys.stderr)
        return 2
    print(f"submitted {', '.join(ids)}; run docclass batch collect once it has ended")
    return 0


def cmd_batch_collect(args: argparse.Namespace) -> int:
    from docclass import batch

    store = _store(args)
    if not store.open_batches():
        print("no open batches")
        return 0
    client = _make_client()
    if client is None:
        return 2
    try:
        while True:
            if args.wait:
                batch.wait(client, store)
            c = batch.collect(
                client, store, threshold=args.threshold, escalate=not args.no_escalate,
                agent_model=args.agent_model,
            )  # fmt: skip
            print(
                f"collected {c['collected']} batch(es): {c['to_extract']} sent for extraction, "
                f"{c['needs_review']} to review, {c['errors']} errors; {c['waiting']} still processing"
            )
            if not (args.wait and store.open_batches()):
                break
    except (anthropic.AuthenticationError, anthropic.CredentialsError):
        print(NO_KEY_MESSAGE, file=sys.stderr)
        return 2
    _print_summary(store)
    return 0


def cmd_queue(args: argparse.Namespace) -> int:
    queue = _store(args).review_queue()
    if not queue:
        print("review queue is empty")
        return 0
    print(f"{len(queue)} document(s) waiting for review\n")
    for d in queue:
        guess = f"{d['doc_type']} ({d['confidence']:.2f})" if d["doc_type"] else "no guess"
        print(f"#{d['id']}  {d['path']}\n     best guess {guess}: {d['review_reason']}")
    return 0


def cmd_review(args: argparse.Namespace) -> int:
    from docclass import intake

    store = _store(args)
    doc = store.get(args.id)
    if doc is None:
        print(f"no document #{args.id}", file=sys.stderr)
        return 2
    label = DocType(args.label) if args.label else None
    if label is None:
        if not doc["doc_type"]:
            print("no best guess to accept; pass --label", file=sys.stderr)
            return 2
        label = DocType(doc["doc_type"])
    client = None if args.no_extract else _make_client()
    try:
        d = intake.review(
            client, store, args.id, label, note=args.note, reviewer=args.reviewer,
            extract=not args.no_extract,
        )  # fmt: skip
    except (anthropic.AuthenticationError, anthropic.CredentialsError):
        print(NO_KEY_MESSAGE, file=sys.stderr)
        return 2
    print(f"#{args.id} reviewed as {label.value}")
    if d["fields"] is not None:
        print(json.dumps(d["fields"], indent=2))
    elif d["error"]:
        print(d["error"], file=sys.stderr)
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    store = _store(args)
    doc = store.get(args.id)
    if doc is None:
        print(f"no document #{args.id}", file=sys.stderr)
        return 2
    doc["steps"] = store.steps(args.id)
    doc["reviews"] = store.reviews(args.id)
    print(json.dumps(doc, indent=2))
    return 0


def _print_summary(store) -> None:
    s = store.summary()
    counts = ", ".join(f"{k} {v}" for k, v in sorted(s["documents"].items()))
    print(f"\nqueue: {counts or 'empty'}; total spent ${s['total_cost_usd']:.4f}")


def cmd_status(args: argparse.Namespace) -> int:
    store = _store(args)
    _print_summary(store)
    for step, v in store.summary()["steps"].items():
        print(f"  {step}: {v['calls']} call(s), ${v['cost_usd'] or 0:.4f}")
    for b in store.open_batches():
        print(f"  open batch {b['id']} ({b['kind']}, {b['request_count']} requests)")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from docclass.api import WEB_DIST, Settings, create_app

    settings = Settings(
        db_path=args.db, replay=args.replay, threshold=args.threshold, model=args.model,
        agent_model=args.agent_model,
    )  # fmt: skip
    app = create_app(settings)
    if not WEB_DIST.is_dir():
        print("web/dist not found: build the app with `cd web && npm run build`, or run")
        print("`npm run dev` there for the dev server (it proxies /api to this one)")
    print(
        f"docclass on http://127.0.0.1:{args.port} ({'replay' if args.replay else 'live if a key is set'})"
    )
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
    return 0


def _confirm_spend(usd: float, yes: bool) -> int | None:
    """Show the estimate and ask. Returns an exit code to stop with, or None to go ahead."""
    print(f"estimated cost: ~${usd:.2f} (rough; actual usage is recorded per call)")
    if yes:
        return None
    if not sys.stdin.isatty():
        print("re-run with --yes to confirm spending", file=sys.stderr)
        return 2
    if input("proceed? [y/N] ").strip().lower() != "y":
        return 1
    return None


def _make_client() -> anthropic.Anthropic | None:
    try:
        return anthropic.Anthropic(max_retries=4)
    except anthropic.CredentialsError:
        print(NO_KEY_MESSAGE, file=sys.stderr)
        return None


def _add_model_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--effort", default=DEFAULT_EFFORT, choices=EFFORTS)
    p.add_argument("--fewshot", type=int, default=1, metavar="K", help="examples per type (0-3)")
    p.add_argument("--max-edge", type=int, default=DEFAULT_MAX_EDGE, help="image long edge, px")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="docclass")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("classify", help="classify one or more document images")
    p.add_argument("paths", nargs="+", help="image files")
    _add_model_args(p)
    p.add_argument("--json", action="store_true", help="one JSON object per line")
    p.add_argument("--dry-run", action="store_true", help="print the request instead of sending")
    p.set_defaults(func=cmd_classify)

    p = sub.add_parser("eval", help="score the classifier on a labeled split")
    p.add_argument("--split", default="dev", choices=["dev", "test"])
    _add_model_args(p)
    p.add_argument("--per-type", type=int, metavar="N", help="only the first N docs of each type")
    p.add_argument("--name", help="run name (default built from the settings)")
    p.add_argument("--workers", type=int, default=4, help="parallel requests")
    p.add_argument("--yes", action="store_true", help="skip the cost confirmation")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("extract", help="extract fields from a document of a known type")
    p.add_argument("path")
    p.add_argument("--type", required=True, choices=[t.value for t in DocType])
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--effort", default=DEFAULT_EFFORT, choices=EFFORTS)
    p.add_argument("--max-edge", type=int, default=EXTRACT_MAX_EDGE, help="image long edge, px")
    p.add_argument("--dry-run", action="store_true", help="print the schema instead of sending")
    p.set_defaults(func=cmd_extract)

    p = sub.add_parser("process", help="run the full pipeline: classify, then extract")
    p.add_argument("paths", nargs="+")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--fewshot", type=int, default=1, metavar="K")
    p.add_argument(
        "--threshold", type=float, default=DEFAULT_THRESHOLD, help="min confidence to auto-accept"
    )
    p.add_argument("--agent-model", default=DEFAULT_MODEL, help="model for the escalation agent")
    p.add_argument(
        "--no-escalate", action="store_true", help="send unsure documents straight to review"
    )
    p.set_defaults(func=cmd_process)

    p = sub.add_parser("threshold", help="pick the auto-accept threshold from an eval run")
    p.add_argument("run", help="a classification run directory, e.g. runs/dev-opus-5-5-low-k1")
    p.add_argument(
        "--target", type=float, default=0.97, help="accuracy the auto-accepted docs must reach"
    )
    p.set_defaults(func=cmd_threshold)

    p = sub.add_parser("eval-escalation", help="run the escalation agent on a run's unsure docs")
    p.add_argument("run", help="the classification run to escalate from")
    p.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--effort", default=AGENT_EFFORT, choices=EFFORTS)
    p.add_argument("--name", help="run name (default built from the settings)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--yes", action="store_true", help="skip the cost confirmation")
    p.set_defaults(func=cmd_eval_escalation)

    p = sub.add_parser("eval-extract", help="score field extraction on labeled receipts")
    p.add_argument("--split", default="dev", choices=["dev", "test"])
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--effort", default=DEFAULT_EFFORT, choices=EFFORTS)
    p.add_argument("--max-edge", type=int, default=EXTRACT_MAX_EDGE, help="image long edge, px")
    p.add_argument("--name", help="run name (default built from the settings)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--yes", action="store_true", help="skip the cost confirmation")
    p.set_defaults(func=cmd_eval_extract)

    p = sub.add_parser("compare", help="compare finished eval runs")
    p.add_argument("runs", nargs="+", help="run directories, e.g. runs/dev-*")
    p.set_defaults(func=cmd_compare)

    def queue_parser(name: str, help: str, parent=sub) -> argparse.ArgumentParser:
        q = parent.add_parser(name, help=help)
        q.add_argument(
            "--db", default=str(DB_PATH), help="SQLite file (default data/docclass.sqlite)"
        )
        return q

    def routing_args(q: argparse.ArgumentParser) -> None:
        q.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
        q.add_argument("--agent-model", default=DEFAULT_MODEL)
        q.add_argument("--no-escalate", action="store_true")

    p = queue_parser("ingest", "add document images to the intake queue")
    p.add_argument("paths", nargs="+")
    p.set_defaults(func=cmd_ingest)

    p = queue_parser("run", "process the queue now with live calls")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--fewshot", type=int, default=1, metavar="K")
    routing_args(p)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--yes", action="store_true", help="skip the cost confirmation")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("batch", help="process the queue through the Batches API at half price")
    bsub = p.add_subparsers(dest="batch_command", required=True)
    p = queue_parser("submit", "submit pending documents for classification", bsub)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--fewshot", type=int, default=1, metavar="K")
    p.add_argument("--yes", action="store_true", help="skip the cost confirmation")
    p.set_defaults(func=cmd_batch_submit)
    p = queue_parser("collect", "collect finished batches and move documents along", bsub)
    routing_args(p)
    p.add_argument("--wait", action="store_true", help="wait until every batch has ended")
    p.set_defaults(func=cmd_batch_collect)

    p = queue_parser("queue", "list documents waiting for review")
    p.set_defaults(func=cmd_queue)

    p = queue_parser("review", "record a decision on a document in the review queue")
    p.add_argument("id", type=int)
    p.add_argument(
        "--label", choices=[t.value for t in DocType], help="default: accept the best guess"
    )
    p.add_argument("--note")
    p.add_argument("--reviewer")
    p.add_argument("--no-extract", action="store_true", help="don't extract fields afterwards")
    p.set_defaults(func=cmd_review)

    p = queue_parser("show", "print everything stored about a document")
    p.add_argument("id", type=int)
    p.set_defaults(func=cmd_show)

    p = queue_parser("serve", "start the web app (local only)")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--replay", action="store_true", help="never call the API; replay stored runs")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    p.add_argument("--agent-model", default=DEFAULT_MODEL)
    p.set_defaults(func=cmd_serve)

    p = queue_parser("status", "counts by status and money spent")
    p.set_defaults(func=cmd_status)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
