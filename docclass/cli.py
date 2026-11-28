"""Command-line entry point.

docclass classify data/docs/rvl-test-0250.png
docclass classify data/docs/*.png --fewshot 1 --json
docclass classify data/docs/sroie-0000.png --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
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
from docclass.images import DEFAULT_MAX_EDGE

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

    try:
        client = anthropic.Anthropic(max_retries=4)
    except anthropic.CredentialsError:
        print(NO_KEY_MESSAGE, file=sys.stderr)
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="docclass")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("classify", help="classify one or more document images")
    p.add_argument("paths", nargs="+", help="image files")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument(
        "--effort", default=DEFAULT_EFFORT, choices=["low", "medium", "high", "xhigh", "max"]
    )
    p.add_argument("--fewshot", type=int, default=1, metavar="K", help="examples per type (0-3)")
    p.add_argument("--max-edge", type=int, default=DEFAULT_MAX_EDGE, help="image long edge, px")
    p.add_argument("--json", action="store_true", help="one JSON object per line")
    p.add_argument("--dry-run", action="store_true", help="print the request instead of sending")
    p.set_defaults(func=cmd_classify)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
