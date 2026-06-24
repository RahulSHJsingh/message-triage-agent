#!/usr/bin/env python3
"""
batch_triage.py — Batch message triage CLI
───────────────────────────────────────────
Usage:
    python batch_triage.py                                              # built-in samples
    python batch_triage.py --input sample_messages.json --pretty
    python batch_triage.py --input msgs.json --output results.json --pretty --verbose

Exit codes:
    0  success
    2  invalid input
    3  missing configuration (ANTHROPIC_API_KEY)
    4  API or classification failure
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

from classifier import TriageClassifier
from models import ClassificationError, ConfigurationError, TriageMessage
from sample_messages import SAMPLE_MESSAGES


def main() -> int:
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Batch-triage support messages with AI.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
examples:
  python batch_triage.py --pretty --verbose
  python batch_triage.py --input sample_messages.json --output results.json --pretty
        """,
    )
    parser.add_argument(
        "--input",
        metavar="FILE",
        help="JSON file with [{id, text}, …]. Omit to use built-in samples.",
    )
    parser.add_argument(
        "--output",
        metavar="FILE",
        help="Write JSON results to this file instead of stdout.",
    )
    parser.add_argument("--pretty",  action="store_true", help="Indent JSON output.")
    parser.add_argument("--verbose", action="store_true", help="Print progress to stderr.")
    args = parser.parse_args()

    # ── Load messages ──────────────────────────────────────────────────────
    if args.input:
        try:
            raw = json.loads(Path(args.input).read_text(encoding="utf-8"))
            messages = [TriageMessage.model_validate(m) for m in raw]
        except Exception as exc:
            print(f"Input error: {exc}", file=sys.stderr)
            return 2
    else:
        if args.verbose:
            print("No --input; using built-in sample messages.", file=sys.stderr)
        messages = SAMPLE_MESSAGES

    if args.verbose:
        print(f"Triaging {len(messages)} message(s)…\n", file=sys.stderr)

    # ── Classify ───────────────────────────────────────────────────────────
    try:
        classifier = TriageClassifier()
        results = []

        for msg in messages:
            if args.verbose:
                print(f"  [{msg.id}] triaging…", file=sys.stderr)
            result = classifier.classify(msg)
            if args.verbose:
                print(
                    f"  [{msg.id}] → category={result.category!r:20s} "
                    f"priority={result.priority!r:8s} sentiment={result.sentiment!r}",
                    file=sys.stderr,
                )
            results.append(result.model_dump(mode="json"))

    except ConfigurationError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 3
    except ClassificationError as exc:
        print(str(exc), file=sys.stderr)
        return 4

    # ── Output ─────────────────────────────────────────────────────────────
    output_json = json.dumps(results, indent=2 if args.pretty else None)

    if args.output:
        Path(args.output).write_text(output_json, encoding="utf-8")
        if args.verbose:
            print(f"\nDone. Results written to {args.output}", file=sys.stderr)
    else:
        print(output_json)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
