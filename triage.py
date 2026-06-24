#!/usr/bin/env python3
"""
triage.py — Message Triage Agent · single-message CLI
───────────────────────────────────────────────────────
Usage:
    python triage.py --id msg-001 --text "Dashboards are down." --pretty
    python triage.py --file example_input.json --pretty
    python triage.py --demo
    echo "How do I invite a teammate?" | python triage.py --id msg-008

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
from pydantic import ValidationError

from classifier import TriageClassifier
from models import ClassificationError, ConfigurationError, TriageMessage
from sample_messages import SAMPLE_MESSAGES


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="triage",
        description="Classify one support message and print valid JSON.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
examples:
  python triage.py --id msg-001 --text "Our dashboards are down." --pretty
  python triage.py --file example_input.json --pretty
  python triage.py --demo --pretty
  echo "How do I invite a teammate?" | python triage.py --id msg-008
        """,
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--text", help="Message text to classify.")
    source.add_argument(
        "--file",
        type=Path,
        help='Path to a JSON file with {"id": "...", "text": "..."}.',
    )
    source.add_argument(
        "--demo",
        action="store_true",
        help="Run all six sample messages from the take-home spec.",
    )
    parser.add_argument(
        "--id",
        default="msg-001",
        help="Message ID used with --text or stdin. Default: msg-001",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Indent JSON output for readability.",
    )
    return parser


def _load_message(args: argparse.Namespace) -> TriageMessage:
    if args.file:
        try:
            payload = json.loads(args.file.read_text(encoding="utf-8"))
        except OSError as exc:
            raise ValueError(f"Could not read {args.file}: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise ValueError(f"Input file is not valid JSON: {exc}") from exc
        return TriageMessage.model_validate(payload)

    if args.text is not None:
        return TriageMessage(id=args.id, text=args.text)

    if sys.stdin.isatty():
        raise ValueError(
            "Provide --text, --file, --demo, or pipe message text through stdin."
        )

    return TriageMessage(id=args.id, text=sys.stdin.read())


def _print(result: object, pretty: bool) -> None:
    payload = result.model_dump(mode="json") if hasattr(result, "model_dump") else result
    print(json.dumps(payload, indent=2 if pretty else None, ensure_ascii=False))


def main() -> int:
    load_dotenv()
    args = build_parser().parse_args()

    try:
        classifier = TriageClassifier()

        if args.demo:
            for message in SAMPLE_MESSAGES:
                _print(classifier.classify(message), args.pretty)
            return 0

        message = _load_message(args)
        _print(classifier.classify(message), args.pretty)
        return 0

    except (ValueError, ValidationError) as exc:
        print(f"Input error: {exc}", file=sys.stderr)
        return 2
    except ConfigurationError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 3
    except ClassificationError as exc:
        print(str(exc), file=sys.stderr)
        return 4


if __name__ == "__main__":
    raise SystemExit(main())
