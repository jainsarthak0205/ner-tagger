"""Command-line interface for the NER tagger."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from .dataset import load_bundled_corpus
from .model import NERTagger
from .training import train


_WORD_RE = re.compile(r"[A-Za-z]+(?:[-'][A-Za-z]+)*|\d+|[^\s\w]")


def _tokenize(text: str) -> list[str]:
    return _WORD_RE.findall(text)


def _cmd_train(args: argparse.Namespace) -> int:
    data = load_bundled_corpus()
    print(f"dataset: {len(data)} sentences")
    print(f"  token counts: {data.token_counts()}")
    tagger, result = train(
        data, test_size=args.test_size, random_state=args.seed, verbose=True
    )
    out = Path(args.out)
    tagger.save(out)
    print(f"\nsaved tagger to {out}  (entity F1={result.entity_f1:.3f})")
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    tagger = NERTagger.load(args.model)
    if args.text:
        texts = args.text
    else:
        texts = [line.strip() for line in sys.stdin if line.strip()]
    if not texts:
        print("provide text args or pipe via stdin", file=sys.stderr)
        return 2
    for text in texts:
        tokens = _tokenize(text)
        entities = tagger.extract_entities(tokens)
        payload = {
            "text": text,
            "tokens": tokens,
            "entities": [
                {"text": e.text, "type": e.type, "start": e.start, "end": e.end}
                for e in entities
            ],
        }
        if args.json:
            print(json.dumps(payload))
        else:
            print(f"YOU: {text}")
            if not entities:
                print("  (no entities found)")
            for e in entities:
                print(f"  [{e.type:3s}] {e.text}")
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    tagger = NERTagger.load(args.model)
    print(f"model: {args.model}")
    print(f"tags:  {tagger.tags}")
    print(f"classes available in trained model: {tagger._classes}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ner-tagger",
        description="Token-level NER with hand-crafted features + logistic regression.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_tr = sub.add_parser("train", help="train on the bundled corpus and save")
    p_tr.add_argument("--out", default="ner.pkl")
    p_tr.add_argument("--test-size", type=float, default=0.25)
    p_tr.add_argument("--seed", type=int, default=0)
    p_tr.set_defaults(func=_cmd_train)

    p_pr = sub.add_parser("predict", help="extract entities from one or more sentences")
    p_pr.add_argument("--model", default="ner.pkl")
    p_pr.add_argument("--json", action="store_true")
    p_pr.add_argument("text", nargs="*")
    p_pr.set_defaults(func=_cmd_predict)

    p_in = sub.add_parser("info", help="describe a saved tagger")
    p_in.add_argument("--model", default="ner.pkl")
    p_in.set_defaults(func=_cmd_info)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
