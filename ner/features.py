"""Hand-crafted per-token features for the NER tagger.

A simple but effective recipe: word identity, casing pattern, prefixes
and suffixes, plus the same features for the previous and next token.
This is what classical NER systems used before transformers became
ubiquitous; it still trains and runs in seconds and is interpretable.
"""

from __future__ import annotations

import re

_DIGIT_RE = re.compile(r"\d")


def _shape(token: str) -> str:
    """Word-shape feature: 'Aa9' for 'Cat3', etc."""
    chars: list[str] = []
    last = ""
    for ch in token:
        if ch.isupper():
            mapped = "A"
        elif ch.islower():
            mapped = "a"
        elif ch.isdigit():
            mapped = "9"
        else:
            mapped = ch
        if mapped != last:
            chars.append(mapped)
            last = mapped
    return "".join(chars)


def token_features(token: str) -> dict[str, str | bool]:
    """Return a feature dict for a single token (no context yet)."""
    lower = token.lower()
    feats: dict[str, str | bool] = {
        "w": lower,
        "shape": _shape(token),
        "is_upper": token.isupper() and len(token) > 1,
        "is_title": token.istitle(),
        "is_lower": token.islower(),
        "is_digit": token.isdigit(),
        "has_digit": bool(_DIGIT_RE.search(token)),
        "has_hyphen": "-" in token,
        "len_short": len(token) <= 2,
        "len_long": len(token) >= 8,
        "prefix2": lower[:2],
        "prefix3": lower[:3],
        "suffix2": lower[-2:],
        "suffix3": lower[-3:],
    }
    return feats


def sentence_features(tokens: list[str]) -> list[dict[str, str | bool]]:
    """Return a list of feature dicts, one per token, with prev/next context."""
    out: list[dict[str, str | bool]] = []
    n = len(tokens)
    for i, token in enumerate(tokens):
        feats = {f"t.{k}": v for k, v in token_features(token).items()}
        if i > 0:
            for k, v in token_features(tokens[i - 1]).items():
                feats[f"p.{k}"] = v
            feats["bos"] = False
        else:
            feats["bos"] = True
        if i < n - 1:
            for k, v in token_features(tokens[i + 1]).items():
                feats[f"n.{k}"] = v
            feats["eos"] = False
        else:
            feats["eos"] = True
        out.append(feats)
    return out
