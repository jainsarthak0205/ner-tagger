"""CoNLL-style dataset loader for NER."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources


# BIO scheme for three entity types
TAGS = ["O", "B-PER", "I-PER", "B-LOC", "I-LOC", "B-ORG", "I-ORG"]
ENTITY_TYPES = ["PER", "LOC", "ORG"]


@dataclass
class NERDataset:
    sentences: list[list[str]]  # one list of tokens per sentence
    labels: list[list[str]]     # one list of BIO labels per sentence

    def __len__(self) -> int:
        return len(self.sentences)

    def token_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {tag: 0 for tag in TAGS}
        for row in self.labels:
            for tag in row:
                counts[tag] = counts.get(tag, 0) + 1
        return counts


def parse_conll(text: str) -> NERDataset:
    """Parse a CoNLL-format string ``token<TAB>tag`` with blank-line separators."""
    sentences: list[list[str]] = []
    labels: list[list[str]] = []
    current_tokens: list[str] = []
    current_labels: list[str] = []
    for raw in text.splitlines():
        line = raw.rstrip()
        if not line.strip():
            if current_tokens:
                sentences.append(current_tokens)
                labels.append(current_labels)
                current_tokens, current_labels = [], []
            continue
        parts = line.split("\t")
        if len(parts) < 2:
            parts = line.split()
        if len(parts) < 2:
            continue
        token, tag = parts[0], parts[-1]
        current_tokens.append(token)
        current_labels.append(tag)
    if current_tokens:
        sentences.append(current_tokens)
        labels.append(current_labels)
    return NERDataset(sentences=sentences, labels=labels)


def load_bundled_corpus() -> NERDataset:
    """Load the bundled CoNLL-format NER corpus."""
    text = resources.files("ner.data").joinpath("sentences.conll").read_text(encoding="utf-8")
    return parse_conll(text)
