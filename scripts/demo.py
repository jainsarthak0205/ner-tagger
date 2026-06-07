"""Train and run a handful of demo sentences through the NER tagger."""

from __future__ import annotations

import re

from ner import NERTagger, load_bundled_corpus, train


WORD_RE = re.compile(r"[A-Za-z]+(?:[-'][A-Za-z]+)*|\d+|[^\s\w]")


def tokenize(text: str) -> list[str]:
    return WORD_RE.findall(text)


SAMPLES = [
    "Barack Obama visited Berlin in 2013.",
    "Apple Inc opened a new office in Cupertino last year.",
    "Marie Curie was born in Warsaw, Poland.",
    "Lionel Messi signed with Inter Miami.",
    "Mount Everest is in Nepal.",
    "Google and Microsoft compete in Seattle.",
]


def main() -> None:
    data = load_bundled_corpus()
    tagger, result = train(data, test_size=0.25, random_state=0, verbose=True)
    print("\n=== Sample predictions ===")
    for text in SAMPLES:
        tokens = tokenize(text)
        entities = tagger.extract_entities(tokens)
        tags = ", ".join(f"{e.type}:{e.text}" for e in entities) or "(none)"
        print(f"  {text}\n    -> {tags}")


if __name__ == "__main__":
    main()
