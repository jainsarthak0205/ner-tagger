"""Per-token logistic-regression NER tagger with DictVectorizer feature encoding."""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .dataset import TAGS
from .features import sentence_features


@dataclass
class TaggerConfig:
    C: float = 4.0
    max_iter: int = 1000
    random_state: int = 0


@dataclass
class Entity:
    text: str
    type: str  # PER / LOC / ORG
    start: int  # inclusive token index
    end: int    # exclusive token index


class NERTagger:
    """Encode token features with DictVectorizer, classify with one logistic regressor over BIO tags."""

    def __init__(self, config: TaggerConfig | None = None) -> None:
        self.config = config or TaggerConfig()
        self.tags = list(TAGS)
        self.pipeline: Pipeline = Pipeline(
            [
                ("vec", DictVectorizer(sparse=True)),
                (
                    "clf",
                    LogisticRegression(
                        C=self.config.C,
                        max_iter=self.config.max_iter,
                        random_state=self.config.random_state,
                        class_weight="balanced",
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        self._classes: list[str] = []

    def fit(self, sentences: list[list[str]], labels: list[list[str]]) -> "NERTagger":
        flat_features = []
        flat_labels: list[str] = []
        for tokens, tags in zip(sentences, labels):
            if len(tokens) != len(tags):
                raise ValueError(
                    f"sentence/label length mismatch: {len(tokens)} vs {len(tags)}"
                )
            flat_features.extend(sentence_features(tokens))
            flat_labels.extend(tags)
        self.pipeline.fit(flat_features, flat_labels)
        self._classes = list(self.pipeline.named_steps["clf"].classes_)
        return self

    def predict_tags(self, sentences: Iterable[list[str]]) -> list[list[str]]:
        out: list[list[str]] = []
        for tokens in sentences:
            tokens = list(tokens)
            if not tokens:
                out.append([])
                continue
            feats = sentence_features(tokens)
            preds = self.pipeline.predict(feats)
            out.append(list(preds))
        return out

    def extract_entities(self, tokens: list[str]) -> list[Entity]:
        """Run prediction on a tokenized sentence and group BIO tags into entities."""
        tags = self.predict_tags([tokens])[0]
        return _bio_to_entities(tokens, tags)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(
                {
                    "pipeline": self.pipeline,
                    "config": self.config.__dict__,
                    "tags": self.tags,
                    "classes": self._classes,
                },
                f,
            )
        return path

    @classmethod
    def load(cls, path: str | Path) -> "NERTagger":
        with Path(path).open("rb") as f:
            payload = pickle.load(f)
        config = TaggerConfig(**payload["config"])
        model = cls(config)
        model.pipeline = payload["pipeline"]
        model.tags = list(payload.get("tags", TAGS))
        model._classes = list(payload.get("classes", []))
        return model


def _bio_to_entities(tokens: list[str], tags: list[str]) -> list[Entity]:
    """Group a sequence of BIO tags into a list of entities."""
    entities: list[Entity] = []
    current_start: int | None = None
    current_type: str | None = None
    for i, tag in enumerate(tags):
        if tag == "O" or tag is None:
            if current_start is not None and current_type is not None:
                entities.append(
                    Entity(
                        text=" ".join(tokens[current_start:i]),
                        type=current_type,
                        start=current_start,
                        end=i,
                    )
                )
                current_start, current_type = None, None
            continue
        if tag.startswith("B-"):
            if current_start is not None and current_type is not None:
                entities.append(
                    Entity(
                        text=" ".join(tokens[current_start:i]),
                        type=current_type,
                        start=current_start,
                        end=i,
                    )
                )
            current_start = i
            current_type = tag[2:]
        elif tag.startswith("I-"):
            tag_type = tag[2:]
            if current_start is None or current_type != tag_type:
                # treat as a B-tag if there was no matching B-
                current_start = i
                current_type = tag_type
    if current_start is not None and current_type is not None:
        entities.append(
            Entity(
                text=" ".join(tokens[current_start:]),
                type=current_type,
                start=current_start,
                end=len(tokens),
            )
        )
    return entities
