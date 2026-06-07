"""FastAPI service for the NER tagger.

Endpoints:
- ``GET  /health``        — liveness probe
- ``GET  /info``          — model status, tags
- ``POST /train``         — train on the bundled corpus and persist
- ``POST /tag``           — tokenize and extract entities from a sentence
- ``POST /tag/batch``     — multi-sentence variant

Environment variables:
- ``NER_MODEL_PATH``  — path to a pickled tagger (default ``ner.pkl``)
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .dataset import TAGS, load_bundled_corpus
from .model import NERTagger
from .training import train


_DEFAULT_MODEL_PATH = os.environ.get("NER_MODEL_PATH", "ner.pkl")

app = FastAPI(
    title="ner-tagger",
    version="0.1.0",
    description="Token-level Named Entity Recognition with hand-crafted features + logistic regression.",
)

_tagger: Optional[NERTagger] = None
_WORD_RE = re.compile(r"[A-Za-z]+(?:[-'][A-Za-z]+)*|\d+|[^\s\w]")


def _tokenize(text: str) -> list[str]:
    return _WORD_RE.findall(text)


def _get_tagger() -> NERTagger:
    global _tagger
    if _tagger is None:
        path = Path(_DEFAULT_MODEL_PATH)
        if not path.exists():
            raise HTTPException(
                status_code=409,
                detail=(
                    f"Tagger not found at {path}. Call POST /train first or set "
                    "NER_MODEL_PATH and mount the model."
                ),
            )
        _tagger = NERTagger.load(path)
    return _tagger


class TrainRequest(BaseModel):
    test_size: float = Field(default=0.25, ge=0.05, le=0.5)
    seed: int = Field(default=0)
    save_to: Optional[str] = None


class EntityOut(BaseModel):
    text: str
    type: str
    start: int
    end: int


class TagRequest(BaseModel):
    text: str = Field(..., min_length=1)


class BatchTagRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=256)


class TagResponse(BaseModel):
    text: str
    tokens: list[str]
    entities: list[EntityOut]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/info")
def info() -> dict[str, object]:
    path = Path(_DEFAULT_MODEL_PATH)
    if not path.exists():
        return {"loaded": False, "tags": list(TAGS), "model_path": str(path)}
    tagger = _get_tagger()
    return {
        "loaded": True,
        "tags": tagger.tags,
        "classes": tagger._classes,
        "model_path": str(path),
    }


@app.post("/train")
def train_endpoint(body: TrainRequest) -> dict[str, object]:
    global _tagger
    data = load_bundled_corpus()
    tagger, result = train(data, test_size=body.test_size, random_state=body.seed)
    path = Path(body.save_to) if body.save_to else Path(_DEFAULT_MODEL_PATH)
    tagger.save(path)
    _tagger = tagger
    return {
        "saved_to": str(path),
        "token_accuracy": result.token_accuracy,
        "entity_precision": result.entity_precision,
        "entity_recall": result.entity_recall,
        "entity_f1": result.entity_f1,
        "n_entities_true": result.n_entities_true,
        "n_entities_pred": result.n_entities_pred,
    }


@app.post("/tag", response_model=TagResponse)
def tag(body: TagRequest) -> TagResponse:
    tagger = _get_tagger()
    tokens = _tokenize(body.text)
    entities = tagger.extract_entities(tokens)
    return TagResponse(
        text=body.text,
        tokens=tokens,
        entities=[
            EntityOut(text=e.text, type=e.type, start=e.start, end=e.end)
            for e in entities
        ],
    )


@app.post("/tag/batch")
def tag_batch(body: BatchTagRequest) -> dict[str, list[TagResponse]]:
    tagger = _get_tagger()
    results = []
    for text in body.texts:
        tokens = _tokenize(text)
        entities = tagger.extract_entities(tokens)
        results.append(
            TagResponse(
                text=text,
                tokens=tokens,
                entities=[
                    EntityOut(text=e.text, type=e.type, start=e.start, end=e.end)
                    for e in entities
                ],
            )
        )
    return {"results": results}
