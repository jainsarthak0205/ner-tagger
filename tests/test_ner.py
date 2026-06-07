"""Library tests for the NER tagger."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ner import (
    Entity,
    NERTagger,
    TAGS,
    load_bundled_corpus,
    parse_conll,
    sentence_features,
    token_features,
    train,
)
from ner.cli import main as cli_main
from ner.model import _bio_to_entities
from ner.training import _entities_from_bio


def test_parse_conll_basic():
    text = "Alice\tB-PER\nworks\tO\nat\tO\nGoogle\tB-ORG\n.\tO\n\nBob\tB-PER\nis\tO\nhere\tO\n."
    ds = parse_conll(text)
    assert len(ds) == 2
    assert ds.sentences[0] == ["Alice", "works", "at", "Google", "."]
    assert ds.labels[0] == ["B-PER", "O", "O", "B-ORG", "O"]


def test_load_bundled_corpus():
    ds = load_bundled_corpus()
    assert len(ds) > 30
    counts = ds.token_counts()
    for tag in ("O", "B-PER", "B-LOC", "B-ORG"):
        assert counts[tag] > 0


def test_token_features_basic():
    feats = token_features("Berlin")
    assert feats["is_title"] is True
    assert feats["is_upper"] is False
    assert feats["w"] == "berlin"
    assert feats["suffix3"] == "lin"


def test_token_features_uppercase_and_digit():
    feats = token_features("NASA")
    assert feats["is_upper"] is True
    feats = token_features("2024")
    assert feats["is_digit"] is True
    assert feats["has_digit"] is True


def test_sentence_features_has_context():
    feats = sentence_features(["The", "quick", "fox"])
    assert feats[0]["bos"] is True
    assert feats[-1]["eos"] is True
    # middle token should have prev/next features
    assert "p.w" in feats[1] and "n.w" in feats[1]


def test_bio_to_entities_groups_spans():
    tokens = ["Barack", "Obama", "visited", "Berlin", "."]
    tags = ["B-PER", "I-PER", "O", "B-LOC", "O"]
    entities = _bio_to_entities(tokens, tags)
    assert len(entities) == 2
    assert entities[0] == Entity(text="Barack Obama", type="PER", start=0, end=2)
    assert entities[1] == Entity(text="Berlin", type="LOC", start=3, end=4)


def test_entities_from_bio_set_equals_bio_to_entities():
    """The set-based eval helper should produce the same spans as the prediction-time grouper."""
    tokens = ["Apple", "Inc", "is", "in", "Cupertino", "."]
    tags = ["B-ORG", "I-ORG", "O", "O", "B-LOC", "O"]
    set_form = _entities_from_bio(tokens, tags)
    triple_form = {(e.type, e.start, e.end) for e in _bio_to_entities(tokens, tags)}
    assert set_form == triple_form


def test_tagger_train_predicts_at_least_one_entity():
    data = load_bundled_corpus()
    tagger, _ = train(data, test_size=0.25, random_state=0)
    entities = tagger.extract_entities(["Barack", "Obama", "visited", "Berlin"])
    assert any(e.type == "PER" for e in entities)
    assert any(e.type == "LOC" for e in entities)


def test_tagger_save_load_roundtrip(tmp_path: Path):
    data = load_bundled_corpus()
    tagger, _ = train(data, test_size=0.25, random_state=0)
    path = tagger.save(tmp_path / "m.pkl")
    reloaded = NERTagger.load(path)
    tokens = ["Marie", "Curie", "was", "born", "in", "Warsaw"]
    a = [(e.type, e.start, e.end) for e in tagger.extract_entities(tokens)]
    b = [(e.type, e.start, e.end) for e in reloaded.extract_entities(tokens)]
    assert a == b


def test_train_beats_baseline():
    data = load_bundled_corpus()
    _, result = train(data, test_size=0.25, random_state=0)
    # token accuracy easily clears the all-O baseline (~0.65 on this corpus)
    assert result.token_accuracy > 0.75
    # entity F1 should at least sniff something
    assert result.entity_f1 > 0.4


def test_cli_train_then_predict(tmp_path: Path, capsys):
    model_path = tmp_path / "m.pkl"
    rc = cli_main(["train", "--out", str(model_path), "--seed", "0"])
    assert rc == 0
    capsys.readouterr()
    rc = cli_main(
        [
            "predict",
            "--model",
            str(model_path),
            "--json",
            "Barack Obama visited Berlin in 2013.",
            "Google opened a new office in Toronto.",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out.strip().splitlines()
    payloads = [json.loads(line) for line in out]
    assert len(payloads) == 2
    types_a = {e["type"] for e in payloads[0]["entities"]}
    assert "PER" in types_a or "LOC" in types_a
    types_b = {e["type"] for e in payloads[1]["entities"]}
    assert "ORG" in types_b or "LOC" in types_b


def test_invalid_sentence_label_length_raises():
    tagger = NERTagger()
    with pytest.raises(ValueError):
        tagger.fit([["a", "b"]], [["B-PER"]])
