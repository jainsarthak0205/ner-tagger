"""FastAPI tests for the NER tagger."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ner import api as api_module
from ner.dataset import TAGS


@pytest.fixture
def client(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(api_module, "_tagger", None)
    monkeypatch.setattr(api_module, "_DEFAULT_MODEL_PATH", str(tmp_path / "m.pkl"))
    return TestClient(api_module.app)


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_info_before_training(client):
    body = client.get("/info").json()
    assert body["loaded"] is False
    assert body["tags"] == list(TAGS)


def test_tag_without_model_returns_409(client):
    r = client.post("/tag", json={"text": "hello"})
    assert r.status_code == 409


def test_train_then_tag(client):
    r = client.post("/train", json={"test_size": 0.25, "seed": 0})
    assert r.status_code == 200
    body = r.json()
    assert "entity_f1" in body
    assert "token_accuracy" in body

    r = client.post("/tag", json={"text": "Barack Obama visited Berlin in 2013."})
    assert r.status_code == 200
    payload = r.json()
    assert payload["tokens"][0] == "Barack"
    types = {e["type"] for e in payload["entities"]}
    assert types & {"PER", "LOC"}


def test_tag_batch(client):
    client.post("/train", json={"test_size": 0.25, "seed": 0})
    r = client.post(
        "/tag/batch",
        json={
            "texts": [
                "Apple Inc opened an office in Cupertino.",
                "Marie Curie was born in Warsaw.",
            ]
        },
    )
    assert r.status_code == 200
    results = r.json()["results"]
    assert len(results) == 2
    for payload in results:
        assert len(payload["entities"]) > 0


def test_info_after_train(client):
    client.post("/train", json={"test_size": 0.25, "seed": 0})
    body = client.get("/info").json()
    assert body["loaded"] is True
    assert body["tags"] == list(TAGS)


def test_tag_rejects_empty_text(client):
    client.post("/train", json={"test_size": 0.25, "seed": 0})
    r = client.post("/tag", json={"text": ""})
    assert r.status_code == 422
