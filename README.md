# ner-tagger

> **Named Entity Recognition without the transformer tax.**

A from-scratch NER tagger that pulls **PER**, **LOC**, and **ORG**
entities out of English text. Built on hand-crafted token features
(word identity, casing pattern, prefixes, suffixes, shape, and the
same features for the previous and next token) and a single logistic
regression over BIO labels. Trains in seconds, runs in milliseconds,
and reads top to bottom in a few hundred lines of Python.

This is the classical NER recipe — what state of the art looked like
before transformers became table stakes. It's still a strong baseline,
and it's a great teaching project because every step is visible.

## What it tags

- **PER** — people: "Barack Obama", "Marie Curie", "Sundar Pichai"
- **LOC** — locations: "Berlin", "Mount Everest", "United States"
- **ORG** — organizations: "Google", "Apple Inc", "Stanford University"

Multi-token entities are joined automatically using the BIO scheme.

## Install

```bash
# With uv (recommended — much faster)
uv venv
uv pip install -r requirements.txt
uv pip install -r requirements-dev.txt    # for tests

# Or with plain pip
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

## CLI

Train on the bundled corpus and persist the tagger:

```bash
python -m ner train --out ner.pkl
```

```
dataset: 50 sentences
  token counts: {'O': 240, 'B-PER': 36, 'I-PER': 34, 'B-LOC': 51, 'I-LOC': 22, 'B-ORG': 24, 'I-ORG': 16}
token accuracy: 0.84
entity P=0.72 R=0.70 F1=0.71 (true=30, pred=29)
```

(your numbers will vary slightly with the seed)

Extract entities from sentences:

```bash
python -m ner predict --model ner.pkl \
  "Barack Obama visited Berlin in 2013." \
  "Apple Inc opened a new office in Cupertino."
# YOU: Barack Obama visited Berlin in 2013.
#   [PER] Barack Obama
#   [LOC] Berlin
# YOU: Apple Inc opened a new office in Cupertino.
#   [ORG] Apple Inc
#   [LOC] Cupertino
```

Pipe from stdin, JSON output:

```bash
cat sentences.txt | python -m ner predict --model ner.pkl --json
```

## Python API

```python
from ner import NERTagger, load_bundled_corpus, train

tagger, result = train(load_bundled_corpus(), random_state=0)
print(f"entity F1: {result.entity_f1:.3f}")

tokens = "Stephen Hawking worked at Cambridge University .".split()
for entity in tagger.extract_entities(tokens):
    print(f"[{entity.type}] {entity.text} (tokens {entity.start}-{entity.end})")
```

## HTTP API

```bash
uvicorn ner.api:app --host 0.0.0.0 --port 8000
```

| Endpoint        | Method | What it does                                         |
| --------------- | ------ | ---------------------------------------------------- |
| `/health`       | GET    | Liveness probe                                       |
| `/info`         | GET    | Model status and tag list                            |
| `/train`        | POST   | Train (or retrain) on the bundled corpus             |
| `/tag`          | POST   | Tokenize and tag a single sentence                   |
| `/tag/batch`    | POST   | Tag up to 256 sentences in one call                  |

```bash
curl -s -X POST http://localhost:8000/train -H 'content-type: application/json' -d '{}'

curl -s -X POST http://localhost:8000/tag \
  -H 'content-type: application/json' \
  -d '{"text": "Elon Musk runs SpaceX and Tesla."}' | jq
```

Environment variables:

| Variable           | Default       | Meaning                                |
| ------------------ | ------------- | -------------------------------------- |
| `NER_MODEL_PATH`   | `ner.pkl`     | Loaded on first request if it exists   |

## Deploy

The Dockerfile trains the bundled model at image build time so the
container is ready to serve as soon as it starts.

```bash
docker build -t ner-tagger .
docker run --rm -p 8000:8000 ner-tagger

curl http://localhost:8000/health
curl -X POST http://localhost:8000/tag \
  -H 'content-type: application/json' \
  -d '{"text": "Marie Curie was born in Warsaw."}'
```

Cold-start is instant — sklearn LogisticRegression weights are tiny
and there's nothing to download. Push the same image to any container
runtime: Hugging Face Spaces (SDK = Docker), Render, Railway, Fly,
Cloud Run, or Kubernetes.

## Features

[`features.py`](ner/features.py) builds the per-token feature dict that
gets vectorized by sklearn's `DictVectorizer`. For each token:

- `w` — lowercased word identity
- `shape` — collapsed word-shape (e.g. `Aa9` for `Cat3`)
- `is_upper` / `is_title` / `is_lower` / `is_digit` / `has_digit`
- `has_hyphen` / `len_short` / `len_long`
- `prefix2` / `prefix3` / `suffix2` / `suffix3`

For the previous and next token, the same features are added with `p.`
and `n.` prefixes. `bos` / `eos` flags mark sentence boundaries.

[`model.py`](ner/model.py) wraps the DictVectorizer + logistic regression
in a single sklearn `Pipeline`, plus a helper to roll BIO tags into
entity spans.

## Bundled dataset

[`ner/data/sentences.conll`](ner/data/sentences.conll) has 50
hand-labeled sentences in CoNLL format (`token<TAB>tag`, blank lines
separate sentences). Three tag types: PER, LOC, ORG. Real CoNLL-2003
and OntoNotes corpora plug into `NERTagger.fit` unchanged.

## Tests

```bash
pytest
```

19 tests across two suites:

- **Library (12)** — CoNLL parsing, bundled corpus, token features
  (casing, digits, suffixes), sentence features (bos/eos/prev/next),
  BIO grouping correctness, the set-form and triple-form groupers
  agree, training extracts a sensible entity from a held-out sentence,
  save/load roundtrip preserves predictions, beats the all-O baseline,
  CLI train+predict, length-mismatch validation.
- **HTTP API (7)** — /health, /info before/after training, /tag
  pre-train returns 409, train→tag, /tag/batch, empty text returns 422.

## License

MIT — see [LICENSE](LICENSE).
