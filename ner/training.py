"""Training and evaluation: token-level accuracy and entity-level F1."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from sklearn.metrics import accuracy_score, classification_report

from .dataset import NERDataset, TAGS
from .model import NERTagger, TaggerConfig


@dataclass
class TrainResult:
    token_accuracy: float = float("nan")
    classification_report: str = ""
    entity_precision: float = float("nan")
    entity_recall: float = float("nan")
    entity_f1: float = float("nan")
    n_entities_true: int = 0
    n_entities_pred: int = 0


def _entities_from_bio(tokens: list[str], tags: list[str]) -> set[tuple[str, int, int]]:
    """Return a set of (type, start, end) for each entity in a BIO sequence."""
    out: set[tuple[str, int, int]] = set()
    current_start: int | None = None
    current_type: str | None = None
    for i, tag in enumerate(tags):
        if tag == "O":
            if current_start is not None and current_type is not None:
                out.add((current_type, current_start, i))
                current_start, current_type = None, None
            continue
        if tag.startswith("B-"):
            if current_start is not None and current_type is not None:
                out.add((current_type, current_start, i))
            current_start = i
            current_type = tag[2:]
        elif tag.startswith("I-"):
            tag_type = tag[2:]
            if current_start is None or current_type != tag_type:
                current_start = i
                current_type = tag_type
    if current_start is not None and current_type is not None:
        out.add((current_type, current_start, len(tags)))
    return out


def evaluate(
    tagger: NERTagger,
    sentences: list[list[str]],
    labels: list[list[str]],
) -> TrainResult:
    if not sentences:
        return TrainResult(token_accuracy=float("nan"))
    preds = tagger.predict_tags(sentences)

    # token-level accuracy + per-tag report
    flat_true = [tag for row in labels for tag in row]
    flat_pred = [tag for row in preds for tag in row]
    token_acc = float(accuracy_score(flat_true, flat_pred))
    report = classification_report(
        flat_true, flat_pred, labels=TAGS, digits=3, zero_division=0
    )

    # entity-level F1: an entity is correct only if both type and span match exactly
    true_entities = 0
    pred_entities = 0
    matched = 0
    for tokens, true_tags, pred_tags in zip(sentences, labels, preds):
        true_set = _entities_from_bio(tokens, true_tags)
        pred_set = _entities_from_bio(tokens, pred_tags)
        true_entities += len(true_set)
        pred_entities += len(pred_set)
        matched += len(true_set & pred_set)
    precision = matched / pred_entities if pred_entities else 0.0
    recall = matched / true_entities if true_entities else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return TrainResult(
        token_accuracy=token_acc,
        classification_report=report,
        entity_precision=float(precision),
        entity_recall=float(recall),
        entity_f1=float(f1),
        n_entities_true=int(true_entities),
        n_entities_pred=int(pred_entities),
    )


def train(
    data: NERDataset,
    *,
    test_size: float = 0.25,
    random_state: int = 0,
    config: TaggerConfig | None = None,
    verbose: bool = False,
) -> tuple[NERTagger, TrainResult]:
    """Train a fresh tagger and return ``(tagger, eval_on_test)``."""
    from sklearn.model_selection import train_test_split

    sentences_tr, sentences_te, labels_tr, labels_te = train_test_split(
        data.sentences,
        data.labels,
        test_size=test_size,
        random_state=random_state,
    )
    tagger = NERTagger(config or TaggerConfig()).fit(sentences_tr, labels_tr)
    result = evaluate(tagger, sentences_te, labels_te)
    if verbose:
        print(f"token accuracy: {result.token_accuracy:.4f}")
        print(
            f"entity P={result.entity_precision:.3f} "
            f"R={result.entity_recall:.3f} F1={result.entity_f1:.3f} "
            f"(true={result.n_entities_true}, pred={result.n_entities_pred})"
        )
        print("\n" + result.classification_report)
    return tagger, result
