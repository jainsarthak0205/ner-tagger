"""ner — token-level Named Entity Recognition with hand-crafted features + logistic regression."""

from .dataset import load_bundled_corpus, parse_conll, NERDataset, TAGS, ENTITY_TYPES
from .features import token_features, sentence_features
from .model import NERTagger, TaggerConfig, Entity
from .training import train, evaluate, TrainResult

__all__ = [
    "load_bundled_corpus",
    "parse_conll",
    "NERDataset",
    "TAGS",
    "ENTITY_TYPES",
    "token_features",
    "sentence_features",
    "NERTagger",
    "TaggerConfig",
    "Entity",
    "train",
    "evaluate",
    "TrainResult",
]
__version__ = "0.1.0"
