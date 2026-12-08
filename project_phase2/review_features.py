"""Word2Vec review features from the COMP 262 Week 2 representation lab."""

import re
import zlib

import numpy as np
from gensim.models import Word2Vec
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.utils.class_weight import compute_sample_weight

from phase2_common import RANDOM_SEED


TOKENS = re.compile(r"[a-z0-9]+|[.!?;,:]")
NEGATORS = {"not", "no", "never", "nor"}
SCOPE_END = {".", "!", "?", ";", ",", ":", "but", "however", "yet"}


def review_tokens(text):
    text = text.lower().replace("’", "'")
    text = text.replace("can't", "can not").replace("won't", "will not")
    return TOKENS.findall(text.replace("n't", " not"))


def negation_scopes(tokens):
    """Split ordinary and negated tokens. Negation ends at punctuation or contrast."""
    ordinary, negated = [], []
    scope = 0
    for token in tokens:
        if token in SCOPE_END:
            scope = 0
        elif token in NEGATORS:
            ordinary.append(token)
            scope = 3
        elif scope:
            negated.append(token)
            scope -= 1
        else:
            ordinary.append(token)
    return ordinary, negated


def mark_negation(text):
    _, negated = negation_scopes(review_tokens(text))
    return " ".join([text, *(f"negated_{token}" for token in negated)])


def stable_hash(text):
    return zlib.crc32(text.encode("utf-8"))


class ReviewWord2Vec(TransformerMixin, BaseEstimator):
    """Average skip-gram vectors, optionally pooling negated words separately."""

    def __init__(self, use_negation=False):
        self.use_negation = use_negation

    def fit(self, X, y=None):
        corpus = [[token for token in review_tokens(text) if token.isalnum()] for text in X]
        self.vectors_ = Word2Vec(
            corpus, vector_size=48, window=5, min_count=2, epochs=12, sg=1,
            workers=1, seed=RANDOM_SEED, hashfxn=stable_hash,
        ).wv
        return self

    def transform(self, X):
        size = self.vectors_.vector_size
        features = np.zeros((len(X), size * (2 if self.use_negation else 1)), dtype=np.float32)
        for row, text in enumerate(X):
            tokens = review_tokens(text)
            groups = negation_scopes(tokens) if self.use_negation else (tokens,)
            for group, words in enumerate(groups):
                known = [self.vectors_[word] for word in words if word in self.vectors_]
                if known:
                    features[row, group * size:(group + 1) * size] = np.mean(known, axis=0)
        return normalize(features)


def review_representation():
    """Combine phrase features with semantic and negation-aware Word2Vec features."""
    return FeatureUnion([
        ("phrases", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                   preprocessor=mark_negation, max_features=8000)),
        ("word2vec", ReviewWord2Vec(use_negation=True)),
    ], transformer_weights={"word2vec": 0.5})


class WeightedMLP(MLPClassifier):
    """Calculate inverse-frequency weights from the training labels of each fit."""

    def fit(self, X, y, sample_weight=None):
        if sample_weight is None:
            sample_weight = compute_sample_weight("balanced", y)
        return super().fit(X, y, sample_weight=sample_weight)
