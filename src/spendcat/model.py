"""Multinomial naive Bayes with Laplace smoothing, written from scratch."""
from __future__ import annotations

import json
import math
import random
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .text import tokenize


@dataclass
class NaiveBayes:
    alpha: float = 1.0
    doc_counts: dict[str, int] = field(default_factory=dict)
    word_counts: dict[str, dict[str, int]] = field(default_factory=dict)

    @property
    def classes(self) -> list[str]:
        return sorted(self.doc_counts)

    @property
    def vocab(self) -> set[str]:
        return {w for wc in self.word_counts.values() for w in wc}

    def fit(self, texts: list[str], labels: list[str]) -> "NaiveBayes":
        if not texts:
            raise ValueError("no training rows")
        docs: Counter = Counter()
        words: dict[str, Counter] = {}
        for text, label in zip(texts, labels):
            docs[label] += 1
            words.setdefault(label, Counter()).update(tokenize(text))
        self.doc_counts = dict(docs)
        self.word_counts = {c: dict(wc) for c, wc in words.items()}
        return self

    def log_scores(self, text: str) -> dict[str, float]:
        """Log prior plus sum of smoothed log likelihoods. Words not seen in training are skipped."""
        vocab = self.vocab
        v = len(vocab)
        n_docs = sum(self.doc_counts.values())
        tokens = [t for t in tokenize(text) if t in vocab]
        scores = {}
        for c in self.classes:
            wc = self.word_counts.get(c, {})
            total = sum(wc.values())
            s = math.log(self.doc_counts[c] / n_docs)
            for t in tokens:
                s += math.log((wc.get(t, 0) + self.alpha) / (total + self.alpha * v))
            scores[c] = s
        return scores

    def predict_proba(self, text: str) -> list[tuple[str, float]]:
        """Return (category, probability) pairs, best first."""
        scores = self.log_scores(text)
        top = max(scores.values())
        exp = {c: math.exp(s - top) for c, s in scores.items()}
        z = sum(exp.values())
        return sorted(((c, e / z) for c, e in exp.items()), key=lambda x: (-x[1], x[0]))

    def to_dict(self) -> dict:
        return {"alpha": self.alpha, "doc_counts": self.doc_counts, "word_counts": self.word_counts}

    @classmethod
    def from_dict(cls, d: dict) -> "NaiveBayes":
        return cls(float(d["alpha"]), dict(d["doc_counts"]), {c: dict(w) for c, w in d["word_counts"].items()})

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "NaiveBayes":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def split(rows: list, test_share: float, seed: int) -> tuple[list, list]:
    """Shuffle with a fixed seed and hold out test_share of the rows (at least one)."""
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    n_test = max(1, round(len(rows) * test_share))
    return rows[n_test:], rows[:n_test]


def evaluate(texts: list[str], labels: list[str], test_share: float = 0.25, seed: int = 42,
             alpha: float = 1.0) -> tuple[float, int, int, list[tuple[str, str, str]]]:
    """Train on a seeded split and return (accuracy, train size, test size, misses)."""
    if len(texts) < 2:
        raise ValueError("need at least 2 rows to evaluate")
    train, test = split(list(zip(texts, labels)), test_share, seed)
    model = NaiveBayes(alpha).fit([t for t, _ in train], [y for _, y in train])
    misses = []
    for text, label in test:
        guess = model.predict_proba(text)[0][0]
        if guess != label:
            misses.append((text, label, guess))
    return 1 - len(misses) / len(test), len(train), len(test), misses
