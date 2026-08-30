"""TF-IDF + cosine similarity baseline."""

from __future__ import annotations

from typing import Iterable

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .preprocessing import tfidf_preprocess


class TfidfScorer:
    """Fits TF-IDF on a corpus and scores (student, reference) pairs."""

    def __init__(self, ngram_range: tuple[int, int] = (1, 1)) -> None:
        self._vectorizer = TfidfVectorizer(
            preprocessor=tfidf_preprocess,
            ngram_range=ngram_range,
            sublinear_tf=True,
        )
        self._fitted = False

    def fit(self, corpus: Iterable[str]) -> "TfidfScorer":
        self._vectorizer.fit(list(corpus))
        self._fitted = True
        return self

    def _ensure_fitted_pairwise(self, student: str, reference: str) -> None:
        if not self._fitted:
            self._vectorizer.fit([student, reference])
            self._fitted = True

    def score(self, student: str, reference: str) -> float:
        """Cosine similarity in [0, 1]."""
        self._ensure_fitted_pairwise(student, reference)
        vecs = self._vectorizer.transform([student, reference])
        sim = cosine_similarity(vecs[0], vecs[1])[0, 0]
        return float(np.clip(sim, 0.0, 1.0))

    def score_batch(
        self, students: list[str], references: list[str]
    ) -> list[float]:
        if len(students) != len(references):
            raise ValueError("students and references must have equal length")
        if not self._fitted:
            self._vectorizer.fit(list(students) + list(references))
            self._fitted = True
        s_vecs = self._vectorizer.transform(students)
        r_vecs = self._vectorizer.transform(references)
        sims = np.array(
            [
                cosine_similarity(s_vecs[i], r_vecs[i])[0, 0]
                for i in range(len(students))
            ]
        )
        return np.clip(sims, 0.0, 1.0).tolist()
