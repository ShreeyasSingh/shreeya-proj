"""Sentence-BERT semantic similarity scorer with on-disk embedding cache."""

from __future__ import annotations

import hashlib
import pickle
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer, util

from .preprocessing import bert_preprocess


DEFAULT_MODEL = "sentence-transformers/all-mpnet-base-v2"
DEFAULT_CACHE_DIR = Path("data/processed")


def _hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def _cache_path_for(model_name: str) -> Path:
    safe = model_name.replace("/", "__")
    return DEFAULT_CACHE_DIR / f"bert_cache_{safe}.pkl"


class BertScorer:
    """Encodes texts with SBERT and returns cosine similarity in [0, 1]."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        cache_path: Path | str | None = None,
    ) -> None:
        self.model_name = model_name
        self._model: SentenceTransformer | None = None
        if cache_path is None:
            cache_path = _cache_path_for(model_name)
        self.cache_path = Path(cache_path) if cache_path else None
        self._cache: dict[str, np.ndarray] = self._load_cache()

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def _load_cache(self) -> dict[str, np.ndarray]:
        if not self.cache_path:
            return {}
        try:
            with self.cache_path.open("rb") as fh:
                return pickle.load(fh)
        except (FileNotFoundError, pickle.UnpicklingError, EOFError):
            return {}

    def _save_cache(self) -> None:
        if not self.cache_path:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self.cache_path.open("wb") as fh:
            pickle.dump(self._cache, fh)

    def _encode_one(self, text: str) -> np.ndarray:
        prepped = bert_preprocess(text)
        key = _hash(prepped)
        if key in self._cache:
            return self._cache[key]
        emb = self.model.encode(prepped, convert_to_numpy=True, normalize_embeddings=True)
        self._cache[key] = emb
        return emb

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode a list of texts, using/filling the cache."""
        prepped = [bert_preprocess(t) for t in texts]
        keys = [_hash(p) for p in prepped]
        out = [None] * len(texts)
        missing_idx: list[int] = []
        missing_text: list[str] = []
        for i, (k, p) in enumerate(zip(keys, prepped)):
            if k in self._cache:
                out[i] = self._cache[k]
            else:
                missing_idx.append(i)
                missing_text.append(p)
        if missing_text:
            new_embs = self.model.encode(
                missing_text,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=len(missing_text) > 32,
                batch_size=32,
            )
            for idx, emb in zip(missing_idx, new_embs):
                out[idx] = emb
                self._cache[keys[idx]] = emb
        return np.vstack(out)

    def score(self, student: str, reference: str) -> float:
        s_emb = self._encode_one(student)
        r_emb = self._encode_one(reference)
        sim = float(util.cos_sim(s_emb, r_emb).item())
        return float(np.clip(sim, 0.0, 1.0))

    def score_batch(
        self, students: list[str], references: list[str]
    ) -> list[float]:
        if len(students) != len(references):
            raise ValueError("students and references must have equal length")
        s_embs = self.encode(students)
        r_embs = self.encode(references)
        sims = (s_embs * r_embs).sum(axis=1)
        self._save_cache()
        return np.clip(sims, 0.0, 1.0).tolist()

    def save_cache(self) -> None:
        self._save_cache()
