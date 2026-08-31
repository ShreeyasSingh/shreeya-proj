"""Natural Language Inference (NLI) scoring for short-answer grading.

Why this module exists
----------------------
The rest of the project scores answers with Sentence-BERT cosine similarity.
Cosine similarity between bi-encoder embeddings measures **topical
relatedness**, not **correctness**, and for grading that distinction is
fatal. Measured against the reference

    "Recursion is when a function calls itself to solve a smaller instance
     of the same problem."

these are the raw cosine scores:

    0.658   CORRECT   "A function that invokes itself on a smaller input..."
    0.636   CORRECT   "It's when a method keeps calling itself..."
    0.891   WRONG     "Recursion is when a function never calls itself at all."
    0.850   WRONG     "Recursion is when a function calls another function..."
    0.731   SOUP      "recursion function itself smaller problem same"

The ranking is *inverted*: the wrong answers score higher than the correct
ones, because a correct paraphrase deliberately uses different words (which
lowers cosine) while a wrong answer that copies the reference's vocabulary
and sentence shape scores near-perfect. No threshold, calibration window or
blend weight can repair an inverted ranking — the signal itself is wrong.

A cross-encoder trained on NLI fixes this because it reads both texts
*together* and is **directional**: it asks "does this answer entail this
claim?" rather than "are these two texts about the same topic?". On the same
pairs it cleanly separates them (max contradiction over both directions):

    0.038 / 0.001   the two CORRECT answers
    1.000 / 0.997   the two WRONG answers

Notes on usage
--------------
- Entailment is evaluated **question-conditioned**: the question text is
  prepended to the student's answer. Student answers are full of unresolved
  pronouns ("It is when a function calls itself") which an NLI model cannot
  resolve on its own — that answer scores 0.007 entailment bare, but 0.996
  once the question supplies the antecedent.
- The model is optional. If it cannot be loaded (no network on first run,
  for example) ``available`` is False and the graders fall back to the
  similarity-only path rather than crashing.
"""

from __future__ import annotations

import hashlib
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT_NLI_MODEL = "cross-encoder/nli-deberta-v3-base"
DEFAULT_CACHE_DIR = Path("data/processed")

# Max characters fed to the cross-encoder per side. Long inputs are the main
# cost driver and student answers are short by construction.
MAX_CHARS = 1000


@dataclass(frozen=True)
class NliProbs:
    """Softmax probabilities over the three NLI classes."""

    contradiction: float
    entailment: float
    neutral: float

    @property
    def is_contradiction(self) -> bool:
        return self.contradiction > max(self.entailment, self.neutral)


NEUTRAL_PROBS = NliProbs(contradiction=0.0, entailment=0.0, neutral=1.0)


def _hash(premise: str, hypothesis: str) -> str:
    return hashlib.sha1(f"{premise}\x00{hypothesis}".encode("utf-8")).hexdigest()


def _softmax(row: np.ndarray) -> np.ndarray:
    e = np.exp(row - np.max(row))
    return e / e.sum()


def question_conditioned(question: str, answer: str) -> str:
    """Build the NLI premise from a question + the student's answer.

    Supplying the question resolves the pronouns that short student answers
    lean on. Without it, "It is when a function calls itself" scores 0.007
    entailment against "Recursion is when a function calls itself"; with it,
    0.996.
    """
    question = (question or "").strip()
    answer = (answer or "").strip()
    if not question:
        return answer
    return f"{question} {answer}"


class NliScorer:
    """Cross-encoder NLI scorer with an on-disk cache.

    Mirrors ``BertScorer``'s shape (lazy model load, dict cache keyed by a
    hash of the inputs, ``save_cache()``) so both models behave the same way
    from the graders' point of view.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_NLI_MODEL,
        cache_path: Path | str | None = None,
        enabled: bool = True,
    ) -> None:
        self.model_name = model_name
        self.enabled = enabled
        self._model = None
        self._load_failed = False
        if cache_path is None:
            safe = model_name.replace("/", "__")
            cache_path = DEFAULT_CACHE_DIR / f"nli_cache_{safe}.pkl"
        self.cache_path = Path(cache_path) if cache_path else None
        self._cache: dict[str, tuple[float, float, float]] = self._load_cache()
        self._label_index: dict[str, int] = {}

    # -- model -------------------------------------------------------------

    @property
    def available(self) -> bool:
        """Whether NLI scoring can actually run.

        False when disabled explicitly or when the model failed to load (e.g.
        first run with no network). Callers fall back to similarity-only
        grading instead of failing.
        """
        if not self.enabled or self._load_failed:
            return False
        return self._get_model() is not None

    def _get_model(self):
        if self._model is not None or self._load_failed:
            return self._model
        try:
            from sentence_transformers import CrossEncoder

            model = CrossEncoder(self.model_name)
            id2label = getattr(model.config, "id2label", {}) or {}
            self._label_index = {
                str(v).lower(): int(k) for k, v in id2label.items()
            }
            missing = {"contradiction", "entailment", "neutral"} - set(
                self._label_index
            )
            if missing:
                raise ValueError(
                    f"NLI model {self.model_name} is missing labels: {missing}"
                )
            self._model = model
        except Exception:
            # Offline, model unavailable, or an unexpected label scheme.
            # Degrade to similarity-only grading rather than breaking the app.
            self._load_failed = True
            self._model = None
        return self._model

    # -- cache -------------------------------------------------------------

    def _load_cache(self) -> dict[str, tuple[float, float, float]]:
        if not self.cache_path:
            return {}
        try:
            with self.cache_path.open("rb") as fh:
                return pickle.load(fh)
        except (FileNotFoundError, pickle.UnpicklingError, EOFError):
            return {}
        except Exception:
            return {}

    def save_cache(self) -> None:
        if not self.cache_path or not self._cache:
            return
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_path.open("wb") as fh:
                pickle.dump(self._cache, fh)
        except OSError:
            pass

    # -- scoring -----------------------------------------------------------

    def predict(self, pairs: list[tuple[str, str]]) -> list[NliProbs]:
        """Score ``(premise, hypothesis)`` pairs.

        Returns ``NEUTRAL_PROBS`` for every pair when the model is
        unavailable, which makes NLI a no-op contribution in the graders'
        formulas rather than a hard failure.
        """
        if not pairs:
            return []
        if not self.available:
            return [NEUTRAL_PROBS] * len(pairs)

        trimmed = [(p[:MAX_CHARS], h[:MAX_CHARS]) for p, h in pairs]
        keys = [_hash(p, h) for p, h in trimmed]

        # Dedupe uncached pairs so repeated answers cost one forward pass.
        todo: dict[str, tuple[str, str]] = {}
        for key, pair in zip(keys, trimmed):
            if key not in self._cache:
                todo.setdefault(key, pair)

        if todo:
            todo_keys = list(todo)
            todo_pairs = [todo[k] for k in todo_keys]
            try:
                raw = self._model.predict(todo_pairs, batch_size=16)
            except Exception:
                self._load_failed = True
                return [NEUTRAL_PROBS] * len(pairs)
            ci = self._label_index["contradiction"]
            ei = self._label_index["entailment"]
            ni = self._label_index["neutral"]
            for key, row in zip(todo_keys, np.asarray(raw, dtype=float)):
                p = _softmax(np.asarray(row, dtype=float))
                self._cache[key] = (float(p[ci]), float(p[ei]), float(p[ni]))

        return [NliProbs(*self._cache[k]) for k in keys]

    def entailment(self, premise: str, hypothesis: str) -> NliProbs:
        return self.predict([(premise, hypothesis)])[0]

    def bidirectional_contradiction(self, a: str, b: str) -> float:
        """Strongest contradiction signal in either direction.

        Contradiction is close to symmetric in practice, but checking both
        directions is more robust to which side happens to carry the negation
        or the more specific claim.

        Both arguments must be **declarative sentences**. Do not pass a
        question-conditioned premise here: an NLI model treats the second
        argument as a hypothesis, and an interrogative hypothesis produces
        meaningless output. Measured on a correct answer, passing
        "What is recursion? A function that invokes itself..." as the
        hypothesis reports contradiction 0.944, versus 0.038 for the bare
        answer — enough to zero out a correct answer. Question conditioning
        belongs on the entailment path only (see ``question_conditioned``).
        """
        if not a.strip() or not b.strip():
            return 0.0
        fwd, rev = self.predict([(a, b), (b, a)])
        return max(fwd.contradiction, rev.contradiction)
