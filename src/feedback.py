"""Per-question feedback for the student.

Given a student's answer and a reference answer, split the reference into
sentences/clauses and tell the teacher which of those concepts the student's
answer is semantically close to (covered) and which they missed.

This is what gives the grade *meaning* in a classroom: a number alone doesn't
help a student improve, but "you covered photosynthesis being a plant process
but missed the bit about converting sunlight to chemical energy" does.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from .bert_model import BertScorer


# Heuristic sentence splitter — avoids the nltk punkt dependency for this path
# and is good enough for short reference answers.
_SENT_SPLIT_RE = re.compile(r"(?<=[\.\!\?])\s+|;\s+|\n+")

# SBERT cosine similarity between a short phrase and a long passage carries a
# baseline "keyword overlap" bias that has nothing to do with the answer
# actually demonstrating understanding: a single word lifted straight from a
# concept (e.g. the literal word "world" appearing in a 20-word sentence
# about the world) can score cosine ~0.55+ even though the student explained
# nothing. Without a length check, a concept like that gets marked
# `covered=True` purely from keyword overlap — which is exactly the kind of
# "keyword matching" this project is supposed to have replaced with real
# semantic scoring. `length_confidence` scales down how much we trust the
# raw cosine signal when the student's text is much shorter than the text
# it's being compared against, so a lone shared keyword can no longer buy a
# "covered" concept (or, at the top level, a nonzero mark) on its own.
# Genuine paraphrases (naturally close in length to what they're explaining)
# are unaffected.
MIN_REFERENCE_WORDS_FOR_LENGTH_GUARD = 6
FULL_CONFIDENCE_LENGTH_RATIO = 0.4


def length_confidence(
    student_answer: str,
    reference_answer: str,
    min_reference_words: int = MIN_REFERENCE_WORDS_FOR_LENGTH_GUARD,
    full_confidence_ratio: float = FULL_CONFIDENCE_LENGTH_RATIO,
) -> float:
    """How much we trust the raw cosine signal, based on answer length.

    Returns 1.0 (no penalty) when either:
    - the reference itself is short (a one-word answer to a one-word
      question is legitimate, e.g. "What is H2O?" -> "water"), or
    - the student's answer is already a reasonable fraction of the
      reference's length.

    Ramps down linearly toward 0.0 as the student's answer gets much shorter
    than the reference, so a lone keyword pasted from a long reference can't
    ride cosine similarity's baseline "topic overlap" bias to a nonzero
    score. Used both at the concept level (in `concept_feedback`) and at the
    whole-answer level (in `BertGrader.grade_question`).
    """
    ref_words = len(reference_answer.split())
    if ref_words < min_reference_words:
        return 1.0
    student_words = len(student_answer.split())
    ratio = student_words / ref_words
    if full_confidence_ratio <= 0:
        return 1.0
    return float(max(0.0, min(1.0, ratio / full_confidence_ratio)))


@dataclass
class ConceptFeedback:
    concept: str
    similarity: float
    raw_similarity: float
    covered: bool


def split_into_concepts(text: str, min_words: int = 3) -> list[str]:
    """Split a reference answer into 'concepts' (sentences / clauses).

    Drops fragments shorter than ``min_words`` words so that punctuation noise
    doesn't pollute the feedback.
    """
    if not text:
        return []
    parts = _SENT_SPLIT_RE.split(text.strip())
    out = []
    for p in parts:
        p = p.strip(" .;,\n\r\t")
        if not p:
            continue
        if len(p.split()) < min_words:
            continue
        out.append(p)
    if not out and text.strip():
        out = [text.strip()]
    return out


def concept_feedback(
    student_answer: str,
    reference_answer: str,
    bert: BertScorer,
    coverage_threshold: float = 0.55,
) -> list[ConceptFeedback]:
    """For each concept in the reference, report whether the student covered it.

    A concept is 'covered' when its cosine similarity with the student's
    answer (using SBERT embeddings), *discounted by length confidence*, is
    at or above ``coverage_threshold``. The length discount stops a short
    answer that merely shares one keyword with a long concept sentence from
    being credited as "covered" — see `length_confidence`.
    """
    concepts = split_into_concepts(reference_answer)
    if not concepts or not student_answer.strip():
        return []

    student_emb = bert.encode([student_answer])  # (1, d)
    concept_embs = bert.encode(concepts)         # (n, d)
    sims = (concept_embs * student_emb).sum(axis=1)  # both rows are L2-normalised

    out = []
    for concept, sim in zip(concepts, sims):
        raw = float(np.clip(sim, 0.0, 1.0))
        confidence = length_confidence(student_answer, concept)
        adjusted = raw * confidence
        out.append(
            ConceptFeedback(
                concept=concept,
                similarity=adjusted,
                raw_similarity=raw,
                covered=adjusted >= coverage_threshold,
            )
        )
    return out


def feedback_summary(feedback: list[ConceptFeedback]) -> str:
    """One-line teacher-facing summary."""
    if not feedback:
        return "No concepts to evaluate."
    covered = [f for f in feedback if f.covered]
    missed = [f for f in feedback if not f.covered]
    return (
        f"Covered {len(covered)} of {len(feedback)} concepts. "
        f"Missed: {len(missed)}."
    )
