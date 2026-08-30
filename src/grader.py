"""Top-level graders.

Two graders live here:

- ``BertGrader``  — the production path. Uses Sentence-BERT only. This is the
  one the Streamlit app uses for actual classroom grading.
- ``ComparisonGrader`` — runs both TF-IDF and BERT for the report's
  empirical-evidence section (justifies the choice of BERT). Not used in the UI.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import pandas as pd

from .bert_model import BertScorer
from .feedback import ConceptFeedback, concept_feedback, length_confidence
from .tfidf_model import TfidfScorer


DEFAULT_MAX_MARK = 5.0

# Calibration window for production grading: typical SBERT cosine values for
# *correct* short answers cluster around 0.6–0.85, while *clearly wrong* ones
# sit below 0.2. A raw `similarity * max_mark` would punish correct paraphrases
# (cosine ~0.6 -> 3/5). We linearly stretch the [LOW, HIGH] window onto
# [0, max_mark] for the teacher app.
CALIBRATION_LOW = 0.20
CALIBRATION_HIGH = 0.80

# Final mark blends overall cosine similarity with how many concepts of the
# reference the student actually covered. Pure cosine is misleading: a wrong
# answer like "human body has 100 bones" can score 0.5 against a 50-word
# anatomy reference just because "human body" is shared. Concept coverage
# (how many sentences/clauses of the reference were addressed) is much more
# faithful to whether the student got it right.
MARK_BLEND_COSINE = 0.4
MARK_BLEND_COVERAGE = 0.6

# Cosine-similarity range where the grader is least confident — answers in
# this band share some vocabulary with the reference but the model can't
# distinguish "correct paraphrase" from "wrong but topically-related". The
# teacher should manually review these.
REVIEW_BAND_LOW = 0.35
REVIEW_BAND_HIGH = 0.70

# `length_confidence` (see feedback.py) scales down how much we trust raw
# cosine similarity when the student's answer is much shorter than what
# it's being compared against, so a lone shared keyword can't buy marks
# through cosine alone. It's applied per-concept in `concept_feedback` and,
# below, at the whole-answer level too.
#
# Below `MIN_CONFIDENCE_FOR_CREDIT`, the student's answer is short enough
# (relative to the reference) that it *cannot* contain genuine explanatory
# content — e.g. one word against a 40-word reference. Rather than doling
# out a small residual mark that's really just a keyword-overlap artifact
# (confusing to a teacher: "0.17/5, 59% match, review?"), we floor the mark
# to exactly 0. This mirrors how a real teacher would grade a one-word
# non-answer: flat zero, not partial credit, and no manual-review flag
# needed since there's nothing ambiguous about it.
MIN_CONFIDENCE_FOR_CREDIT = 0.15

# Column names for the per-student row dict. Centralised so the streamlit
# app, the bulk grader, and any CSV consumer all agree on the schema.
COL_STUDENT_ID = "student_id"
COL_TOTAL_MARK = "total_mark"
COL_TOTAL_MAX = "total_max"
COL_PERCENTAGE = "percentage"
COL_NEEDS_REVIEW = "needs_review"


def q_mark_col(i: int) -> str:
    return f"q{i + 1}_mark"


def q_similarity_col(i: int) -> str:
    return f"q{i + 1}_similarity"


def needs_review(similarity: float) -> bool:
    return REVIEW_BAND_LOW <= similarity <= REVIEW_BAND_HIGH


def similarity_to_mark(similarity: float, max_mark: float = DEFAULT_MAX_MARK) -> float:
    """Linear scaling from cosine [0,1] to mark [0, max_mark].

    Used by the report's ComparisonGrader so the TF-IDF vs BERT comparison
    is apples-to-apples on the raw cosine.
    """
    return float(max(0.0, min(1.0, similarity)) * max_mark)


def calibrated_similarity_to_mark(
    similarity: float,
    max_mark: float = DEFAULT_MAX_MARK,
    lo: float = CALIBRATION_LOW,
    hi: float = CALIBRATION_HIGH,
) -> float:
    """Calibrated mapping used by the production teacher app.

    Below ``lo`` -> 0 marks (clearly wrong).
    Above ``hi`` -> full marks (essentially correct).
    Linear interpolation in between.
    """
    if hi <= lo:
        raise ValueError("hi must be greater than lo")
    s = float(similarity)
    if s <= lo:
        return 0.0
    if s >= hi:
        return float(max_mark)
    return float(max_mark * (s - lo) / (hi - lo))


def calibrated_fraction(
    similarity: float,
    lo: float = CALIBRATION_LOW,
    hi: float = CALIBRATION_HIGH,
) -> float:
    """Same calibration as ``calibrated_similarity_to_mark`` but returns [0, 1]."""
    s = float(similarity)
    if s <= lo:
        return 0.0
    if s >= hi:
        return 1.0
    return (s - lo) / (hi - lo)


def blend_mark(
    similarity: float,
    coverage: float,
    max_mark: float = DEFAULT_MAX_MARK,
    cosine_weight: float = MARK_BLEND_COSINE,
    coverage_weight: float = MARK_BLEND_COVERAGE,
) -> float:
    """Combine calibrated similarity with concept coverage.

    Default weights match the production app (40% cosine / 60% coverage).
    Optional ``cosine_weight`` / ``coverage_weight`` let the tuning script
    sweep alternatives without mutating module constants. Weights are
    normalised so they need not sum to 1.
    """
    total = cosine_weight + coverage_weight
    if total <= 0:
        raise ValueError("cosine_weight + coverage_weight must be > 0")
    cosine_part = calibrated_fraction(similarity)
    blended = (cosine_weight * cosine_part + coverage_weight * coverage) / total
    return float(max(0.0, min(1.0, blended)) * max_mark)


# ---------------------------------------------------------------------------
# BERT-only grader (production)
# ---------------------------------------------------------------------------

@dataclass
class QuestionGrade:
    question: str
    student_answer: str
    reference_answer: str
    similarity: float
    mark: float
    max_mark: float
    feedback: list[ConceptFeedback] = field(default_factory=list)

    @property
    def needs_review(self) -> bool:
        # Flag for manual review when either signal is borderline:
        # cosine in the band where SBERT can't distinguish right-vs-wrong,
        # or the final mark itself sits in the middle of the range.
        if self.max_mark <= 0:
            return False
        mark_fraction = self.mark / self.max_mark
        return (
            needs_review(self.similarity)
            or 0.30 <= mark_fraction <= 0.70
        )


def grades_to_row(student_id: str, grades: list[QuestionGrade]) -> dict:
    """Flatten a list of per-question grades into a single dict row.

    Used by both the bulk grader and the single-student UI path so the
    schema stays consistent.
    """
    row: dict = {COL_STUDENT_ID: student_id}
    total = 0.0
    total_max = 0.0
    review_count = 0
    for i, g in enumerate(grades):
        row[q_mark_col(i)] = round(g.mark, 2)
        row[q_similarity_col(i)] = round(g.similarity, 4)
        if g.needs_review:
            review_count += 1
        total += g.mark
        total_max += g.max_mark
    row[COL_TOTAL_MARK] = round(total, 2)
    row[COL_TOTAL_MAX] = round(total_max, 2)
    row[COL_PERCENTAGE] = round(100.0 * total / total_max, 2) if total_max else 0.0
    row[COL_NEEDS_REVIEW] = review_count
    return row


class BertGrader:
    """SBERT-only grader for the teacher app."""

    def __init__(self, bert: BertScorer | None = None) -> None:
        self.bert = bert or BertScorer()

    def grade_question(
        self,
        student_answer: str,
        reference_answer: str,
        question: str = "",
        max_mark: float = DEFAULT_MAX_MARK,
        with_feedback: bool = True,
    ) -> QuestionGrade:
        if not student_answer or not student_answer.strip():
            return QuestionGrade(
                question=question,
                student_answer=student_answer or "",
                reference_answer=reference_answer,
                similarity=0.0,
                mark=0.0,
                max_mark=max_mark,
                feedback=[],
            )

        # Always compute concept coverage — the mark blends cosine + coverage,
        # so coverage is needed even when the UI doesn't display the breakdown.
        from .feedback import split_into_concepts
        concepts = split_into_concepts(reference_answer)
        self.bert.encode([student_answer, reference_answer] + concepts)

        sim = self.bert.score(student_answer, reference_answer)
        fb = concept_feedback(student_answer, reference_answer, self.bert)

        if fb:
            coverage = sum(1 for f in fb if f.covered) / len(fb)
            mark = blend_mark(sim, coverage, max_mark)
        else:
            mark = calibrated_similarity_to_mark(sim, max_mark)

        # Guard against short/keyword-only answers riding cosine similarity's
        # baseline overlap bias to a nonzero mark despite covering none of
        # the reference's actual content. See `length_confidence` docstring.
        confidence = length_confidence(student_answer, reference_answer)
        if confidence < MIN_CONFIDENCE_FOR_CREDIT:
            # Too short to possibly contain genuine explanatory content for
            # this reference (e.g. one word against a 40-word answer). Flat
            # zero, and don't surface the raw cosine "match %" either — at
            # this length it's a keyword-overlap artifact, not a real
            # signal, and showing it (e.g. "59% match") would mislead a
            # teacher into thinking the answer was substantively close.
            mark = 0.0
            sim = 0.0
        else:
            mark *= confidence

        return QuestionGrade(
            question=question,
            student_answer=student_answer,
            reference_answer=reference_answer,
            similarity=sim,
            mark=mark,
            max_mark=max_mark,
            feedback=fb if with_feedback else [],
        )

    def grade_exam(
        self,
        student_answers: list[str],
        reference_answers: list[str],
        questions: list[str] | None = None,
        max_marks: list[float] | None = None,
        with_feedback: bool = True,
    ) -> list[QuestionGrade]:
        n = len(student_answers)
        if len(reference_answers) != n:
            raise ValueError("student_answers and reference_answers length mismatch")
        questions = questions or [""] * n
        max_marks = max_marks or [DEFAULT_MAX_MARK] * n
        if len(questions) != n or len(max_marks) != n:
            raise ValueError("questions/max_marks must match number of answers")

        return [
            self.grade_question(s, r, q, mm, with_feedback=with_feedback)
            for s, r, q, mm in zip(student_answers, reference_answers, questions, max_marks)
        ]

    def grade_class(
        self,
        students: list[dict],
        exam: list[dict],
    ) -> list[dict]:
        """Bulk grade many students at once.

        ``students`` is a list of ``{"student_id": str, "answers": [str, ...]}``
        where ``answers[i]`` corresponds to ``exam[i]``. ``exam`` is a list of
        ``{"question": str, "reference": str, "max_mark": float}``.

        Returns one dict per student with per-question marks and a total.
        """
        questions = [q["question"] for q in exam]
        refs = [q["reference"] for q in exam]
        max_marks = [float(q.get("max_mark", DEFAULT_MAX_MARK)) for q in exam]

        all_texts = list(refs)
        for st in students:
            all_texts.extend(st["answers"])
        self.bert.encode(all_texts)
        self.bert.save_cache()

        out = []
        for st in students:
            grades = self.grade_exam(
                st["answers"], refs, questions, max_marks, with_feedback=False
            )
            out.append(grades_to_row(st["student_id"], grades))
        return out


# ---------------------------------------------------------------------------
# Comparison grader (used only by the report's evaluation script)
# ---------------------------------------------------------------------------

@dataclass
class GradeResult:
    tfidf_score: float
    bert_score: float
    tfidf_predicted_mark: float
    bert_predicted_mark: float
    bert_production_mark: float


class ComparisonGrader:
    """Used only by ``scripts/run_comparison.py`` for the report's evaluation
    table — not used in the teacher UI.

    Evaluates three scoring paths against human marks:
    - TF-IDF cosine → ``similarity_to_mark``
    - SBERT cosine → ``similarity_to_mark`` (``bert_cosine``)
    - SBERT production blend (calibrated cosine + concept coverage), the
      same formula the Streamlit app ships
    """

    def __init__(
        self,
        tfidf: TfidfScorer | None = None,
        bert: BertScorer | None = None,
    ) -> None:
        self.tfidf = tfidf or TfidfScorer()
        self.bert = bert or BertScorer()
        self._prod = BertGrader(bert=self.bert)

    def fit_tfidf(self, corpus: Iterable[str]) -> None:
        self.tfidf.fit(corpus)

    def grade(self, student: str, reference: str) -> GradeResult:
        t = self.tfidf.score(student, reference)
        b = self.bert.score(student, reference)
        prod = self._prod.grade_question(
            student, reference, max_mark=DEFAULT_MAX_MARK, with_feedback=False
        )
        return GradeResult(
            tfidf_score=t,
            bert_score=b,
            tfidf_predicted_mark=similarity_to_mark(t),
            bert_predicted_mark=similarity_to_mark(b),
            bert_production_mark=prod.mark,
        )

    def grade_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        if not {"student_answer", "ref_answer"}.issubset(df.columns):
            raise ValueError(
                "DataFrame must have 'student_answer' and 'ref_answer' columns"
            )
        students = df["student_answer"].fillna("").astype(str).tolist()
        refs = df["ref_answer"].fillna("").astype(str).tolist()
        t_scores = self.tfidf.score_batch(students, refs)
        b_scores = self.bert.score_batch(students, refs)
        # Production path reuses the same BertScorer (and its embedding cache).
        prod_marks = [
            self._prod.grade_question(
                s, r, max_mark=DEFAULT_MAX_MARK, with_feedback=False
            ).mark
            for s, r in zip(students, refs)
        ]
        out = df.copy()
        out["tfidf_score"] = t_scores
        out["bert_score"] = b_scores
        out["tfidf_predicted_mark"] = [similarity_to_mark(s) for s in t_scores]
        out["bert_predicted_mark"] = [similarity_to_mark(s) for s in b_scores]
        out["bert_production_mark"] = prod_marks
        return out
