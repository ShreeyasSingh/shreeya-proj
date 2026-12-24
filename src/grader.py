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
from .entailment import NliScorer, question_conditioned
from .feedback import (
    ConceptFeedback,
    concept_feedback,
    length_confidence,
    structure_confidence,
)
from .tfidf_model import TfidfScorer


DEFAULT_MAX_MARK = 5.0

# Calibration window for production grading.
#
# Measured SBERT cosine on this project's benchmark (see tests/grading_cases.py):
# genuinely unrelated text sits near 0.00-0.15, but *same-topic-but-wrong*
# answers sit at 0.55-0.90 — overlapping the correct answers completely. The
# old 0.20 floor therefore handed most of the mark to anything vaguely on
# topic. The window is now tight enough that cosine only speaks up when the
# wording really is close, and it is no longer the dominant term in the mark.
CALIBRATION_LOW = 0.45
CALIBRATION_HIGH = 0.85

# Final mark blends whole-answer cosine similarity with concept coverage.
#
# Coverage now comes from a BERT cross-encoder asking "does this answer
# actually assert this claim?" (see feedback.concept_feedback) rather than
# from a cosine threshold, so it is far more trustworthy than the raw
# similarity and carries almost all of the weight. Cosine is retained only
# as a small relevance term so on-topic near-misses degrade smoothly instead
# of snapping to zero.
#
# 0.10/0.90 was selected by sweeping the blend against tests/grading_cases.py:
# higher cosine weight consistently let vague, on-topic non-answers back over
# the line (it is precisely the signal that cannot tell them apart).
MARK_BLEND_COSINE = 0.10
MARK_BLEND_COVERAGE = 0.90

# A student answer that *contradicts* the reference is worse than one that
# says nothing: it is a confidently wrong answer. Cosine cannot detect this
# at all ("a function never calls itself" scores 0.89 against "a function
# calls itself"), which is why the NLI cross-encoder exists. Above this
# probability the mark is floored to zero and the answer is flagged for
# review so the teacher sees why.
CONTRADICTION_VETO = 0.5

# A concept only counts toward the contradiction check if the student
# actually wrote about it. Contradicting a claim requires having addressed
# it; saying nothing about it is not disagreement. Cosine similarity between
# the answer and the concept is used as that "did they go near this?" gate.
CONTRADICTION_CONCEPT_SIMILARITY_GATE = 0.5

# Cosine must never *originate* credit, only modulate it.
#
# Because the mark is a weighted sum, the cosine term used to leak a sliver of
# credit to answers that stated nothing at all: a vague non-answer covering 2%
# of the reference still collected ~0.14/5 purely for being on-topic. A mark
# like that is noise, not partial credit, and it reads as an endorsement to
# whoever sees the gradebook.
#
# Below this coverage the student has not asserted any part of the reference,
# so the mark is zero no matter how topically similar the wording is. 0.20 is
# the lowest floor that zeroes every wrong answer in tests/grading_cases.py;
# higher floors score identically, so this is the least aggressive setting
# that does the job.
MIN_COVERAGE_FOR_CREDIT = 0.20

# A point the cross-encoder is this confident the student stated counts as
# fully stated. Without it, a correct answer in the student's own words lost
# marks only because the model is a little less sure of a paraphrase than of
# a near-copy (0.85 vs 0.93 on the same point), which penalised the very
# answers BERT-based grading exists to reward. Only the meaning (NLI) score
# is rounded up, never cosine. Wrong answers are still zeroed by the
# contradiction, keyword-soup and coverage checks below: on the benchmark
# the highest mark any wrong answer gets is 0.40/5, with or without this.
FULL_CREDIT_CONFIDENCE = 0.80


def _point_credit(score: float) -> float:
    """Credit for one point: full above FULL_CREDIT_CONFIDENCE, else as scored."""
    return 1.0 if score >= FULL_CREDIT_CONFIDENCE else float(score)

# ...unless the student clearly stated at least one concept. On a long
# reference, mean coverage is low by construction for an answer that only
# addresses part of it, and the floor would then flatten a genuinely partial
# answer to zero. If any single concept scores this well, the student has
# demonstrably asserted something and the floor does not apply. Wrong and
# vague answers never reach this on any concept, so it costs nothing in
# safety.
CONCEPT_SCORE_EXEMPTING_FLOOR = 0.5

# Final dead zone: anything below this fraction of the max mark is rounded to
# a clean 0 rather than shown as "0.07 / 5".
MARK_EPSILON_FRACTION = 0.02

# The "did the answer entail the whole reference?" fallback only applies to
# references this short (in concepts). Beyond it, the clauses are genuinely
# separate facts that must each be earned, and asking a cross-encoder to judge
# entailment of a many-claim hypothesis is unreliable in both directions.
MAX_CONCEPTS_FOR_WHOLE_REFERENCE_FALLBACK = 2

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


def q_result_col(i: int) -> str:
    return f"q{i + 1}_result"


def q_feedback_col(i: int) -> str:
    return f"q{i + 1}_feedback"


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
    coverage: float = 0.0
    contradiction: float = 0.0
    graded_with_nli: bool = False
    # structure_confidence: ~1.0 for prose, toward 0 for keyword soup.
    structure: float = 1.0

    @property
    def contradicted(self) -> bool:
        """The answer asserts something that conflicts with the reference."""
        return self.contradiction >= CONTRADICTION_VETO

    @property
    def needs_review(self) -> bool:
        if self.max_mark <= 0:
            return False
        # A contradiction is a confident zero, but it's exactly the case a
        # teacher should eyeball — the model is claiming the student said the
        # opposite of the reference.
        if self.contradicted:
            return True
        mark_fraction = self.mark / self.max_mark
        if 0.30 <= mark_fraction <= 0.70:
            return True
        # Without the cross-encoder the grade rests on cosine alone, which
        # cannot separate "correct paraphrase" from "wrong but on-topic", so
        # the old similarity review band still applies.
        if not self.graded_with_nli:
            return needs_review(self.similarity)
        return False


def grades_to_row(student_id: str, grades: list[QuestionGrade]) -> dict:
    """Flatten a list of per-question grades into a single dict row.

    Used by both the bulk grader and the single-student UI path so the
    schema stays consistent.
    """
    from .student_feedback import verdict, written_feedback

    row: dict = {COL_STUDENT_ID: student_id}
    total = 0.0
    total_max = 0.0
    review_count = 0
    for i, g in enumerate(grades):
        row[q_mark_col(i)] = round(g.mark, 2)
        row[q_similarity_col(i)] = round(g.similarity, 4)
        row[q_result_col(i)] = verdict(g)
        row[q_feedback_col(i)] = written_feedback(g)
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
    """BERT grader for the teacher app.

    Two BERT models cooperate here:

    - a **bi-encoder** (Sentence-BERT) for cosine similarity, which measures
      whether the answer is on-topic and close in wording, and
    - a **cross-encoder** fine-tuned on NLI, which reads the answer and the
      reference together and judges whether the answer actually *asserts*
      the reference's claims (and whether it contradicts them).

    The cross-encoder does the real grading work. Cosine alone ranks wrong
    answers *above* correct ones on this project's benchmark — a negated
    answer scores 0.89 where a correct paraphrase scores 0.64 — because a
    correct paraphrase deliberately changes the wording while a confidently
    wrong answer keeps it. See ``src/entailment.py`` for the measurements.

    If the cross-encoder cannot be loaded (e.g. offline on first run) the
    grader falls back to the similarity-only path and flags borderline
    answers for review instead of failing.
    """

    def __init__(
        self,
        bert: BertScorer | None = None,
        nli: NliScorer | None = None,
        use_nli: bool = True,
    ) -> None:
        self.bert = bert or BertScorer()
        if nli is None and use_nli:
            nli = NliScorer()
        self.nli = nli if use_nli else None

    @property
    def nli_available(self) -> bool:
        return self.nli is not None and self.nli.available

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
        concepts = split_into_concepts(
            reference_answer, complete_sentences=True, question=question
        )
        self.bert.encode([student_answer, reference_answer] + concepts)

        sim = self.bert.score(student_answer, reference_answer)
        use_nli = self.nli_available
        fb = concept_feedback(
            student_answer,
            reference_answer,
            self.bert,
            nli=self.nli if use_nli else None,
            question=question,
        )

        # Coverage is the mean of the *continuous* per-concept scores. The
        # old version counted booleans over a 0.55 cosine threshold, which
        # on a typical one-sentence reference made 60% of the mark a coin
        # flip: any topical answer tripped the threshold and instantly
        # banked full coverage.
        if fb:
            if use_nli:
                coverage = sum(_point_credit(f.score) for f in fb) / len(fb)
            else:
                # Similarity-only fallback: no meaning check to trust, so no
                # rounding up.
                coverage = sum(f.score for f in fb) / len(fb)
            if use_nli and len(fb) <= MAX_CONCEPTS_FOR_WHOLE_REFERENCE_FALLBACK:
                # Splitting a *short* reference into clauses can produce
                # concepts that restate each other ("is the powerhouse of the
                # cell" vs "producing ATP through cellular respiration"). A
                # correct answer often states the shared idea once, which the
                # mean over clauses then scores as only half-covered. So also
                # ask whether the answer entails the reference as a whole and
                # take the better reading.
                #
                # Only for short references. On a long multi-claim reference
                # this fallback is both unnecessary (clauses are genuinely
                # distinct facts, not restatements) and unsafe: entailment
                # over a many-claim hypothesis is out of distribution for the
                # model, so a high score there could hand full marks to an
                # answer covering a fraction of the required content.
                whole = self.nli.entailment(
                    question_conditioned(question, student_answer),
                    reference_answer,
                ).entailment
                coverage = max(coverage, _point_credit(float(whole)))
            # Weights passed explicitly (rather than relying on blend_mark's
            # defaults, which bind at import time) so the tuning script can
            # sweep them by patching the module constants.
            mark = blend_mark(
                sim,
                coverage,
                max_mark,
                cosine_weight=MARK_BLEND_COSINE,
                coverage_weight=MARK_BLEND_COVERAGE,
            )
        else:
            coverage = 0.0
            mark = calibrated_similarity_to_mark(sim, max_mark)

        # Whole-answer contradiction check, in addition to the per-concept
        # one. A student can contradict the reference's overall claim without
        # contradicting any single clause of it.
        # Contradiction is judged against the reference *as a whole*, and
        # deliberately NOT as the max over per-concept contradictions.
        #
        # An NLI model asked whether an answer contradicts a claim the student
        # simply never mentioned tends to answer "contradiction" rather than
        # "neutral". On a 7-sentence reference, an answer made of three
        # *verbatim* sentences from that reference scored 0.986 per-concept
        # contradiction (against the four claims it didn't mention) and was
        # vetoed to 0. Not mentioning a claim means *not covered* — which
        # coverage already accounts for — not *contradicted*.
        #
        # The whole-reference check separates the two cleanly on the same
        # example: 0.002 for the partial-but-correct answers versus 0.995 for
        # a genuinely contradictory one.
        #
        # NB: the bare answer is used here, *not* the question-conditioned
        # premise. The reverse direction would otherwise put an interrogative
        # in the hypothesis slot, which the NLI model cannot interpret — that
        # reported contradiction 0.94 for a correct answer and zeroed it.
        # Two independent contradiction detectors must agree (hence ``min``).
        # Each is reliable in the region where the other is not:
        #
        #   whole-reference: correct on a partial answer (0.002) but fires
        #       spuriously when the answer covers very little of a long
        #       reference (0.847 for one verbatim sentence out of seven).
        #   per-concept:     correct there (0.000), but fires on claims the
        #       student never mentioned unless gated on having addressed them.
        #
        # Requiring both suppresses each one's false positives while keeping
        # genuine contradictions, which score high on both (0.995 / 0.998).
        contradiction = 0.0
        if use_nli:
            whole_reference = self.nli.bidirectional_contradiction(
                student_answer, reference_answer
            )
            addressed = [
                f.contradiction
                for f in fb
                if f.raw_similarity >= CONTRADICTION_CONCEPT_SIMILARITY_GATE
            ]
            contradiction = (
                min(whole_reference, max(addressed, default=0.0))
                if fb
                else whole_reference
            )
            if contradiction >= CONTRADICTION_VETO:
                mark = 0.0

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

        # Keyword soup: the reference's content words with the grammar
        # stripped out. It scores high cosine and can even read as
        # entailment, because every right word is present.
        structure = structure_confidence(student_answer, reference_answer)
        mark *= structure

        # The student asserted essentially none of the reference. Whatever
        # similarity the wording has is topical coincidence, not partial
        # understanding, so it earns nothing. Exempt answers that clearly
        # nailed at least one concept — on a long reference those are partial
        # answers, not empty ones.
        best_concept = max((f.score for f in fb), default=0.0)
        if (
            coverage < MIN_COVERAGE_FOR_CREDIT
            and best_concept < CONCEPT_SCORE_EXEMPTING_FLOOR
        ):
            mark = 0.0

        # Snap noise-level residuals to a clean zero.
        if max_mark > 0 and mark < MARK_EPSILON_FRACTION * max_mark:
            mark = 0.0

        return QuestionGrade(
            question=question,
            student_answer=student_answer,
            reference_answer=reference_answer,
            similarity=sim,
            mark=mark,
            max_mark=max_mark,
            feedback=fb if with_feedback else [],
            coverage=coverage,
            contradiction=contradiction,
            graded_with_nli=use_nli,
            structure=structure,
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

        for st in students:
            if len(st["answers"]) != len(exam):
                raise ValueError(
                    f"Student '{st.get('student_id', '?')}' has "
                    f"{len(st['answers'])} answer(s) but the exam has "
                    f"{len(exam)} question(s)."
                )

        all_texts = list(refs)
        for st in students:
            all_texts.extend(st["answers"])
        self.bert.encode(all_texts)
        self.bert.save_cache()

        out = []
        for st in students:
            # with_feedback=True only keeps the per-point breakdown (it is
            # computed either way) so each row carries written feedback.
            grades = self.grade_exam(
                st["answers"], refs, questions, max_marks, with_feedback=True
            )
            out.append(grades_to_row(st["student_id"], grades))

        # Persist the cross-encoder cache too, so re-grading the same class
        # (or re-running a student) doesn't repeat the NLI forward passes.
        if self.nli is not None:
            self.nli.save_cache()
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
