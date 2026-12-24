"""Tests for the production BertGrader and concept-feedback path."""

import pytest

from src.feedback import (
    concept_feedback,
    feedback_summary,
    split_into_concepts,
)


def test_split_into_concepts_basic():
    text = "Recursion is when a function calls itself. It needs a base case."
    out = split_into_concepts(text)
    assert len(out) == 2
    assert "function calls itself" in out[0]
    assert "base case" in out[1]


def test_split_into_concepts_drops_short_fragments():
    text = "Long sentence about photosynthesis in plants. OK. Short."
    out = split_into_concepts(text, min_words=3)
    assert any("photosynthesis" in c for c in out)
    assert "OK" not in out
    assert "Short" not in out


def test_split_handles_empty():
    assert split_into_concepts("") == []
    assert split_into_concepts("   ") == []


def test_split_into_concepts_merges_short_leadin_fragment():
    # A stray line break (e.g. text pasted from a word processor) can split
    # a sentence's lead-in word onto its own line. It must be merged into
    # the next concept, not silently dropped (which would remove it from
    # concept-coverage feedback entirely).
    text = "Recursion\n\n\nis when a function calls itself.\n\nIt needs a base case."
    out = split_into_concepts(text)
    assert any("Recursion" in c and "calls itself" in c for c in out)
    assert any("base case" in c for c in out)


def test_reference_concepts_resolve_leading_pronouns():
    """'It requires a base case' loses its subject once split off; NLI can't
    judge it, so a student who stated it was scored as missing it."""
    ref = (
        "Recursion is when a function calls itself to solve a smaller "
        "instance of the same problem. It requires a base case to stop."
    )
    out = split_into_concepts(ref, complete_sentences=True)
    assert out == [
        "Recursion is when a function calls itself",
        "Recursion is used to solve a smaller instance of the same problem",
        "Recursion requires a base case to stop",
    ]


def test_reference_concepts_keep_adjective_lists_together():
    ref = (
        "Transmission Control Protocol is a reliable, connection-oriented "
        "protocol used in computer networking. It provides ordered delivery."
    )
    out = split_into_concepts(ref, complete_sentences=True)
    assert out[0].startswith("Transmission Control Protocol is a reliable, connection-oriented")
    assert out[1] == "Transmission Control Protocol provides ordered delivery"


def test_reference_concepts_give_split_clauses_a_subject():
    ref = "The mitochondria is the powerhouse of the cell, producing ATP through cellular respiration."
    assert split_into_concepts(ref, complete_sentences=True) == [
        "The mitochondria is the powerhouse of the cell",
        "The mitochondria is producing ATP through cellular respiration",
    ]


def test_subject_comes_from_the_question_topic():
    """For "What does TCP stand for?" the reference's own subject is the
    answer; the question's topic is used instead so it isn't written into
    every concept."""
    ref = "Transmission Control Protocol is a networking protocol. It provides ordered delivery."
    out = split_into_concepts(ref, complete_sentences=True, question="What does TCP stand for?")
    assert out == [
        "Transmission Control Protocol is a networking protocol",
        "TCP provides ordered delivery",
    ]
    ref = "The mitochondria is the powerhouse of the cell. It produces ATP."
    out = split_into_concepts(
        ref, complete_sentences=True, question="What is the function of the mitochondria?"
    )
    assert out[1] == "The mitochondria produces ATP"


def test_student_text_is_never_rewritten():
    """Student answers are split with the default, which leaves text as written."""
    text = "Recursion is when a function calls itself. It needs a base case."
    assert split_into_concepts(text) == [
        "Recursion is when a function calls itself",
        "It needs a base case",
    ]


def test_feedback_summary_with_no_concepts():
    assert feedback_summary([]) == "No concepts to evaluate."


@pytest.mark.slow
def test_bert_grader_marks_a_correct_answer_well(bert_grader):
    grade = bert_grader.grade_question(
        student_answer=(
            "A function that invokes itself with a smaller input "
            "until it hits a stopping condition."
        ),
        reference_answer=(
            "Recursion is when a function calls itself to solve a "
            "smaller instance of the same problem."
        ),
        question="Define recursion.",
        max_mark=5.0,
    )
    assert 3.0 <= grade.mark <= 5.0, f"expected mark in [3, 5], got {grade.mark}"
    assert grade.similarity > 0.5
    assert grade.max_mark == 5.0


@pytest.mark.slow
def test_bert_grader_handles_empty_answer(bert_grader):
    grade = bert_grader.grade_question(
        student_answer="",
        reference_answer="The mitochondrion is the powerhouse of the cell.",
        max_mark=5.0,
        with_feedback=False,
    )
    assert grade.mark == 0.0
    assert grade.similarity == 0.0


@pytest.mark.slow
def test_concept_feedback_flags_covered_and_missed(bert_scorer):
    reference = (
        "Photosynthesis is the process used by plants to make food. "
        "It converts sunlight into chemical energy. "
        "It happens in the chloroplasts."
    )
    student = "Plants make food using light from the sun."
    fb = concept_feedback(student, reference, bert_scorer)
    assert len(fb) == 3
    chloroplast_fb = next(f for f in fb if "chloroplast" in f.concept.lower())
    assert chloroplast_fb.covered is False, (
        f"chloroplast concept should be missed, got similarity {chloroplast_fb.similarity:.3f}"
    )


@pytest.mark.slow
def test_topical_but_wrong_answer_scores_low(bert_grader):
    """Regression: a wrong answer that shares vocabulary with the reference
    should NOT score high. Caught real failure on 2026-05-07.
    """
    grade = bert_grader.grade_question(
        student_answer="human body has 100 bones",
        reference_answer=(
            "The human body is a highly organized, complex biological structure "
            "composed of cells, tissues, and organs that form systems to sustain "
            "life. It is structured around 11 major organ systems—such as nervous, "
            "circulatory, and muscular—which work collaboratively to maintain "
            "homeostasis, provide structure, facilitate movement, and enable survival"
        ),
        question="Explain about human body",
        max_mark=5.0,
    )
    assert grade.mark < 1.5, (
        f"a topical-but-wrong answer should score < 1.5/5; got {grade.mark}. "
        "If this fails, the cosine-vs-coverage blend in BertGrader regressed."
    )


@pytest.mark.slow
def test_single_keyword_echo_scores_zero(bert_grader):
    """Regression: a one-word answer that just repeats a word from the
    reference should score exactly 0, not a small nonzero mark propped up
    by cosine's baseline keyword-overlap bias. Caught real failure on
    2026-08-14 (see screenshot: "world" -> "what is world?" scored
    0.17/5, 59% match, and was still flagged for review).
    """
    grade = bert_grader.grade_question(
        student_answer="world",
        reference_answer=(
            'The word "world" most often means the planet Earth together '
            "with all of its countries, natural features, and living "
            "people. It can also describe humanity, the entire universe, "
            'or a specific field of human activity, such as the "world of '
            'art."'
        ),
        question="what is world?",
        max_mark=5.0,
    )
    assert grade.mark == 0.0, (
        f"a one-word keyword-echo answer should score exactly 0; got {grade.mark}. "
        "If this fails, the length-confidence guard regressed and cosine's "
        "keyword-overlap bias is leaking through again."
    )
    assert grade.similarity == 0.0, (
        "the displayed match% should not overstate a keyword-overlap "
        f"artifact as real similarity; got {grade.similarity}."
    )
    assert not grade.needs_review, (
        "a clear-cut non-answer shouldn't need manual review — only "
        "genuinely ambiguous middling-confidence answers should."
    )
    assert all(not f.covered for f in grade.feedback), (
        "no concept should be marked 'covered' just because the student's "
        "single word happens to appear inside that concept's sentence."
    )


@pytest.mark.slow
def test_grade_class_bulk(bert_grader):
    exam = [
        {
            "question": "Define recursion.",
            "reference": "A function that calls itself to solve a smaller instance of the same problem.",
            "max_mark": 5.0,
        },
        {
            "question": "What is photosynthesis?",
            "reference": "The process plants use to convert sunlight into chemical energy stored in glucose.",
            "max_mark": 5.0,
        },
    ]
    students = [
        {
            "student_id": "S1",
            "answers": [
                "A function that invokes itself with a smaller input until a base case.",
                "Plants use light from the sun to make food in the form of sugar.",
            ],
        },
        {
            "student_id": "S2",
            "answers": ["I don't know.", "I don't know."],
        },
    ]
    rows = bert_grader.grade_class(students, exam)
    assert len(rows) == 2
    s1, s2 = rows
    assert s1["student_id"] == "S1"
    assert s2["student_id"] == "S2"
    assert s1["total_mark"] > s2["total_mark"], (
        f"S1 ({s1['total_mark']}) should outscore S2 ({s2['total_mark']})"
    )
    assert s1["percentage"] > 50
    assert s2["percentage"] < 50


def test_grade_class_reports_which_student_has_mismatched_answers():
    """A student with the wrong number of answers must fail fast with a
    message naming the student, instead of a bare/confusing length-mismatch
    error from deep inside `grade_exam` (or, worse, a silent misalignment)."""
    from unittest.mock import MagicMock

    from src.grader import BertGrader

    fake_bert = MagicMock()
    grader = BertGrader(bert=fake_bert)

    exam = [{"question": "Q1", "reference": "ref answer", "max_mark": 5.0}]
    students = [{"student_id": "Alice", "answers": ["a", "b"]}]  # 2 vs 1 question

    with pytest.raises(ValueError, match="Alice"):
        grader.grade_class(students, exam)
