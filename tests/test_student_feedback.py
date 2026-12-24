"""Tests for the written student feedback built from a graded answer."""

from src.feedback import ConceptFeedback
from src.grader import QuestionGrade, grades_to_row
from src.student_feedback import (
    VERDICT_CORRECT,
    VERDICT_INCORRECT,
    VERDICT_NO_ANSWER,
    VERDICT_PARTIAL,
    verdict,
    written_feedback,
)

REF = "Recursion is when a function calls itself. It requires a base case to stop."
Q = "What is recursion?"


def point(concept, covered=True, contradiction=0.0):
    return ConceptFeedback(
        concept=concept, similarity=0.0, raw_similarity=0.0,
        covered=covered, score=1.0 if covered else 0.0, contradiction=contradiction,
    )


def grade(mark, points, answer="some answer", contradiction=0.0, structure=1.0, nli=True):
    return QuestionGrade(
        question=Q, student_answer=answer, reference_answer=REF, similarity=0.5,
        mark=mark, max_mark=5.0, feedback=points, contradiction=contradiction,
        graded_with_nli=nli, structure=structure,
    )


CALLS = "Recursion is when a function calls itself"
BASE = "Recursion requires a base case to stop"


def test_correct_answer_is_praised():
    g = grade(5.0, [point(CALLS), point(BASE)])
    assert verdict(g) == VERDICT_CORRECT
    assert "covered all the key points" in written_feedback(g)


def test_partial_answer_names_what_is_right_and_what_is_missing():
    g = grade(2.5, [point(CALLS), point(BASE, covered=False)])
    assert verdict(g) == VERDICT_PARTIAL
    note = written_feedback(g)
    assert "You correctly explained: " + CALLS in note
    assert "also explain: " + BASE in note


def test_partial_answer_with_nothing_missing_does_not_repeat_points():
    g = grade(3.0, [point(CALLS), point(BASE)])
    note = written_feedback(g)
    assert "also explain" not in note
    assert "more fully" in note


def test_contradiction_names_the_contradicted_point():
    g = grade(0.0, [point(CALLS, covered=False, contradiction=0.99), point(BASE, covered=False)],
              contradiction=0.99)
    assert verdict(g) == VERDICT_INCORRECT
    assert "opposite of the model answer: " + CALLS in written_feedback(g)


def test_keyword_soup_is_told_to_write_sentences_not_that_it_contradicts():
    g = grade(0.0, [point(CALLS, covered=False, contradiction=0.99)],
              contradiction=0.99, structure=0.1)
    note = written_feedback(g)
    assert "keywords" in note and "opposite" not in note


def test_blank_answer_lists_the_expected_points():
    g = grade(0.0, [], answer="")
    assert verdict(g) == VERDICT_NO_ANSWER
    note = written_feedback(g)
    assert "No answer was given" in note
    assert BASE in note  # the reference's points, rewritten as full sentences


def test_low_mark_does_not_praise_a_point():
    g = grade(0.5, [point(CALLS), point(BASE, covered=False)])
    assert verdict(g) == VERDICT_INCORRECT
    assert "correctly" not in written_feedback(g)


def test_similarity_only_grading_asks_for_review():
    g = grade(5.0, [point(CALLS), point(BASE)], nli=False)
    assert "teacher should review" in written_feedback(g)


def test_rows_carry_result_and_feedback_columns():
    row = grades_to_row("S1", [grade(5.0, [point(CALLS), point(BASE)])])
    assert row["q1_result"] == VERDICT_CORRECT
    assert row["q1_feedback"].startswith("Well done")
