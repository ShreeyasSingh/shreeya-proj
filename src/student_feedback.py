"""Written feedback for a student, built from a graded answer.

The grader already knows, for every point of the reference answer, whether
the student stated it, missed it or contradicted it (``ConceptFeedback``).
This module turns that into what the report's feedback module describes:
a verdict (correct / partially correct / incorrect) and a short note that
praises what was right, names what was missing and calls out errors, in
plain words a student can act on.

It only reads the grade; it never changes a mark.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # avoid an import cycle with grader.py
    from .grader import QuestionGrade

VERDICT_CORRECT = "Correct"
VERDICT_PARTIAL = "Partially correct"
VERDICT_INCORRECT = "Incorrect"
VERDICT_NO_ANSWER = "No answer"

# Bands follow the grading benchmark (tests/grading_cases.py): full credit
# from 0.80, and anything above the 0.20 "zero" band earned real credit.
CORRECT_FROM = 0.80
PARTIAL_ABOVE = 0.20

# structure_confidence below this means the answer was mostly a list of the
# reference's keywords with the grammar removed.
KEYWORD_SOUP_BELOW = 0.5


def verdict(grade: "QuestionGrade") -> str:
    if not (grade.student_answer or "").strip():
        return VERDICT_NO_ANSWER
    if grade.contradicted or grade.max_mark <= 0:
        return VERDICT_INCORRECT
    fraction = grade.mark / grade.max_mark
    if fraction >= CORRECT_FROM:
        return VERDICT_CORRECT
    if fraction > PARTIAL_ABOVE:
        return VERDICT_PARTIAL
    return VERDICT_INCORRECT


def _sentence(point: str) -> str:
    point = point.strip().rstrip(".")
    return point[:1].upper() + point[1:] if point else point


def _join(points: list[str]) -> str:
    return "; ".join(_sentence(p) for p in points) + "."


def written_feedback(grade: "QuestionGrade") -> str:
    """A short note for the student about one answer."""
    from .feedback import split_into_concepts

    v = verdict(grade)
    points = grade.feedback
    stated = [f.concept for f in points if f.covered and not f.contradicted]
    missed = [f.concept for f in points if not f.covered and not f.contradicted]
    wrong = [f.concept for f in points if f.contradicted]
    expected = [f.concept for f in points] or split_into_concepts(
        grade.reference_answer, complete_sentences=True, question=grade.question
    )

    if v == VERDICT_NO_ANSWER:
        note = "No answer was given."
        if expected:
            note += " Key points expected: " + _join(expected)
    elif grade.structure < KEYWORD_SOUP_BELOW and v == VERDICT_INCORRECT:
        # Checked before contradiction: a bag of keywords asserts nothing,
        # so "you said the opposite" would be the wrong lesson.
        note = (
            "Your answer lists keywords but does not explain them. Write the "
            "idea out in full sentences to show you understand it."
        )
    elif grade.contradicted:
        note = "Your answer says the opposite of the model answer"
        note += (": " + _join(wrong)) if wrong else "."
        note += " Revisit this topic and check your understanding."
    elif v == VERDICT_CORRECT:
        if missed:
            note = "Good answer. You could also mention: " + _join(missed)
        else:
            note = "Well done. You covered all the key points."
    elif v == VERDICT_PARTIAL:
        note = ""
        if stated:
            note = "You correctly explained: " + _join(stated) + " "
        if missed:
            note += "To improve, also explain: " + _join(missed)
        else:
            note += "Explain these points more fully to get full marks."
    else:
        # Below the credit band, a point the model counted as stated is not
        # trustworthy enough to praise, so list everything as expected.
        note = "Your answer does not state the key points yet."
        if expected:
            note += " Key points expected: " + _join(expected)

    if not grade.graded_with_nli and v != VERDICT_NO_ANSWER:
        note += " (The meaning check was unavailable, so a teacher should review this.)"
    return note.strip()
