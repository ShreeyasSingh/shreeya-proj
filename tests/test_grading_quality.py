"""Grading-quality regression tests.

These exist because of a concrete, reproducible failure: vague and outright
wrong answers were scoring 4.5-5.0 out of 5. The cause was that the mark was
driven by Sentence-BERT cosine similarity, which measures topical relatedness
rather than correctness — and which, measured on the cases below, ranks wrong
answers *above* correct ones:

    cosine vs "Recursion is when a function calls itself to solve a smaller
               instance of the same problem."
        0.658  CORRECT  "A function that invokes itself on a smaller input..."
        0.891  WRONG    "Recursion is when a function never calls itself at all."

The fix routes grading through a BERT cross-encoder doing natural language
inference. The tests here pin the behaviour that fix produced, so a future
tuning change cannot quietly reintroduce the original bug.
"""

import pytest

from src.feedback import structure_confidence
from tests.grading_cases import (
    ALL_CASES,
    CASES,
    FULL,
    PARTIAL,
    Q_MITO,
    Q_PHOTO,
    Q_PHOTO_LONG,
    Q_REC,
    Q_TCP,
    REF_MITO,
    REF_PHOTO,
    REF_PHOTO_LONG,
    REF_REC,
    REF_TCP,
    ZERO,
    in_band,
)


# --- keyword-soup detection (no model needed) ------------------------------

def test_structure_confidence_flags_keyword_soup():
    """Reference content words with the grammar stripped out."""
    assert structure_confidence(
        "photosynthesis plants sunlight chemical energy glucose process convert",
        REF_PHOTO,
    ) == pytest.approx(0.0, abs=0.05)


def test_structure_confidence_spares_verbatim_correct_answer():
    """A verbatim-correct answer copies 100% of content words too.

    What separates it from soup is that it keeps its grammar, so it must not
    be penalised — otherwise a perfect answer scores zero.
    """
    assert structure_confidence(REF_REC, REF_REC) == 1.0


def test_structure_confidence_spares_original_prose():
    assert structure_confidence(
        "A function that invokes itself on a smaller input until a base case.",
        REF_REC,
    ) == 1.0


def test_structure_confidence_ignores_very_short_answers():
    # Too short to judge structurally; length_confidence handles these.
    assert structure_confidence("water", REF_REC) == 1.0


def test_structure_confidence_spares_a_quoted_sentence():
    """Regression: a sentence quoted from the reference was scored as soup.

    "Photosynthesis takes place in the chloroplasts of plant cells" has a
    function-word ratio of 0.33 — below the soup gate — so copying one
    correct sentence out of a long reference was being zeroed. Word order
    distinguishes the two: a quotation reproduces the reference's bigrams
    (1.00 here), keyword soup destroys them (<= 0.50).
    """
    quoted = "Photosynthesis takes place in the chloroplasts of plant cells."
    assert structure_confidence(quoted, REF_PHOTO_LONG) == 1.0


def test_structure_confidence_still_flags_reordered_keywords():
    """The same vocabulary with the word order destroyed is still soup."""
    assert structure_confidence(
        "photosynthesis chloroplasts chlorophyll water roots stomata glucose oxygen",
        REF_PHOTO_LONG,
    ) < 0.5


# --- the headline failures -------------------------------------------------

@pytest.mark.slow
def test_negated_answer_scores_zero(bert_grader):
    """The single worst case: this scored 5.00/5 before the fix.

    Cosine similarity rates it 0.891 against the very claim it denies —
    higher than a correct paraphrase scores — because it copies the
    reference's wording exactly and only flips the meaning.
    """
    grade = bert_grader.grade_question(
        "Recursion is when a function never calls itself at all.",
        REF_REC, Q_REC, 5.0,
    )
    assert grade.mark <= 1.0, f"negated answer scored {grade.mark}"
    assert grade.contradicted
    assert grade.needs_review, "a contradiction should be surfaced to the teacher"


@pytest.mark.slow
def test_wrong_but_topical_answer_scores_zero(bert_grader):
    """Scored 5.00/5 before the fix (cosine 0.850)."""
    grade = bert_grader.grade_question(
        "Recursion is when a function calls another function to loop over an array.",
        REF_REC, Q_REC, 5.0,
    )
    assert grade.mark <= 1.0, f"wrong answer scored {grade.mark}"


@pytest.mark.slow
def test_keyword_soup_scores_zero(bert_grader):
    """Scored 4.47/5 before the fix — the 'it's just keyword matching' case."""
    grade = bert_grader.grade_question(
        "recursion function itself smaller problem same", REF_REC, Q_REC, 5.0
    )
    assert grade.mark <= 1.0, f"keyword soup scored {grade.mark}"


@pytest.mark.slow
def test_vague_non_answer_scores_low(bert_grader):
    """Scored 5.00/5 before the fix (cosine 0.846)."""
    grade = bert_grader.grade_question(
        "Recursion is a programming concept used in computer science.",
        REF_REC, Q_REC, 5.0,
    )
    assert grade.mark <= 2.0, f"vague non-answer scored {grade.mark}"


@pytest.mark.slow
def test_contradictory_science_answer_scores_zero(bert_grader):
    grade = bert_grader.grade_question(
        "Photosynthesis is how plants breathe in oxygen at night.",
        REF_PHOTO, Q_PHOTO, 5.0,
    )
    assert grade.mark <= 1.0


# --- correct answers must survive the crackdown ----------------------------

@pytest.mark.slow
@pytest.mark.parametrize(
    "answer",
    [
        "A function that invokes itself on a smaller input until it reaches a base case.",
        "Recursion is when a function calls itself to solve a smaller instance of the same problem.",
    ],
)
def test_correct_answers_still_score_well(bert_grader, answer):
    grade = bert_grader.grade_question(answer, REF_REC, Q_REC, 5.0)
    assert grade.mark >= 2.5, f"correct answer scored only {grade.mark}"


@pytest.mark.slow
def test_correct_answer_is_not_falsely_contradicted(bert_grader):
    """Regression: a correct answer was being vetoed at contradiction 0.94.

    The cause was running the contradiction check on the *question-conditioned*
    premise, which puts an interrogative in the NLI hypothesis slot. The check
    must use the bare answer.
    """
    grade = bert_grader.grade_question(
        "A function that invokes itself on a smaller input until it reaches a base case.",
        REF_REC, Q_REC, 5.0,
    )
    assert not grade.contradicted, (
        f"correct answer flagged as contradiction ({grade.contradiction:.3f})"
    )
    assert grade.mark > 0.0


@pytest.mark.slow
def test_partial_answer_gets_partial_credit(bert_grader):
    """Half of a two-part reference should not be all-or-nothing."""
    grade = bert_grader.grade_question(
        "It is when a function calls itself.", REF_REC, Q_REC, 5.0
    )
    assert 0.5 <= grade.mark <= 4.0, f"partial answer scored {grade.mark}"


@pytest.mark.slow
def test_pronoun_answer_is_understood(bert_grader):
    """Short answers lean on pronouns; the question supplies the antecedent.

    Without question conditioning "It makes energy for the cell" scores
    ~0.007 entailment and collapses to zero.
    """
    grade = bert_grader.grade_question(
        "It makes energy for the cell.", REF_MITO, Q_MITO, 5.0
    )
    assert grade.mark > 0.5, f"pronoun answer collapsed to {grade.mark}"


# --- whole-benchmark accuracy ----------------------------------------------

@pytest.mark.slow
def test_benchmark_accuracy(bert_grader):
    """Aggregate accuracy over the labeled benchmark.

    Baseline before the cross-encoder was 11/32 on the single-sentence cases.
    The threshold is set below the current 35/40 to leave room for
    model/version drift while still failing loudly on a real regression.
    """
    hits = 0
    for question, reference, answer, band in ALL_CASES:
        grade = bert_grader.grade_question(answer, reference, question, 5.0)
        if in_band(grade.mark / 5.0, band):
            hits += 1
    assert hits >= 30, f"only {hits}/{len(ALL_CASES)} cases graded into the right band"


# --- multi-claim references ------------------------------------------------

@pytest.mark.slow
def test_partial_coverage_of_long_reference_is_not_full_marks(bert_grader):
    """Covering ~3 of 7 claims must not score near-full.

    The reported symptom was a student covering 3 of 7 concepts still
    receiving ~4.9/5.
    """
    answer = (
        "Photosynthesis takes place in the chloroplasts of plant cells. "
        "The green pigment chlorophyll absorbs light energy from the sun. "
        "Oxygen is released into the atmosphere as a waste product."
    )
    grade = bert_grader.grade_question(
        answer, REF_PHOTO_LONG, Q_PHOTO_LONG, 5.0
    )
    assert grade.mark < 3.5, f"3-of-7 coverage scored {grade.mark}"
    assert grade.mark > 0.5, f"3-of-7 coverage collapsed to {grade.mark}"


@pytest.mark.slow
def test_unmentioned_claims_are_not_treated_as_contradictions(bert_grader):
    """Regression: a missing claim was being read as a contradiction.

    An answer built from three *verbatim* sentences of a seven-sentence
    reference scored 0.986 per-concept contradiction — against the four
    claims it simply never mentioned — and was vetoed to 0. Not mentioning
    a claim means *not covered*, which coverage already handles.
    """
    answer = (
        "Photosynthesis takes place in the chloroplasts of plant cells. "
        "The green pigment chlorophyll absorbs light energy from the sun. "
        "Oxygen is released into the atmosphere as a waste product."
    )
    grade = bert_grader.grade_question(
        answer, REF_PHOTO_LONG, Q_PHOTO_LONG, 5.0
    )
    assert not grade.contradicted, (
        f"partial answer flagged as contradiction ({grade.contradiction:.3f})"
    )
    assert grade.mark > 0.0


@pytest.mark.slow
def test_full_coverage_of_long_reference_scores_well(bert_grader):
    answer = (
        "The client sends a SYN to the server, the server answers with a "
        "SYN-ACK, and the client replies with an ACK, after which the "
        "connection is established and data can flow."
    )
    grade = bert_grader.grade_question(answer, REF_TCP, Q_TCP, 5.0)
    assert grade.mark >= 3.5, f"complete answer scored only {grade.mark}"


@pytest.mark.slow
def test_contradicting_a_long_reference_still_scores_zero(bert_grader):
    """The contradiction veto must survive on multi-claim references."""
    grade = bert_grader.grade_question(
        "Photosynthesis takes place in the mitochondria. Chlorophyll "
        "releases light energy. Carbon dioxide is released into the "
        "atmosphere.",
        REF_PHOTO_LONG, Q_PHOTO_LONG, 5.0,
    )
    assert grade.mark == 0.0, f"contradictory answer scored {grade.mark}"


@pytest.mark.slow
def test_mark_scales_with_how_much_of_the_reference_is_covered(bert_grader):
    """More claims covered must mean more marks."""
    one = bert_grader.grade_question(
        "The client sends a SYN packet to the server to start the connection.",
        REF_TCP, Q_TCP, 5.0,
    )
    two = bert_grader.grade_question(
        "The client sends a SYN packet and the server replies with a SYN-ACK packet.",
        REF_TCP, Q_TCP, 5.0,
    )
    allfour = bert_grader.grade_question(
        "The client sends a SYN to the server, the server answers with a "
        "SYN-ACK, and the client replies with an ACK, after which the "
        "connection is established and data can flow.",
        REF_TCP, Q_TCP, 5.0,
    )
    assert one.mark < two.mark < allfour.mark, (
        f"marks did not scale with coverage: {one.mark}, {two.mark}, {allfour.mark}"
    )


@pytest.mark.slow
def test_no_wrong_answer_receives_any_credit(bert_grader):
    """The property that actually matters to a teacher.

    Before the fix, 17 of the 20 wrong/vague answers scored in the "full
    marks" band. Afterwards every one of them scores exactly zero: an answer
    that asserts none of the reference gets nothing, rather than a noise-level
    residual like 0.14/5 collected purely for being on-topic.
    """
    offenders = []
    for question, reference, answer, band in CASES:
        if band != ZERO:
            continue
        grade = bert_grader.grade_question(answer, reference, question, 5.0)
        if grade.mark > 0.0:
            offenders.append((answer, round(grade.mark, 2)))
    assert not offenders, f"wrong answers given credit: {offenders}"


@pytest.mark.slow
def test_zero_band_never_gets_meaningful_credit(bert_grader):
    """Weaker guarantee that also covers the multi-claim references.

    Not ``== 0`` here: on a long reference, the zero band includes answers
    that state one claim correctly out of seven. Those are *incomplete*, not
    *wrong*, and a small proportional mark is the right outcome — but it must
    stay negligible.
    """
    for question, reference, answer, band in ALL_CASES:
        if band != ZERO:
            continue
        grade = bert_grader.grade_question(answer, reference, question, 5.0)
        assert grade.mark / 5.0 <= 0.20, (
            f"{answer[:50]!r} scored {grade.mark}"
        )


@pytest.mark.slow
def test_on_topic_non_answer_scores_exactly_zero(bert_grader):
    """Cosine must not be able to originate credit on its own.

    This answer is entirely on-topic and shares vocabulary with the
    reference, but asserts none of its content. It used to collect a
    fractional mark from the similarity term alone.
    """
    grade = bert_grader.grade_question(
        "It is an HTTP status code returned by a web server.",
        "A 404 status code means the server could not find the requested resource.",
        "What does HTTP status code 404 mean?",
        5.0,
    )
    assert grade.mark == 0.0, f"on-topic non-answer scored {grade.mark}"


@pytest.mark.slow
def test_partial_answers_keep_their_credit(bert_grader):
    """The coverage floor must not flatten genuine partial answers to zero."""
    grade = bert_grader.grade_question(
        "It is when a function calls itself.", REF_REC, Q_REC, 5.0
    )
    assert grade.mark > 1.0, f"partial answer flattened to {grade.mark}"


# --- offline fallback ------------------------------------------------------

@pytest.mark.slow
def test_similarity_only_fallback_still_grades(similarity_only_grader):
    """With the cross-encoder disabled the app must still work.

    Quality is lower (that is the whole point of the cross-encoder), so this
    only asserts it runs, produces a mark in range, and flags the answer for
    review rather than silently presenting a weak grade as authoritative.
    """
    grade = similarity_only_grader.grade_question(
        "A function that invokes itself on a smaller input until a base case.",
        REF_REC, Q_REC, 5.0,
    )
    assert 0.0 <= grade.mark <= 5.0
    assert not grade.graded_with_nli


@pytest.mark.slow
def test_bulk_csv_grading_matches_single_student_grading(bert_grader):
    """Bulk upload must grade by meaning exactly like single-student mode.

    Every benchmark answer (correct, partial, vague, contradictory,
    keyword soup) is graded both ways and the marks must be identical, so
    the CSV path can never fall back to word-overlap scoring.
    """
    from src.grader import q_mark_col

    exam = [{"question": q, "reference": r, "max_mark": 5.0} for q, r, _, _ in ALL_CASES]
    student = {"student_id": "BULK", "answers": [a for _, _, a, _ in ALL_CASES]}
    (row,) = bert_grader.grade_class([student], exam)

    for i, (q, r, a, band) in enumerate(ALL_CASES):
        single = bert_grader.grade_question(a, r, q, 5.0, with_feedback=True)
        assert row[q_mark_col(i)] == round(single.mark, 2), (
            f"bulk and single marks differ for {a!r}"
        )
        if band == ZERO:
            assert row[q_mark_col(i)] <= 0.2 * 5.0, f"wrong answer got credit in bulk: {a!r}"


@pytest.mark.slow
def test_paraphrase_gets_credit_for_every_point_it_states(bert_grader):
    """A correct answer in the student's own words must not lose points the
    reference phrased with a pronoun or a split-off clause. Before reference
    concepts were made complete sentences, this answer scored 0.03 on the
    base-case point it clearly states, and 2.58/5 overall."""
    ref = (
        "Recursion is when a function calls itself to solve a smaller "
        "instance of the same problem. It requires a base case to stop."
    )
    answer = (
        "A function that invokes itself with a smaller input each time until "
        "it reaches a base case where it stops."
    )
    g = bert_grader.grade_question(answer, ref, "What is recursion?", 5.0)
    assert all(f.covered for f in g.feedback), [
        (f.concept, round(f.score, 3)) for f in g.feedback
    ]
    assert g.mark >= 4.0, g.mark


@pytest.mark.slow
def test_correct_paraphrase_scores_like_a_near_copy(bert_grader):
    """Points the model is confident were stated count fully, so a correct
    answer in the student's own words isn't marked down just because the
    model is slightly less sure of a paraphrase than of a near-copy."""
    q = "What is recursion?"
    ref = (
        "Recursion is when a function calls itself to solve a smaller "
        "instance of the same problem. It requires a base case to stop."
    )
    near_copy = (
        "Recursion is when a function calls itself on a smaller version of "
        "the same problem. It needs a base case so that it stops."
    )
    paraphrase = (
        "A function that invokes itself with a smaller input each time until "
        "it reaches a base case where it stops."
    )
    a = bert_grader.grade_question(near_copy, ref, q, 5.0).mark
    b = bert_grader.grade_question(paraphrase, ref, q, 5.0).mark
    assert b >= 4.5, b
    assert a - b <= 0.3, (a, b)
