"""Headline test: BERT must beat TF-IDF on a clearly paraphrased pair.

Marked `slow` because it downloads + loads SBERT (~80MB) on first run.
"""

import pytest

from src.evaluation import (
    all_metrics,
    binary_accuracy,
    bootstrap_pearson_ci,
    mae,
    paired_bootstrap_pearson_diff,
    pearson_corr,
    quadratic_weighted_kappa,
    rmse,
)
from src.grader import (
    ComparisonGrader,
    blend_mark,
    calibrated_similarity_to_mark,
    similarity_to_mark,
)
from src.tfidf_model import TfidfScorer


# ---- evaluation metrics (no model needed) ----

def test_metrics_perfect_agreement():
    h = [0, 1, 2, 3, 4, 5]
    assert pearson_corr(h, h) == pytest.approx(1.0, abs=1e-6)
    assert rmse(h, h) == pytest.approx(0.0, abs=1e-9)
    assert mae(h, h) == pytest.approx(0.0, abs=1e-9)
    assert binary_accuracy(h, h) == pytest.approx(1.0)
    assert quadratic_weighted_kappa(h, h) == pytest.approx(1.0, abs=1e-9)


def test_metrics_complete_disagreement():
    h = [0, 1, 2, 3, 4, 5]
    p = [5, 4, 3, 2, 1, 0]
    assert pearson_corr(h, p) == pytest.approx(-1.0, abs=1e-6)
    assert rmse(h, p) > 0
    assert quadratic_weighted_kappa(h, p) < 0


def test_qwk_partial_agreement():
    # Off-by-one disagreements should score higher than full reversals.
    h = [0, 1, 2, 3, 4, 5]
    near = [0, 1, 2, 3, 4, 4]
    far = [5, 4, 3, 2, 1, 0]
    assert quadratic_weighted_kappa(h, near) > quadratic_weighted_kappa(h, far)


def test_bootstrap_pearson_ci_brackets_point():
    h = [0, 1, 2, 3, 4, 5, 1, 2, 3, 4]
    p = [0.2, 0.8, 2.1, 2.7, 4.2, 4.8, 1.1, 1.9, 3.2, 3.7]
    point, lo, hi = bootstrap_pearson_ci(h, p, n_boot=200, seed=7)
    assert lo <= point <= hi
    assert -1.0 <= lo <= hi <= 1.0


def test_paired_bootstrap_identical_models_diff_near_zero():
    h = [0, 1, 2, 3, 4, 5]
    p = [0.1, 1.1, 1.9, 3.0, 4.1, 4.9]
    out = paired_bootstrap_pearson_diff(h, p, p, n_boot=100, seed=1)
    assert out["diff"] == pytest.approx(0.0, abs=1e-9)
    assert out["ci_low"] <= 0.0 <= out["ci_high"]


def test_similarity_to_mark_clamps():
    assert similarity_to_mark(-0.2) == 0.0
    assert similarity_to_mark(1.5) == 5.0
    assert similarity_to_mark(0.5) == 2.5


def test_calibrated_similarity_to_mark_window():
    # Below low → 0; above high → full; midpoint of [0.2, 0.8] → half marks.
    assert calibrated_similarity_to_mark(0.10, max_mark=5.0) == 0.0
    assert calibrated_similarity_to_mark(0.80, max_mark=5.0) == 5.0
    assert calibrated_similarity_to_mark(0.90, max_mark=5.0) == 5.0
    assert calibrated_similarity_to_mark(0.50, max_mark=5.0) == pytest.approx(2.5)


def test_blend_mark_weights():
    # Pure coverage weight: coverage=1 → full marks regardless of cosine.
    assert blend_mark(0.0, 1.0, max_mark=5.0, cosine_weight=0.0, coverage_weight=1.0) == 5.0
    # Pure cosine weight with calibrated mid: sim=0.5 → fraction 0.5 → 2.5.
    assert blend_mark(0.5, 0.0, max_mark=5.0, cosine_weight=1.0, coverage_weight=0.0) == pytest.approx(2.5)
    # Default 40/60 blend of mid cosine (0.5) and full coverage (1.0):
    # 0.4*0.5 + 0.6*1.0 = 0.8 → 4.0 / 5.
    assert blend_mark(0.5, 1.0, max_mark=5.0) == pytest.approx(4.0)


def test_all_metrics_keys():
    m = all_metrics([0, 1, 2, 3], [0, 1, 2, 3], n_boot=50)
    assert set(m) == {
        "pearson",
        "pearson_ci_low",
        "pearson_ci_high",
        "spearman",
        "rmse",
        "mae",
        "binary_accuracy",
        "quadratic_weighted_kappa",
    }


# ---- TF-IDF scorer (cheap, runs in CI) ----

def test_tfidf_identical_pair_scores_one():
    scorer = TfidfScorer()
    s = "Recursion is when a function calls itself."
    assert scorer.score(s, s) == pytest.approx(1.0, abs=1e-6)


def test_tfidf_unrelated_pair_scores_low():
    scorer = TfidfScorer()
    score = scorer.score(
        "Photosynthesis happens in the chloroplasts of plant cells.",
        "Quicksort is a divide and conquer sorting algorithm.",
    )
    assert 0.0 <= score < 0.2


# ---- Headline claim of the project: BERT > TF-IDF on paraphrases ----

@pytest.mark.slow
def test_bert_beats_tfidf_on_paraphrase():
    """The whole point of the project: BERT should rate a paraphrased correct
    answer higher than TF-IDF does."""
    grader = ComparisonGrader()
    reference = (
        "Photosynthesis is the process by which plants convert sunlight into "
        "chemical energy stored in glucose."
    )
    student = (
        "Plants use light from the sun to make their own food in the form of sugar."
    )
    result = grader.grade(student, reference)
    assert result.bert_score > result.tfidf_score, (
        f"BERT ({result.bert_score:.3f}) should outscore TF-IDF "
        f"({result.tfidf_score:.3f}) on a paraphrase."
    )
    assert result.bert_score > 0.5, "Paraphrased correct answer should score > 0.5 on SBERT."
