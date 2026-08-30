"""Empirically justify the production grader's magic numbers.

Splits the dataset by *question* (so the same question cannot appear in both
halves), sweeps ``coverage_threshold`` and the cosine/coverage blend weights
on the training half, then reports the selected setting on the held-out half.

Usage:
    python scripts/tune_thresholds.py

Outputs:
    results/tuning.csv                         — full grid of train scores
    results/plots/threshold_sensitivity.png    — sensitivity curve
    prints the selected constants + held-out metrics
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.bert_model import BertScorer
from src.data_loader import load_or_build
from src.evaluation import all_metrics, pearson_corr
from src.feedback import concept_feedback
from src.grader import (
    DEFAULT_MAX_MARK,
    MARK_BLEND_COSINE,
    MARK_BLEND_COVERAGE,
    blend_mark,
    calibrated_similarity_to_mark,
)


RESULTS_DIR = Path("results")
PLOTS_DIR = RESULTS_DIR / "plots"
TUNING_CSV = RESULTS_DIR / "tuning.csv"
TUNING_JSON = RESULTS_DIR / "tuning_summary.json"

# Grid — small enough to finish quickly on the synthetic set, still
# informative on real Mohler data.
COVERAGE_THRESHOLDS = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
# Cosine weight; coverage weight is the complement (sums to 1).
COSINE_WEIGHTS = [0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0]

TRAIN_FRACTION = 0.5
RNG_SEED = 0


def question_level_split(
    df: pd.DataFrame, train_fraction: float = TRAIN_FRACTION, seed: int = RNG_SEED
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by unique question text so no question leaks across halves."""
    questions = sorted(df["question"].astype(str).unique())
    rng = np.random.default_rng(seed)
    rng.shuffle(questions)
    n_train = max(1, int(round(len(questions) * train_fraction)))
    # Keep at least one question in the holdout when possible.
    if len(questions) >= 2:
        n_train = min(n_train, len(questions) - 1)
    train_q = set(questions[:n_train])
    train = df[df["question"].astype(str).isin(train_q)].reset_index(drop=True)
    test = df[~df["question"].astype(str).isin(train_q)].reset_index(drop=True)
    return train, test


def _precompute(df: pd.DataFrame, bert: BertScorer) -> list[dict]:
    """Encode once; return per-row cosine + per-concept similarities."""
    rows = []
    for _, r in df.iterrows():
        student = str(r["student_answer"]) if pd.notna(r["student_answer"]) else ""
        reference = str(r["ref_answer"]) if pd.notna(r["ref_answer"]) else ""
        human = float(r["human_score"])
        if not student.strip():
            rows.append(
                {
                    "human": human,
                    "cosine": 0.0,
                    "concept_sims": [],
                }
            )
            continue
        cosine = bert.score(student, reference)
        # concept_feedback at a low threshold so we can re-threshold later
        # without re-encoding. We only need the per-concept similarities.
        fb = concept_feedback(student, reference, bert, coverage_threshold=0.0)
        rows.append(
            {
                "human": human,
                "cosine": cosine,
                "concept_sims": [f.similarity for f in fb],
            }
        )
    return rows


def _marks_for(
    precomputed: list[dict],
    coverage_threshold: float,
    cosine_weight: float,
) -> list[float]:
    coverage_weight = 1.0 - cosine_weight
    marks = []
    for row in precomputed:
        sims = row["concept_sims"]
        if sims:
            coverage = sum(1 for s in sims if s >= coverage_threshold) / len(sims)
            mark = blend_mark(
                row["cosine"],
                coverage,
                max_mark=DEFAULT_MAX_MARK,
                cosine_weight=cosine_weight,
                coverage_weight=coverage_weight,
            )
        else:
            mark = calibrated_similarity_to_mark(row["cosine"], DEFAULT_MAX_MARK)
        marks.append(mark)
    return marks


def sweep(precomputed: list[dict]) -> pd.DataFrame:
    human = [r["human"] for r in precomputed]
    records = []
    for thr in COVERAGE_THRESHOLDS:
        for cw in COSINE_WEIGHTS:
            marks = _marks_for(precomputed, thr, cw)
            r = pearson_corr(human, marks)
            records.append(
                {
                    "coverage_threshold": thr,
                    "cosine_weight": cw,
                    "coverage_weight": 1.0 - cw,
                    "pearson": r,
                    "mae": float(np.mean(np.abs(np.asarray(human) - np.asarray(marks)))),
                }
            )
    return pd.DataFrame(records)


def main() -> None:
    print("[1/5] Loading dataset...")
    df, source = load_or_build()
    print(f"      {len(df)} answers (source={source})")

    print("[2/5] Question-level train/holdout split...")
    train_df, test_df = question_level_split(df)
    print(
        f"      train: {len(train_df)} answers / "
        f"{train_df['question'].nunique()} questions; "
        f"holdout: {len(test_df)} answers / "
        f"{test_df['question'].nunique()} questions"
    )
    if len(test_df) == 0:
        raise SystemExit(
            "Holdout set is empty — need at least 2 distinct questions to tune."
        )

    print("[3/5] Encoding with SBERT (shared cache)...")
    bert = BertScorer()
    train_pc = _precompute(train_df, bert)
    test_pc = _precompute(test_df, bert)
    bert.save_cache()

    print("[4/5] Sweeping coverage_threshold × cosine_weight on train...")
    grid = sweep(train_pc)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    grid.to_csv(TUNING_CSV, index=False)
    print(f"      wrote {TUNING_CSV} ({len(grid)} settings)")

    # Select by highest train Pearson (NaN-safe).
    ranked = grid.sort_values("pearson", ascending=False, na_position="last")
    best = ranked.iloc[0]
    best_thr = float(best["coverage_threshold"])
    best_cw = float(best["cosine_weight"])

    print("[5/5] Evaluating selected setting on holdout...")
    train_marks = _marks_for(train_pc, best_thr, best_cw)
    test_marks = _marks_for(test_pc, best_thr, best_cw)
    train_metrics = all_metrics(
        [r["human"] for r in train_pc], train_marks, n_boot=200
    )
    test_metrics = all_metrics(
        [r["human"] for r in test_pc], test_marks, n_boot=200
    )

    # Also score the *currently shipped* constants on holdout for comparison.
    shipped_marks = _marks_for(test_pc, 0.55, MARK_BLEND_COSINE)
    shipped_metrics = all_metrics(
        [r["human"] for r in test_pc], shipped_marks, n_boot=200
    )

    summary = {
        "dataset_source": source,
        "n_train": len(train_df),
        "n_holdout": len(test_df),
        "n_train_questions": int(train_df["question"].nunique()),
        "n_holdout_questions": int(test_df["question"].nunique()),
        "selected": {
            "coverage_threshold": best_thr,
            "cosine_weight": best_cw,
            "coverage_weight": 1.0 - best_cw,
            "train": train_metrics,
            "holdout": test_metrics,
        },
        "shipped_defaults": {
            "coverage_threshold": 0.55,
            "cosine_weight": MARK_BLEND_COSINE,
            "coverage_weight": MARK_BLEND_COVERAGE,
            "holdout": shipped_metrics,
        },
        "note": (
            "Constants in src/grader.py were NOT auto-updated. Adopt the "
            "selected values only after inspecting the holdout metrics; the "
            "shipped defaults may still be preferable for robustness "
            "(see test_topical_but_wrong_answer_scores_low)."
        ),
    }
    TUNING_JSON.write_text(json.dumps(summary, indent=2))
    print(f"      wrote {TUNING_JSON}")

    # Sensitivity curve: Pearson vs coverage_threshold at the selected weight,
    # and vs cosine_weight at the selected threshold.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    at_cw = grid[grid["cosine_weight"] == best_cw]
    axes[0].plot(
        at_cw["coverage_threshold"], at_cw["pearson"], marker="o", color="#3CA55C"
    )
    axes[0].axvline(best_thr, color="k", linestyle="--", linewidth=1, alpha=0.6)
    axes[0].axvline(0.55, color="#888", linestyle=":", linewidth=1, label="shipped 0.55")
    axes[0].set_xlabel("coverage_threshold")
    axes[0].set_ylabel("Train Pearson r")
    axes[0].set_title(f"Sensitivity @ cosine_weight={best_cw:.1f}")
    axes[0].legend()

    at_thr = grid[grid["coverage_threshold"] == best_thr]
    axes[1].plot(
        at_thr["cosine_weight"], at_thr["pearson"], marker="o", color="#3CA55C"
    )
    axes[1].axvline(best_cw, color="k", linestyle="--", linewidth=1, alpha=0.6)
    axes[1].axvline(
        MARK_BLEND_COSINE, color="#888", linestyle=":", linewidth=1, label="shipped 0.4"
    )
    axes[1].set_xlabel("cosine_weight (coverage = 1 − cosine)")
    axes[1].set_ylabel("Train Pearson r")
    axes[1].set_title(f"Sensitivity @ coverage_threshold={best_thr:.2f}")
    axes[1].legend()

    fig.suptitle(
        f"Threshold sweep (source={source}, n_train={len(train_df)})", fontsize=11
    )
    plt.tight_layout()
    plot_path = PLOTS_DIR / "threshold_sensitivity.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"      wrote {plot_path}")

    print()
    print("=" * 64)
    print(
        f"Selected: coverage_threshold={best_thr:.2f}  "
        f"cosine_weight={best_cw:.1f} / coverage_weight={1 - best_cw:.1f}"
    )
    print(
        f"  train   Pearson={train_metrics['pearson']:.4f}  "
        f"QWK={train_metrics['quadratic_weighted_kappa']:.4f}"
    )
    print(
        f"  holdout Pearson={test_metrics['pearson']:.4f}  "
        f"QWK={test_metrics['quadratic_weighted_kappa']:.4f}"
    )
    print(
        f"Shipped defaults on holdout: "
        f"Pearson={shipped_metrics['pearson']:.4f}  "
        f"QWK={shipped_metrics['quadratic_weighted_kappa']:.4f}"
    )
    print(
        "Constants in src/grader.py left unchanged — adopt selected values "
        "only after reviewing the holdout numbers above."
    )
    print("=" * 64)


if __name__ == "__main__":
    main()
