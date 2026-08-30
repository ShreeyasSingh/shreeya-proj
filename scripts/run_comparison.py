"""End-to-end comparison: TF-IDF vs SBERT (cosine + production blend).

Usage:
    python scripts/run_comparison.py

Outputs:
    results/comparison.csv  — per-answer scores from all three models
    results/metrics.json    — aggregate metrics + dataset provenance
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# allow running as a script from the repo root
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_loader import load_or_build
from src.evaluation import all_metrics, paired_bootstrap_pearson_diff
from src.grader import ComparisonGrader


RESULTS_DIR = Path("results")
COMPARISON_CSV = RESULTS_DIR / "comparison.csv"
METRICS_JSON = RESULTS_DIR / "metrics.json"

# Columns / metric keys for the three evaluated models.
MODELS = (
    ("tfidf", "tfidf_predicted_mark", "TF-IDF"),
    ("bert_cosine", "bert_predicted_mark", "SBERT-cosine"),
    ("bert_production", "bert_production_mark", "SBERT-prod"),
)


def main() -> None:
    print("[1/4] Loading dataset...")
    df, source = load_or_build()
    print(f"      {len(df)} answers loaded (source={source}).")

    print("[2/4] Fitting TF-IDF on the corpus...")
    grader = ComparisonGrader()
    corpus = (
        df["student_answer"].fillna("").astype(str).tolist()
        + df["ref_answer"].fillna("").astype(str).tolist()
    )
    grader.fit_tfidf(corpus)

    print("[3/4] Scoring with TF-IDF, SBERT-cosine, and SBERT-production...")
    scored = grader.grade_dataframe(df)
    grader.bert.save_cache()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    scored.to_csv(COMPARISON_CSV, index=False)
    print(f"      wrote {COMPARISON_CSV}")

    print("[4/4] Computing aggregate metrics...")
    human = scored["human_score"].astype(float).tolist()
    metrics: dict = {
        "dataset_source": source,
        "n_samples": len(scored),
    }
    for key, col, _label in MODELS:
        metrics[key] = all_metrics(human, scored[col].tolist())

    # Paired bootstrap: is production / cosine better than TF-IDF?
    metrics["paired_diff"] = {
        "bert_cosine_minus_tfidf": paired_bootstrap_pearson_diff(
            human,
            scored["tfidf_predicted_mark"].tolist(),
            scored["bert_predicted_mark"].tolist(),
        ),
        "bert_production_minus_tfidf": paired_bootstrap_pearson_diff(
            human,
            scored["tfidf_predicted_mark"].tolist(),
            scored["bert_production_mark"].tolist(),
        ),
        "bert_production_minus_bert_cosine": paired_bootstrap_pearson_diff(
            human,
            scored["bert_predicted_mark"].tolist(),
            scored["bert_production_mark"].tolist(),
        ),
    }

    METRICS_JSON.write_text(json.dumps(metrics, indent=2))
    print(f"      wrote {METRICS_JSON}")

    print()
    print("=" * 78)
    print(
        f"{'Metric':<28}"
        f"{'TF-IDF':>14}{'SBERT-cos':>14}{'SBERT-prod':>14}"
    )
    print("-" * 78)
    for key in (
        "pearson",
        "pearson_ci_low",
        "pearson_ci_high",
        "spearman",
        "rmse",
        "mae",
        "binary_accuracy",
        "quadratic_weighted_kappa",
    ):
        vals = [metrics[m][key] for m, _c, _l in MODELS]
        print(f"{key:<28}{vals[0]:>14.4f}{vals[1]:>14.4f}{vals[2]:>14.4f}")
    print("=" * 78)
    print(f"dataset_source={source}  n_samples={len(scored)}")
    for name, diff in metrics["paired_diff"].items():
        print(
            f"  {name}: Δr={diff['diff']:+.4f} "
            f"95% CI [{diff['ci_low']:+.4f}, {diff['ci_high']:+.4f}]"
        )


if __name__ == "__main__":
    main()
