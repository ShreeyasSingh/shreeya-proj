# Short Answer Grader

**Project**: Enhancing Short Answer Evaluation using Contextual Embeddings (BERT-based Approach)
**Course**: BAD685 — Project Phase II
**Team**: Sireesha G, Mounika M N, Rakshitha, Shreeya
**Guide**: Ms A Swetha Cordelia

A teacher-facing web app that grades short-answer questions automatically using
**Sentence-BERT** (`all-mpnet-base-v2`). The teacher defines an exam (questions
+ reference answers + max marks), then grades students one-by-one or in bulk
from a CSV. The app shows per-question scores, concept-level feedback for the
student, class-wide statistics, and lets the teacher export a graded CSV.

## What it does

- **Setup an exam** — define any number of short-answer questions, each with a
  reference (model) answer and a max-mark setting.
- **Grade single students** — paste their answer and get a mark per question
  with concept-level feedback (which parts of the reference they covered vs
  missed).
- **Grade in bulk** — upload a CSV with one row per student, get back a
  graded CSV with marks, similarities, and percentages.
- **Class analytics** — class average, per-question difficulty, manual mark
  override, exportable results.
- **Save / load exams** — exams are saved as portable JSON files so the same
  exam can be re-graded across batches.

Under the hood, every grade blends two signals:

1. **Calibrated SBERT cosine** between the student answer and the reference
   (values below 0.20 map to 0 marks; above 0.80 map to full marks).
2. **Concept coverage** — the fraction of reference sentences/clauses the
   student's answer is semantically close to.

The production mark is `0.4 × calibrated_cosine + 0.6 × coverage`, scaled to
the question's max mark. This blend was introduced to stop topical-but-wrong
answers (shared vocabulary, wrong content) from scoring high on cosine alone.

## Architecture

```
                 Teacher                                    Student answers
                    |                                              |
            (defines exam)                                  (single or CSV)
                    |                                              |
                    v                                              v
           Setup tab (UI) -------------- exam JSON ------> Grade tab (UI)
                                                                   |
                                                                   v
                                                  Sentence-BERT (all-mpnet-base-v2)
                                                                   |
                                       calibrated cosine + concept coverage
                                                                   |
                                                                   v
                              Mark = (0.4 × cal_cosine + 0.6 × coverage) × max_mark
                                                                   |
                                                                   v
                                                Concept-level feedback (per Q)
                                                                   |
                                                                   v
                                              Results tab: table, stats, CSV
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

NLTK data is only required for the report's TF-IDF baseline (not for the
teacher app). If you plan to run the evaluation scripts:

```bash
# One-time: NLTK data (the SSL_CERT_FILE workaround is for macOS)
SSL_CERT_FILE=$(.venv/bin/python -c "import certifi; print(certifi.where())") \
  python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords')"
```

## Run the teacher app

```bash
streamlit run app/streamlit_app.py
```

A browser tab opens with three tabs:

1. **Setup** — add questions and reference answers; download/load exam JSON.
2. **Grade** — pick *Single student* or *Bulk upload (CSV)*.
3. **Results** — class table (editable for manual overrides), per-question
   stats, export CSV.

### Bulk CSV format

The bulk-upload CSV must have these columns, in this order:

```
student_id, q1, q2, q3, ...
```

Where `q1`, `q2`, ... correspond to the questions in the exam (in order). Use
the **Download CSV template** button in the Grade tab to get a starter file
shaped to your current exam.

## Tests

```bash
pytest tests/                        # all tests
pytest tests/ -m "not slow"          # skip the BERT-loading test
```

## Empirical evaluation (for the report)

The project's claim — that BERT contextual embeddings grade short answers more
fairly than traditional TF-IDF keyword matching — is backed by an evaluation
script that runs three scoring paths on the **Mohler ASAG dataset** and
compares their correlation with human grades. This is the "evidence" section
of the report; it does **not** run inside the teacher app.

### Evaluation methodology

Three models are scored against the same human marks (0–5):

| Key in `metrics.json` | What it measures |
|---|---|
| `tfidf` | TF-IDF cosine × max mark |
| `bert_cosine` | raw SBERT cosine × max mark |
| `bert_production` | the **shipped** formula (calibrated cosine + concept coverage) |

Metrics reported per model: Pearson *r* (with bootstrap 95% CI), Spearman ρ,
RMSE, MAE, binary accuracy, and **quadratic weighted kappa**. A paired
bootstrap on Δ*r* tests whether one model’s correlation is significantly
higher than another’s.

`scripts/tune_thresholds.py` does a **question-level** held-out sweep of
`coverage_threshold` and the cosine/coverage blend weights, so the constants
in `src/grader.py` have an empirical basis (and so tuning and evaluating on
the same rows is avoided). Selected values are **not** auto-applied — review
the holdout numbers before changing the shipped defaults.

### Dataset

Download the Mohler dataset
(https://web.eecs.umich.edu/~mihalcea/downloads.html#saga)
and place the contents in `data/raw/`, then run:

```bash
# If you previously ran on the synthetic fallback, delete the stale cache first:
rm -f data/processed/mohler.csv data/processed/mohler_source.txt

python scripts/run_comparison.py
python scripts/tune_thresholds.py
jupyter notebook notebooks/analysis.ipynb
```

This produces:

- `results/comparison.csv` — per-answer scores from all three models
- `results/metrics.json` — Pearson (+ CI), Spearman, RMSE, MAE, QWK, binary
  accuracy for each model, plus `dataset_source` and paired Δ*r* tests
- `results/tuning.csv` / `results/tuning_summary.json` — threshold sweep
- `results/plots/*.png` — figures for the report (written by the notebook
  and by `tune_thresholds.py`)

If `data/raw/` is empty, the script falls back to a small built-in synthetic
dataset so the pipeline is still verifiable end-to-end. `metrics.json` always
records `dataset_source` (`synthetic` / `mohler_csv` / `mohler_original`) —
**do not cite synthetic numbers as Mohler results in the report.**

## Project layout

```
shreeya-proj/
  app/
    streamlit_app.py        # teacher-facing UI (THIS is the app)
  src/
    bert_model.py           # SBERT scorer with embedding cache
    grader.py               # BertGrader (production), ComparisonGrader (report)
    feedback.py             # concept-level coverage feedback
    preprocessing.py        # text cleanup utilities
    tfidf_model.py          # used only by the report's evaluation script
    evaluation.py           # Pearson/Spearman/RMSE/MAE/QWK + bootstrap CIs
    data_loader.py          # Mohler dataset parser (with provenance)
  scripts/
    run_comparison.py       # report's empirical evaluation (3 models)
    tune_thresholds.py      # held-out sweep of coverage / blend weights
  notebooks/
    analysis.ipynb          # plots + tables for the report
  tests/                    # pytest
  data/                     # raw + processed (gitignored)
  results/                  # outputs (gitignored)
  requirements.txt
```
