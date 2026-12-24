# Short Answer Grader

**Project**: Enhancing Short Answer Evaluation using Contextual Embeddings (BERT-based Approach)
**Course**: BAD685 — Project Phase II
**Team**: Sireesha G, Mounika M N, Rakshitha, Shreeya
**Guide**: Ms A Swetha Cordelia

A teacher-facing web app that grades short-answer questions automatically using
**two BERT models**: a Sentence-BERT bi-encoder (`all-mpnet-base-v2`) for
similarity, and a BERT cross-encoder (`nli-deberta-v3-base`) for natural
language inference — which is what lets the grader judge *meaning* rather
than word overlap. The teacher defines an exam (questions + reference answers
+ max marks), then grades students one at a time. The app shows per-question
scores, concept-level feedback for the student, class-wide statistics, and
lets the teacher export a graded CSV.

## What it does

- **Setup an exam** — define any number of short-answer questions, each with a
  reference (model) answer and a max-mark setting.
- **Grade students** — paste a student's answer and get a mark per question
  with concept-level feedback (which parts of the reference they covered vs
  missed). Re-grading a student updates their existing row.
- **Bulk upload (CSV)** — grade a whole class at once from a CSV with columns
  `student_id, q1, q2, ...` (a template is downloadable in the app). Every
  answer goes through the same meaning-based grader as single-student mode,
  so a student gets the identical mark either way.
- **Student feedback** — every answer gets a verdict (Correct / Partially
  correct / Incorrect / No answer) and a short written note: what the student
  got right, which points they missed, and anything they contradicted or just
  listed as keywords. Shown after grading, in the Results tab (per student),
  and included in the exported CSV (`qN_result`, `qN_feedback`).
- **Class analytics** — class average, per-question difficulty, manual mark
  override, exportable results.

## How grading works (and why cosine alone is not enough)

Cosine similarity between bi-encoder embeddings measures **topical
relatedness**, not **correctness**. Measured against the reference
*"Recursion is when a function calls itself to solve a smaller instance of the
same problem"*:

| cosine | verdict | answer |
|---|---|---|
| 0.658 | correct | "A function that invokes itself on a smaller input..." |
| 0.636 | correct | "It's when a method keeps calling itself..." |
| **0.891** | **wrong** | "Recursion is when a function **never** calls itself at all." |
| **0.850** | **wrong** | "Recursion is when a function calls **another** function to loop..." |
| **0.731** | **soup** | "recursion function itself smaller problem same" |

The ranking is **inverted** — wrong answers score higher than correct ones,
because a correct paraphrase deliberately uses different words while a
confidently wrong answer copies the reference's wording and flips the meaning.
No threshold or blend weight can repair an inverted signal.

So the mark is driven by a **BERT cross-encoder fine-tuned on NLI**, which
reads the answer and the reference *together* and is directional — it asks
"does this answer *assert* this claim?" rather than "are these on the same
topic?". On the same pairs it separates them cleanly (max contradiction over
both directions): **0.038 / 0.001** for the correct answers versus
**1.000 / 0.997** for the wrong ones.

Every grade combines:

1. **Concept coverage** (90% of the blend) — the reference is split into its
   separate claims and each is checked with the cross-encoder, so covering
   half of a two-part reference earns roughly half marks. Entailment is
   evaluated **question-conditioned** (the question is prepended to the
   answer) because short answers lean on pronouns: *"It is when a function
   calls itself"* scores 0.007 entailment bare, but 0.996 with the question
   supplying the antecedent.
2. **Calibrated SBERT cosine** (10%) — a small relevance term so on-topic
   near-misses degrade smoothly. Deliberately a minor contribution.

Coverage is the mean over the reference's claims, so the mark scales with how
much of the reference the student actually stated — 3 of 7 claims earns
roughly 3/7 of the marks, not all or nothing.

Four guards then apply:

- **Contradiction veto** — an answer asserting the opposite of the reference
  scores 0 and is flagged for review. Two independent detectors (whole-
  reference, and per-claim gated on the student having addressed that claim)
  must agree, because each fires spuriously where the other does not: a claim
  the student simply *never mentioned* is otherwise reported as a
  contradiction rather than as uncovered.
- **Keyword-soup detection** — an answer that is the reference's content words
  with the grammar stripped out (no function words, ~100% copied) asserts
  nothing and earns nothing. Word order separates soup from a *quotation*: an
  answer that reproduces the reference's phrasing keeps its bigrams (~1.0),
  while reordered keywords destroy them (≤0.5), so quoting a correct sentence
  is not penalised.
- **Coverage floor** — cosine can modulate a mark but never originate one.
  Below 20% coverage the student has asserted no part of the reference, so
  the mark is 0 no matter how on-topic the wording is. Without this, a vague
  non-answer collected ~0.14/5 from the similarity term alone.
- **Length confidence** — a lone keyword cannot ride cosine's baseline topic
  overlap to a nonzero mark.

If the cross-encoder cannot be loaded (e.g. no network on first run) the app
falls back to similarity-only grading, warns the teacher in the UI, and flags
answers for review rather than presenting weak grades as authoritative.

### Measured effect

Against the labeled benchmark in `tests/grading_cases.py` (40 answers spanning
correct, partially correct, vague, contradictory, wrong-but-topical and
keyword-soup, over both single-sentence and multi-claim references):

| | cosine-only (before) | + cross-encoder (after) |
|---|---|---|
| graded into the correct band | 11 / 32 | **35 / 40** |
| wrong answers correctly rejected | 3 / 20 | **22 / 22** |
| wrong answers given *any* credit | 17 / 20 | **0 / 20** |

Before the change, 17 of the 20 wrong or vague answers scored in the
*full marks* band — including a flat 5.00/5 for *"Recursion is when a function
never calls itself at all."* Every one of those now scores exactly 0.00.

Marks scale with coverage on a 7-claim reference:

| answer | mark |
|---|---|
| states all 7 claims | 4.03 / 5 |
| states 3 of 7 | 2.30 / 5 |
| states 1 of 7 | 0.39 / 5 |
| contradicts the reference | 0.00 / 5 |
| keyword soup | 0.00 / 5 |

The remaining 5 mismatches are all cases of *under*-scoring a correct or
partially correct answer (the safe direction for a grading tool), not wrong
answers slipping through.

## Architecture

```
                 Teacher                                    Student answer
                    |                                              |
            (defines exam)                                   (one student)
                    |                                              |
                    v                                              v
            Setup tab (UI) ------------------------------> Grade tab (UI)
                                                                   |
                        +------------------------------------------+
                        |                                          |
                        v                                          v
        BERT bi-encoder (all-mpnet-base-v2)      BERT cross-encoder (nli-deberta-v3-base)
                        |                                          |
                cosine similarity                  per-claim entailment + contradiction
                  ("on topic?")                      ("did they actually say it?")
                        |                                          |
                        +------------------+-----------------------+
                                           v
                    Mark = (0.10 × cal_cosine + 0.90 × coverage) × max_mark
                                           |
                          guards: contradiction veto -> 0
                                  keyword-soup discount
                                  length confidence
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

On first run the app downloads two BERT models (~810MB total, cached
afterwards): the bi-encoder `all-mpnet-base-v2` (~440MB) and the cross-encoder
`nli-deberta-v3-base` (~370MB). Embeddings and NLI predictions are cached to
`data/processed/`, so re-grading the same class is fast.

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

1. **Setup** — add questions and reference answers.
2. **Grade** — enter one student's name and answers, or switch to
   **Bulk upload (CSV)** to grade a whole class from a file. Grading the same
   student ID again updates that student's row.
3. **Results** — class table (editable for manual overrides), per-question
   stats, export CSV.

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
    bert_model.py           # SBERT bi-encoder scorer with embedding cache
    entailment.py           # BERT cross-encoder (NLI) — the meaning check
    grader.py               # BertGrader (production), ComparisonGrader (report)
    feedback.py             # concept splitting + per-claim coverage feedback
    preprocessing.py        # text cleanup utilities
    tfidf_model.py          # used only by the report's evaluation script
    evaluation.py           # Pearson/Spearman/RMSE/MAE/QWK + bootstrap CIs
    data_loader.py          # Mohler dataset parser (with provenance)
  scripts/
    run_comparison.py       # report's empirical evaluation (3 models)
    tune_thresholds.py      # held-out sweep of coverage / blend weights
  notebooks/
    analysis.ipynb          # plots + tables for the report
  tests/
    grading_cases.py        # labeled grading benchmark (32 answers)
    test_grading_quality.py # regression tests for grading correctness
  data/                     # raw + processed (gitignored)
  results/                  # outputs (gitignored)
  requirements.txt
```
