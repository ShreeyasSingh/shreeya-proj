"""Mohler ASAG dataset loader.

The Mohler dataset (Mohler et al., 2011) is distributed in a few different
shapes depending on where you download it from. This loader supports two
common layouts and falls back to a tiny synthetic dataset so the rest of the
pipeline is still runnable for the demo / tests.

Supported layouts:

A. **Original** (Mohler 2009/2011 TAR distribution):
    data/raw/
      questions                       # one line per question, "qid<TAB>text"
      answers/<qid>                   # one student answer per line
      scores/me/<qid>                 # annotator 1 scores
      scores/other/<qid>              # annotator 2 scores
      <optional> model_answers        # one line per question, "qid<TAB>text"

B. **Single CSV** (e.g., as redistributed on Kaggle):
    data/raw/mohler.csv
    columns: question, desired_answer, student_answer, score_avg
    (plus any extras — extras are ignored).

If neither is found, ``load_or_build()`` returns ``(synthetic_df, "synthetic")``
so smoke tests still work. Provenance is always returned and printed.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


DATA_RAW = Path("data/raw")
DATA_PROCESSED = Path("data/processed")
TIDY_CSV = DATA_PROCESSED / "mohler.csv"
PROVENANCE_FILE = DATA_PROCESSED / "mohler_source.txt"

# Provenance labels written next to the tidy cache so a synthetic cache can
# never silently masquerade as real Mohler data.
SOURCE_SYNTHETIC = "synthetic"
SOURCE_MOHLER_CSV = "mohler_csv"
SOURCE_MOHLER_ORIGINAL = "mohler_original"


SYNTHETIC_ROWS = [
    {
        "question_id": "syn-1",
        "question": "What is photosynthesis?",
        "ref_answer": "Photosynthesis is the process by which plants convert sunlight into chemical energy stored in glucose.",
        "student_answer": "Plants use light from the sun to make their own food in the form of sugar.",
        "human_score": 5.0,
    },
    {
        "question_id": "syn-2",
        "question": "What is photosynthesis?",
        "ref_answer": "Photosynthesis is the process by which plants convert sunlight into chemical energy stored in glucose.",
        "student_answer": "Photosynthesis means plants eat sunlight directly.",
        "human_score": 2.0,
    },
    {
        "question_id": "syn-3",
        "question": "Define recursion.",
        "ref_answer": "Recursion is when a function calls itself to solve a smaller instance of the same problem.",
        "student_answer": "A function that invokes itself with a reduced input until a base case is reached.",
        "human_score": 5.0,
    },
    {
        "question_id": "syn-4",
        "question": "Define recursion.",
        "ref_answer": "Recursion is when a function calls itself to solve a smaller instance of the same problem.",
        "student_answer": "A loop that runs many times.",
        "human_score": 1.0,
    },
    {
        "question_id": "syn-5",
        "question": "What does TCP stand for?",
        "ref_answer": "Transmission Control Protocol — a reliable, connection-oriented protocol used in computer networking.",
        "student_answer": "Transmission Control Protocol; it provides reliable ordered delivery over networks.",
        "human_score": 5.0,
    },
    {
        "question_id": "syn-6",
        "question": "What does TCP stand for?",
        "ref_answer": "Transmission Control Protocol — a reliable, connection-oriented protocol used in computer networking.",
        "student_answer": "I don't know.",
        "human_score": 0.0,
    },
    {
        "question_id": "syn-7",
        "question": "What is a binary search tree?",
        "ref_answer": "A binary search tree is a binary tree where each node's left subtree contains smaller keys and the right subtree contains larger keys.",
        "student_answer": "It's a tree data structure where every node has at most two children, and keys on the left are less than the parent while keys on the right are greater.",
        "human_score": 5.0,
    },
    {
        "question_id": "syn-8",
        "question": "What is a binary search tree?",
        "ref_answer": "A binary search tree is a binary tree where each node's left subtree contains smaller keys and the right subtree contains larger keys.",
        "student_answer": "A binary tree.",
        "human_score": 2.0,
    },
]


def _read_lines(path: Path) -> list[str]:
    return [ln.rstrip("\n") for ln in path.read_text(encoding="utf-8", errors="replace").splitlines()]


def _try_load_original(raw_dir: Path) -> pd.DataFrame | None:
    questions_file = raw_dir / "questions"
    answers_dir = raw_dir / "answers"
    me_dir = raw_dir / "scores" / "me"
    other_dir = raw_dir / "scores" / "other"
    model_file = raw_dir / "model_answers"

    if not (questions_file.exists() and answers_dir.exists() and me_dir.exists()):
        return None

    questions: dict[str, str] = {}
    for ln in _read_lines(questions_file):
        if "\t" in ln:
            qid, text = ln.split("\t", 1)
            questions[qid.strip()] = text.strip()

    model_answers: dict[str, str] = {}
    if model_file.exists():
        for ln in _read_lines(model_file):
            if "\t" in ln:
                qid, text = ln.split("\t", 1)
                model_answers[qid.strip()] = text.strip()

    rows: list[dict] = []
    for qid, qtext in questions.items():
        a_file = answers_dir / qid
        me_file = me_dir / qid
        other_file = other_dir / qid if other_dir.exists() else None
        if not (a_file.exists() and me_file.exists()):
            continue
        answers = _read_lines(a_file)
        me_scores = [float(x) for x in _read_lines(me_file) if x.strip()]
        other_scores = (
            [float(x) for x in _read_lines(other_file) if x.strip()]
            if other_file and other_file.exists()
            else me_scores
        )
        n = min(len(answers), len(me_scores), len(other_scores))
        ref = model_answers.get(qid, "")
        for i in range(n):
            rows.append(
                {
                    "question_id": f"{qid}-{i}",
                    "question": qtext,
                    "ref_answer": ref,
                    "student_answer": answers[i],
                    "human_score": (me_scores[i] + other_scores[i]) / 2.0,
                }
            )

    if not rows:
        return None
    return pd.DataFrame(rows)


def _try_load_csv(raw_dir: Path) -> pd.DataFrame | None:
    candidates = [
        raw_dir / "mohler.csv",
        raw_dir / "Mohler.csv",
        raw_dir / "data.csv",
    ]
    csv_path = next((p for p in candidates if p.exists()), None)
    if csv_path is None:
        return None

    df = pd.read_csv(csv_path)
    rename_map = {
        "desired_answer": "ref_answer",
        "reference_answer": "ref_answer",
        "model_answer": "ref_answer",
        "score_avg": "human_score",
        "score": "human_score",
        "grade": "human_score",
        "id": "question_id",
        "qid": "question_id",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    required = {"question", "ref_answer", "student_answer", "human_score"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"CSV at {csv_path} is missing required columns: {sorted(missing)}. "
            f"Found columns: {sorted(df.columns)}"
        )

    if "question_id" not in df.columns:
        df["question_id"] = [f"row-{i}" for i in range(len(df))]

    return df[["question_id", "question", "ref_answer", "student_answer", "human_score"]]


def _write_cache(df: pd.DataFrame, source: str) -> None:
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_csv(TIDY_CSV, index=False)
    PROVENANCE_FILE.write_text(source.strip() + "\n", encoding="utf-8")


def _read_provenance() -> str | None:
    if not PROVENANCE_FILE.exists():
        return None
    return PROVENANCE_FILE.read_text(encoding="utf-8").strip() or None


def _raw_data_available() -> bool:
    """True if anything loadable looks present under data/raw/."""
    for name in ("mohler.csv", "Mohler.csv", "data.csv"):
        if (DATA_RAW / name).exists():
            return True
    questions = DATA_RAW / "questions"
    answers = DATA_RAW / "answers"
    me_dir = DATA_RAW / "scores" / "me"
    return questions.exists() and answers.exists() and me_dir.exists()


def load_or_build(
    use_synthetic_fallback: bool = True,
) -> tuple[pd.DataFrame, str]:
    """Return ``(tidy_dataframe, provenance_label)``.

    Resolution order:
      1. cached ``data/processed/mohler.csv`` *unless* the cache is synthetic
         and real data has since appeared in ``data/raw/`` (rebuild)
      2. ``data/raw/`` original Mohler layout → ``mohler_original``
      3. ``data/raw/mohler.csv`` (or similar) → ``mohler_csv``
      4. built-in synthetic dataset (if ``use_synthetic_fallback``) → ``synthetic``

    Provenance is always printed so synthetic numbers cannot be mistaken for
    real Mohler results in the report.
    """
    cached_source = _read_provenance()

    if TIDY_CSV.exists():
        # Stale-cache trap: a synthetic tidy CSV must not shadow real data
        # that was added later to data/raw/.
        if cached_source == SOURCE_SYNTHETIC and _raw_data_available():
            print(
                "[data_loader] Cached tidy CSV is synthetic, but real data "
                f"was found in {DATA_RAW}/ — rebuilding from raw."
            )
        elif cached_source in (
            SOURCE_SYNTHETIC,
            SOURCE_MOHLER_CSV,
            SOURCE_MOHLER_ORIGINAL,
        ):
            df = pd.read_csv(TIDY_CSV)
            print(
                f"[data_loader] Loaded cached tidy CSV ({len(df)} rows) — "
                f"source={cached_source}"
            )
            if cached_source == SOURCE_SYNTHETIC:
                print(
                    "[data_loader] WARNING: these are synthetic demo rows, "
                    "not the Mohler dataset. Add the real data to data/raw/ "
                    "and delete data/processed/mohler.csv to rebuild."
                )
            return df, cached_source
        elif cached_source is None:
            # Legacy cache without a provenance file — treat as unknown and
            # rebuild if raw data exists; otherwise keep it but label synthetic
            # only when it matches the built-in size heuristic poorly. Safer:
            # if raw exists, rebuild; else keep and warn.
            if _raw_data_available():
                print(
                    "[data_loader] Cached tidy CSV has no provenance file, "
                    f"but raw data exists in {DATA_RAW}/ — rebuilding."
                )
            else:
                df = pd.read_csv(TIDY_CSV)
                # Infer: exactly the synthetic size is a strong hint.
                inferred = (
                    SOURCE_SYNTHETIC
                    if len(df) == len(SYNTHETIC_ROWS)
                    else "unknown_cache"
                )
                _write_cache(df, inferred)
                print(
                    f"[data_loader] Loaded legacy cached tidy CSV ({len(df)} rows) — "
                    f"source={inferred} (inferred; no provenance file found)"
                )
                if inferred == SOURCE_SYNTHETIC:
                    print(
                        "[data_loader] WARNING: these look like synthetic demo "
                        "rows. Add the real Mohler dataset to data/raw/."
                    )
                return df, inferred

    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

    df = _try_load_original(DATA_RAW)
    source: str | None = SOURCE_MOHLER_ORIGINAL if df is not None else None
    if df is None:
        df = _try_load_csv(DATA_RAW)
        if df is not None:
            source = SOURCE_MOHLER_CSV

    if df is None:
        if not use_synthetic_fallback:
            raise FileNotFoundError(
                "No Mohler data found in data/raw/. Download it from "
                "https://web.eecs.umich.edu/~mihalcea/downloads.html#saga"
            )
        print(
            "[data_loader] No Mohler data in data/raw/ — using built-in "
            "synthetic dataset for demo purposes. Add the real dataset to "
            "data/raw/ for production results."
        )
        df = pd.DataFrame(SYNTHETIC_ROWS)
        source = SOURCE_SYNTHETIC

    assert source is not None
    _write_cache(df, source)
    print(f"[data_loader] Built tidy CSV ({len(df)} rows) — source={source}")
    return df, source
