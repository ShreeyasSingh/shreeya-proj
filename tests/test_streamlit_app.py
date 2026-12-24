"""Tests for the pure-data helper functions behind the Streamlit UI."""

import app.streamlit_app as appmod


# ---- _upsert_graded_rows ----

def test_upsert_graded_rows_appends_new_students():
    existing = [{"student_id": "S1", "total_mark": 1}]
    new = [{"student_id": "S2", "total_mark": 2}]
    merged = appmod._upsert_graded_rows(existing, new)
    assert merged == [
        {"student_id": "S1", "total_mark": 1},
        {"student_id": "S2", "total_mark": 2},
    ]


def test_upsert_graded_rows_replaces_existing_student_in_place():
    """Re-grading a student updates their row instead of duplicating it."""
    existing = [
        {"student_id": "S1", "total_mark": 1},
        {"student_id": "S2", "total_mark": 2},
    ]
    new = [{"student_id": "S1", "total_mark": 99}]
    merged = appmod._upsert_graded_rows(existing, new)
    assert merged == [
        {"student_id": "S1", "total_mark": 99},
        {"student_id": "S2", "total_mark": 2},
    ]


def test_upsert_graded_rows_preserves_existing_order():
    existing = [
        {"student_id": "S1", "total_mark": 1},
        {"student_id": "S2", "total_mark": 2},
    ]
    merged = appmod._upsert_graded_rows(
        existing, [{"student_id": "S3", "total_mark": 3}]
    )
    assert [r["student_id"] for r in merged] == ["S1", "S2", "S3"]


# ---- bulk CSV upload ----

import io

import pandas as pd


def _read(csv_text: str) -> pd.DataFrame:
    # Same read options the app uses for an uploaded file.
    return pd.read_csv(io.StringIO(csv_text), dtype=str, keep_default_na=False)


def test_csv_template_round_trips_through_the_parser():
    exam = [{"question": "What is recursion?"}, {"question": "What is TCP?"}]
    df = _read(appmod._csv_template_for_exam(exam))
    students, problems = appmod._students_from_csv(df, 2)
    assert problems == []
    assert students[0]["student_id"] == "EXAMPLE-001"
    assert len(students[0]["answers"]) == 2


def test_students_from_csv_reads_ids_and_answers_in_question_order():
    df = _read("student_id,q2,q1\n007,second,first\nS2,b,a\n")
    students, problems = appmod._students_from_csv(df, 2)
    assert problems == []
    # "007" stays a string ID; columns are mapped by name, not position.
    assert students == [
        {"student_id": "007", "answers": ["first", "second"]},
        {"student_id": "S2", "answers": ["a", "b"]},
    ]


def test_students_from_csv_column_names_are_forgiving():
    df = _read(" Student_ID , Q1 \nS1,  an answer  \n")
    students, problems = appmod._students_from_csv(df, 1)
    assert problems == []
    assert students == [{"student_id": "S1", "answers": ["an answer"]}]


def test_students_from_csv_reports_missing_columns():
    df = _read("student_id,q1\nS1,a\n")
    students, problems = appmod._students_from_csv(df, 2)
    assert students == []
    assert "q2" in problems[0]


def test_students_from_csv_keeps_blank_answers_and_skips_blank_ids():
    df = _read("student_id,q1,q2\nS1,,b\n,x,y\n")
    students, problems = appmod._students_from_csv(df, 2)
    assert students == [{"student_id": "S1", "answers": ["", "b"]}]
    assert any("Row 3" in p for p in problems)


def test_students_from_csv_warns_about_duplicate_ids():
    df = _read("student_id,q1\nS1,a\nS1,b\n")
    students, problems = appmod._students_from_csv(df, 1)
    assert len(students) == 2
    assert any("S1" in p for p in problems)
    # Upserting the graded rows keeps only the last one for that ID.
    rows = [{"student_id": "S1", "total_mark": 1}, {"student_id": "S1", "total_mark": 2}]
    assert appmod._upsert_graded_rows([], rows) == [{"student_id": "S1", "total_mark": 2}]
