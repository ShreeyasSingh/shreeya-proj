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
