"""Teacher-facing Short Answer Grader (BERT-powered).

A teacher:
  1. Sets up an exam (questions + reference answers + max marks per question).
  2. Grades student answers — one student at a time, or by bulk CSV upload.
  3. Reviews results, manually overrides if needed, and exports a graded CSV.

All semantic scoring uses Sentence-BERT (`all-mpnet-base-v2`).
"""

from __future__ import annotations

import io
import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.bert_model import BertScorer
from src.feedback import feedback_summary
from src.grader import (
    BertGrader,
    COL_NEEDS_REVIEW,
    COL_PERCENTAGE,
    COL_STUDENT_ID,
    COL_TOTAL_MARK,
    COL_TOTAL_MAX,
    grades_to_row,
)

st.set_page_config(
    page_title="Short Answer Grader",
    page_icon=":mortar_board:",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading BERT model (first run downloads ~440MB)...")
def _load_bert_scorer() -> BertScorer:
    """Cache only the heavy model load. The grader itself is re-built every
    render so edits to grading logic take effect without a server restart."""
    return BertScorer()


def load_grader() -> BertGrader:
    return BertGrader(bert=_load_bert_scorer())


DEFAULT_MAX_MARK = 5.0

_STATE_DEFAULTS: dict = {
    "exam_name": "Untitled Exam",
    "questions": [],
    "graded_students": [],
    "last_single_result": None,
}


def init_state() -> None:
    for key, default in _STATE_DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = (
                list(default) if isinstance(default, list) else default
            )


def reset_all() -> None:
    for key in _STATE_DEFAULTS:
        st.session_state.pop(key, None)
    init_state()


def sidebar() -> None:
    with st.sidebar:
        st.markdown("## :mortar_board: Short Answer Grader")
        st.caption("BERT-powered automatic grading for short-answer questions.")
        st.markdown("---")

        st.markdown("### Current exam")
        st.write(f"**{st.session_state.exam_name}**")
        st.write(f"- Questions: **{len(st.session_state.questions)}**")
        st.write(f"- Students graded: **{len(st.session_state.graded_students)}**")

        st.markdown("---")
        st.markdown("### Save / Load")

        if st.session_state.questions:
            exam_json = json.dumps(
                {
                    "exam_name": st.session_state.exam_name,
                    "questions": st.session_state.questions,
                },
                indent=2,
            )
            st.download_button(
                "Download exam (.json)",
                data=exam_json,
                file_name=f"{st.session_state.exam_name}.json",
                mime="application/json",
            )

        loaded = st.file_uploader(
            "Load exam (.json)", type=["json"], key="exam_uploader"
        )
        if loaded is not None:
            try:
                payload = json.loads(loaded.read().decode("utf-8"))
                st.session_state.exam_name = payload.get("exam_name", "Loaded Exam")
                st.session_state.questions = payload.get("questions", [])
                st.success(
                    f"Loaded {len(st.session_state.questions)} questions from "
                    f"{loaded.name}"
                )
            except Exception as e:
                st.error(f"Could not parse exam: {e}")

        st.markdown("---")
        if st.button(":red[Reset everything]"):
            reset_all()
            st.rerun()

        st.markdown("---")
        st.caption(":gear: Grader v2 — coverage-weighted (40% cosine + 60% concepts)")


def setup_tab() -> None:
    st.header(":clipboard: Setup exam")
    st.caption(
        "Define the questions and the reference (model) answer for each. "
        "These are what students will be graded against."
    )

    st.session_state.exam_name = st.text_input(
        "Exam name",
        value=st.session_state.exam_name,
        help="Used as the default filename for exports.",
    )

    if not st.session_state.questions:
        st.info(
            "No questions yet. Click **Add question** below, or load a saved "
            "exam from the sidebar."
        )

    to_delete: list[int] = []
    for i, q in enumerate(st.session_state.questions):
        is_complete = bool(q.get("question") and q.get("reference"))
        status = ":white_check_mark: Ready" if is_complete else ":warning: Needs both fields"
        with st.container(border=True):
            cols = st.columns([8, 1])
            cols[0].markdown(f"**Question {i + 1}** — {status}")
            if cols[1].button(":x:", key=f"del_{i}", help="Delete this question"):
                to_delete.append(i)

            q["question"] = st.text_input(
                "Question text *(required)*",
                value=q.get("question", ""),
                key=f"q_text_{i}",
                placeholder="e.g. What is recursion?",
            )
            q["reference"] = st.text_area(
                "Reference (model) answer *(required)*",
                value=q.get("reference", ""),
                key=f"q_ref_{i}",
                height=110,
                placeholder=(
                    "e.g. Recursion is when a function calls itself to "
                    "solve a smaller instance of the same problem."
                ),
            )
            q["max_mark"] = st.number_input(
                "Max mark",
                min_value=1.0,
                max_value=100.0,
                value=float(q.get("max_mark", DEFAULT_MAX_MARK)),
                step=1.0,
                key=f"q_max_{i}",
            )

    if to_delete:
        for i in sorted(to_delete, reverse=True):
            st.session_state.questions.pop(i)
        st.session_state.graded_students = []
        st.rerun()

    st.markdown("")
    if st.button(":heavy_plus_sign: Add question", type="primary"):
        st.session_state.questions.append(
            {"question": "", "reference": "", "max_mark": DEFAULT_MAX_MARK}
        )
        st.session_state.graded_students = []
        st.rerun()


def _exam_ready() -> bool:
    qs = st.session_state.questions
    if not qs:
        return False
    return all(q.get("question") and q.get("reference") for q in qs)


def _exam_status() -> tuple[bool, list[str]]:
    """Return (ready, list_of_problems_to_show_user)."""
    qs = st.session_state.questions
    if not qs:
        return False, ["No questions added yet — go to **Setup** and click **Add question**."]
    problems = []
    for i, q in enumerate(qs):
        missing = []
        if not q.get("question"):
            missing.append("question text")
        if not q.get("reference"):
            missing.append("reference answer")
        if missing:
            problems.append(f"**Q{i + 1}** is missing: {' and '.join(missing)}")
    return (not problems), problems


def grade_tab(grader: BertGrader) -> None:
    st.header(":pencil2: Grade students")

    ready, problems = _exam_status()
    if not ready:
        st.warning(
            "Can't grade yet — fix these in the **Setup** tab:\n\n"
            + "\n".join(f"- {p}" for p in problems)
            + "\n\n*Tip: after typing in a field, click outside it (or press Tab) "
            "so Streamlit saves your text.*"
        )
        return

    with st.expander(":bulb: How the grader decides marks", expanded=False):
        st.markdown(
            "- A grade is the cosine similarity between BERT embeddings of "
            "the student answer and the reference, mapped to the question's "
            "max mark.\n"
            "- The grader is **most reliable** when an answer is clearly "
            "right (very similar) or clearly wrong (very different).\n"
            "- For answers in the middle (similarity 35–70%), the grader "
            "flags **:warning: Review** so you can spot-check before "
            "publishing marks. SBERT cosine similarity cannot reliably "
            "distinguish 'wrong answer that uses correct vocabulary' from "
            "'correct paraphrase that uses different words' — so always "
            "review borderline cases."
        )

    mode = st.radio(
        "Grading mode",
        options=["Single student", "Bulk upload (CSV)"],
        horizontal=True,
    )

    if mode == "Single student":
        _grade_single(grader)
    else:
        _grade_bulk(grader)


def _grade_single(grader: BertGrader) -> None:
    questions = st.session_state.questions

    student_id = st.text_input(
        "Student name / ID",
        value="",
        placeholder="e.g. Aman Sharma  (or roll number)",
    )

    answers: list[str] = []
    for i, q in enumerate(questions):
        with st.container(border=True):
            st.markdown(f"**Q{i + 1}.** {q['question']}  *(max {q['max_mark']:.0f})*")
            ans = st.text_area(
                "Student's answer",
                key=f"single_ans_{i}",
                height=110,
                label_visibility="collapsed",
                placeholder="Paste or type the student's answer here...",
            )
            answers.append(ans)

    can_grade = bool(student_id.strip()) and any(a.strip() for a in answers)

    if st.button(":bar_chart: Grade student", type="primary", disabled=not can_grade):
        with st.spinner("Grading with BERT..."):
            grades = grader.grade_exam(
                student_answers=answers,
                reference_answers=[q["reference"] for q in questions],
                questions=[q["question"] for q in questions],
                max_marks=[float(q["max_mark"]) for q in questions],
                with_feedback=True,
            )
        st.session_state.last_single_result = {
            "student_id": student_id,
            "grades": grades,
        }
        row = grades_to_row(student_id, grades)
        existing = next(
            (
                i
                for i, r in enumerate(st.session_state.graded_students)
                if r.get(COL_STUDENT_ID) == student_id
            ),
            None,
        )
        if existing is not None:
            st.session_state.graded_students[existing] = row
        else:
            st.session_state.graded_students.append(row)

    last = st.session_state.last_single_result
    if last:
        _render_single_result(last["student_id"], last["grades"])


def _render_single_result(student_id: str, grades) -> None:
    total = sum(g.mark for g in grades)
    total_max = sum(g.max_mark for g in grades)
    pct = (100.0 * total / total_max) if total_max else 0.0

    st.markdown("---")
    st.subheader(f"Result — {student_id}")
    cols = st.columns(3)
    cols[0].metric("Total mark", f"{total:.2f} / {total_max:.0f}")
    cols[1].metric("Percentage", f"{pct:.1f}%")
    cols[2].metric("Questions", f"{len(grades)}")

    for i, g in enumerate(grades):
        review_tag = "  :warning: review" if g.needs_review else ""
        with st.expander(
            f"Q{i + 1}. {g.question or '(no question text)'}  —  "
            f"**{g.mark:.2f} / {g.max_mark:.0f}**  "
            f"({g.similarity * 100:.0f}% match){review_tag}",
            expanded=(i == 0),
        ):
            st.markdown(f"**Reference answer:** {g.reference_answer}")
            st.markdown(f"**Student answer:** {g.student_answer or '_(empty)_'}")
            if g.feedback:
                st.markdown(f"**Feedback:** {feedback_summary(g.feedback)}")
                fb_df = pd.DataFrame(
                    [
                        {
                            "Concept (from reference)": f.concept,
                            "Match %": round(f.similarity * 100, 1),
                            "Covered?": ":white_check_mark:" if f.covered else ":x:",
                        }
                        for f in g.feedback
                    ]
                )
                st.dataframe(
                    fb_df, hide_index=True, use_container_width=True
                )


def _csv_template_for_current_exam() -> str:
    n = len(st.session_state.questions)
    cols = ["student_id"] + [f"q{i + 1}" for i in range(n)]
    sample = ["EXAMPLE-001"] + [
        "(student's answer to this question)" for _ in range(n)
    ]
    df = pd.DataFrame([sample], columns=cols)
    return df.to_csv(index=False)


def _grade_bulk(grader: BertGrader) -> None:
    n_q = len(st.session_state.questions)
    st.markdown(
        f"Upload a CSV with one row per student. The expected columns are "
        f"`student_id, q1, q2, ..., q{n_q}` — one column per exam question, "
        f"in order."
    )

    st.download_button(
        ":arrow_down_small: Download CSV template",
        data=_csv_template_for_current_exam(),
        file_name="grading_template.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader(
        "Upload student answers CSV",
        type=["csv"],
        key="bulk_uploader",
    )
    if uploaded is None:
        return

    try:
        df = pd.read_csv(uploaded)
    except Exception as e:
        st.error(f"Could not read CSV: {e}")
        return

    expected_cols = ["student_id"] + [f"q{i + 1}" for i in range(n_q)]
    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        st.error(
            f"Uploaded CSV is missing required columns: {missing}.  "
            f"Expected: {expected_cols}"
        )
        return

    st.write(f"Loaded **{len(df)}** students. Preview:")
    st.dataframe(df[expected_cols].head(8), hide_index=True, use_container_width=True)

    if st.button(":bar_chart: Grade all", type="primary"):
        students = []
        for _, row in df.iterrows():
            students.append(
                {
                    "student_id": str(row["student_id"]),
                    "answers": [
                        str(row[f"q{i + 1}"]) if pd.notna(row[f"q{i + 1}"]) else ""
                        for i in range(n_q)
                    ],
                }
            )
        with st.spinner(f"Grading {len(students)} students..."):
            results = grader.grade_class(students, st.session_state.questions)
        st.session_state.graded_students = results
        st.success(f"Graded {len(results)} students. See **Results** tab.")


def results_tab() -> None:
    st.header(":bar_chart: Results & export")

    rows = st.session_state.graded_students
    if not rows:
        st.info("No students graded yet. Use the **Grade** tab to add some.")
        return

    df = pd.DataFrame(rows)

    if COL_TOTAL_MARK in df.columns:
        cols = st.columns(4)
        cols[0].metric("Students", len(df))
        cols[1].metric("Class average", f"{df[COL_TOTAL_MARK].mean():.2f}")
        cols[2].metric("Highest", f"{df[COL_TOTAL_MARK].max():.2f}")
        cols[3].metric("Lowest", f"{df[COL_TOTAL_MARK].min():.2f}")

    st.markdown("### All students")
    st.caption(
        "Use the table to spot-check. You can manually override any mark below "
        "in the editable table, then export."
    )

    mark_cols = [c for c in df.columns if c.endswith("_mark") and c != COL_TOTAL_MAX]
    extras = [c for c in [COL_TOTAL_MAX, COL_PERCENTAGE, COL_NEEDS_REVIEW] if c in df.columns]
    edit_cols = [COL_STUDENT_ID] + mark_cols + extras

    edited = st.data_editor(
        df[edit_cols],
        hide_index=True,
        use_container_width=True,
        disabled=[COL_STUDENT_ID, COL_TOTAL_MAX, COL_PERCENTAGE, COL_NEEDS_REVIEW],
        key="results_editor",
    )

    if COL_NEEDS_REVIEW in df.columns:
        flagged = int((df[COL_NEEDS_REVIEW] > 0).sum())
        if flagged:
            st.caption(
                f":warning: {flagged} student(s) have at least one question "
                f"the grader flagged for **manual review** (similarity in the "
                f"35–70% band — neither clearly right nor clearly wrong)."
            )

    per_q_cols = [c for c in mark_cols if c != COL_TOTAL_MARK]
    if per_q_cols:
        edited[COL_TOTAL_MARK] = edited[per_q_cols].sum(axis=1).round(2)
        edited[COL_PERCENTAGE] = (
            100.0 * edited[COL_TOTAL_MARK] / edited[COL_TOTAL_MAX]
        ).round(2)

    if per_q_cols:
        st.markdown("### Per-question difficulty")
        per_q = []
        for c in per_q_cols:
            qnum = c.replace("_mark", "")
            per_q.append(
                {
                    "Question": qnum.upper(),
                    "Mean mark": round(edited[c].mean(), 2),
                    "Max mark": round(edited[c].max(), 2),
                    "Min mark": round(edited[c].min(), 2),
                    "Std dev": round(edited[c].std(ddof=0), 2),
                }
            )
        st.dataframe(pd.DataFrame(per_q), hide_index=True, use_container_width=True)
        st.bar_chart(
            pd.DataFrame(per_q).set_index("Question")["Mean mark"],
            height=240,
        )

    st.markdown("### Export")
    fname_safe = (
        st.session_state.exam_name.replace(" ", "_").replace("/", "-")
        or "graded_results"
    )
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")

    csv_buf = io.StringIO()
    edited.to_csv(csv_buf, index=False)
    st.download_button(
        ":arrow_down_small: Download graded CSV",
        data=csv_buf.getvalue(),
        file_name=f"{fname_safe}_graded_{timestamp}.csv",
        mime="text/csv",
        type="primary",
    )


def main() -> None:
    init_state()
    sidebar()

    grader = load_grader()

    setup, grade, results = st.tabs(
        [":clipboard: Setup", ":pencil2: Grade", ":bar_chart: Results"]
    )
    with setup:
        setup_tab()
    with grade:
        grade_tab(grader)
    with results:
        results_tab()


if __name__ == "__main__":
    main()
