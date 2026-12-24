"""Teacher-facing Short Answer Grader (BERT-powered).

A teacher:
  1. Sets up an exam (questions + reference answers + max marks per question).
  2. Grades student answers — one student at a time, or a whole class at
     once by uploading a CSV. Both paths use the same grader, so a student
     gets the same mark either way.
  3. Reviews results, manually overrides if needed, and exports a graded CSV.

Grading uses two BERT models: a Sentence-BERT bi-encoder for similarity and a
cross-encoder fine-tuned on NLI for judging meaning (see ``src/grader.py``).
"""

from __future__ import annotations

import io
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.bert_model import BertScorer
from src.entailment import NliScorer
from src.feedback import feedback_summary
from src.student_feedback import (
    VERDICT_CORRECT,
    VERDICT_PARTIAL,
    verdict,
    written_feedback,
)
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


@st.cache_resource(show_spinner="Loading BERT bi-encoder (first run downloads ~440MB)...")
def _load_bert_scorer() -> BertScorer:
    """Cache only the heavy model load. The grader itself is re-built every
    render so edits to grading logic take effect without a server restart."""
    return BertScorer()


@st.cache_resource(
    show_spinner="Loading BERT cross-encoder for meaning checks (first run downloads ~370MB)..."
)
def _load_nli_scorer() -> NliScorer:
    """The cross-encoder that judges *meaning* rather than word overlap.

    Loaded separately from the bi-encoder so that if it is unavailable (no
    network on first run) the app still starts and falls back to
    similarity-only grading.
    """
    scorer = NliScorer()
    # Touch `available` here so the download happens inside this spinner
    # rather than during the first grading click.
    _ = scorer.available
    return scorer


def load_grader() -> BertGrader:
    return BertGrader(bert=_load_bert_scorer(), nli=_load_nli_scorer())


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


def _upsert_graded_rows(existing: list[dict], new_rows: list[dict]) -> list[dict]:
    """Merge ``new_rows`` into ``existing`` by student_id.

    A row with a student_id already present is replaced in place; anything
    new is appended. Order of ``existing`` is preserved, so re-grading a
    student updates their row rather than adding a duplicate.
    """
    result = list(existing)
    index_by_id = {r.get(COL_STUDENT_ID): i for i, r in enumerate(result)}
    for row in new_rows:
        sid = row.get(COL_STUDENT_ID)
        if sid in index_by_id:
            result[index_by_id[sid]] = row
        else:
            index_by_id[sid] = len(result)
            result.append(row)
    return result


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
        if st.button(":red[Reset everything]"):
            reset_all()
            st.rerun()

        st.markdown("---")
        st.caption(
            ":gear: Grader v3 — BERT bi-encoder (similarity) + BERT "
            "cross-encoder (meaning & contradiction)"
        )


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
            "No questions yet. Click **Add question** below."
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

    if not grader.nli_available:
        st.warning(
            ":warning: **Meaning checks are unavailable** — the BERT "
            "cross-encoder could not be loaded (usually no internet on first "
            "run). Grading has fallen back to similarity only, which cannot "
            "tell a correct paraphrase apart from a wrong answer that reuses "
            "the reference's wording. **Review every mark**, then restart the "
            "app with a connection to enable full grading."
        )

    with st.expander(":bulb: How the grader decides marks", expanded=False):
        st.markdown(
            "Each answer is read by **two BERT models**:\n\n"
            "1. **Bi-encoder (Sentence-BERT)** — measures how close the "
            "answer is to the reference in wording and topic.\n"
            "2. **Cross-encoder (NLI)** — reads the answer and the reference "
            "*together* and judges whether the answer actually **states** "
            "each part of the reference, and whether it **contradicts** it.\n\n"
            "The mark is driven mainly by the second model. Similarity alone "
            "is not enough to grade with: measured on this project's "
            "benchmark, *\"a function **never** calls itself\"* scores **0.89** "
            "similarity against *\"a function calls itself\"* — higher than a "
            "correct paraphrase scores (0.66) — because it copies the wording "
            "and only flips the meaning. So the grader also checks:\n\n"
            "- **Contradiction** — an answer asserting the opposite of the "
            "reference scores 0 and is flagged for review.\n"
            "- **Concept coverage** — the reference is split into its "
            "separate claims, and each is checked individually, so an answer "
            "covering half of a two-part reference earns roughly half marks.\n"
            "- **Keyword soup** — an answer that is just the reference's "
            "keywords with the grammar removed earns nothing, because it "
            "asserts nothing.\n\n"
            "Answers that land mid-range are still flagged "
            "**:warning: Review** — please spot-check those before "
            "publishing marks."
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
        st.session_state.graded_students = _upsert_graded_rows(
            st.session_state.graded_students, [row]
        )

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
        contra_tag = "  :no_entry: contradicts reference" if g.contradicted else ""
        with st.expander(
            f"Q{i + 1}. {g.question or '(no question text)'}  —  "
            f"**{g.mark:.2f} / {g.max_mark:.0f}**  "
            f"({g.coverage * 100:.0f}% of reference stated)"
            f"{contra_tag}{review_tag}",
            expanded=(i == 0),
        ):
            st.markdown(f"**Reference answer:** {g.reference_answer}")
            st.markdown(f"**Student answer:** {g.student_answer or '_(empty)_'}")
            _show_feedback(verdict(g), written_feedback(g))

            if g.contradicted:
                st.error(
                    ":no_entry: This answer **contradicts** the reference — it "
                    "asserts the opposite of what the model answer says, so it "
                    "scores 0. Contradictions are always worth a quick check."
                )

            # Similarity is shown as a secondary diagnostic only. It is the
            # signal that used to drive the mark and it is exactly the one
            # that rates confidently-wrong answers highly, so presenting it
            # as "% match" next to the grade would mislead the teacher.
            st.caption(
                f"Wording similarity: {g.similarity * 100:.0f}% "
                f"(diagnostic only — a wrong answer that copies the "
                f"reference's phrasing can score high here)"
            )

            if g.feedback:
                st.markdown(f"**Point by point:** {feedback_summary(g.feedback)}")
                fb_df = pd.DataFrame(
                    [
                        {
                            "Concept (from reference)": f.concept,
                            "Stated by student?": (
                                ":no_entry: contradicted"
                                if f.contradicted
                                else (
                                    ":white_check_mark: yes"
                                    if f.covered
                                    else ":x: no"
                                )
                            ),
                            "Confidence %": round(f.score * 100, 1),
                            "Wording sim %": round(f.similarity * 100, 1),
                        }
                        for f in g.feedback
                    ]
                )
                st.dataframe(
                    fb_df, hide_index=True, use_container_width=True
                )


def _bulk_csv_columns(n_questions: int) -> list[str]:
    return [COL_STUDENT_ID] + [f"q{i + 1}" for i in range(n_questions)]


def _csv_template_for_exam(questions: list[dict]) -> str:
    """A one-row example CSV whose columns match the current exam."""
    cols = _bulk_csv_columns(len(questions))
    sample = ["EXAMPLE-001"] + [
        f"(student's answer to: {q.get('question') or f'Q{i + 1}'})"
        for i, q in enumerate(questions)
    ]
    return pd.DataFrame([sample], columns=cols).to_csv(index=False)


def _students_from_csv(
    df: pd.DataFrame, n_questions: int
) -> tuple[list[dict], list[str]]:
    """Turn an uploaded answers CSV into ``grade_class`` input.

    Returns ``(students, problems)``. ``problems`` is non-empty when the CSV
    cannot be graded at all (missing columns) or when individual rows were
    skipped (no student ID). Column names are matched case-insensitively and
    ignoring surrounding spaces, so ``Student_ID`` or `` Q1 `` still work.
    Blank answers are kept as empty strings and score 0, just as an empty
    box does in single-student grading.
    """
    expected = _bulk_csv_columns(n_questions)
    by_norm = {str(c).strip().lower(): c for c in df.columns}
    missing = [c for c in expected if c not in by_norm]
    if missing:
        return [], [
            f"The CSV is missing these columns: {', '.join(missing)}. "
            f"Expected: {', '.join(expected)} (one column per exam question, "
            f"in order). Download the template to get the right layout."
        ]

    def cell(row, col: str) -> str:
        v = row[by_norm[col]]
        return "" if pd.isna(v) else str(v).strip()

    students: list[dict] = []
    problems: list[str] = []
    for line_no, (_, row) in enumerate(df.iterrows(), start=2):
        sid = cell(row, COL_STUDENT_ID)
        if not sid:
            problems.append(f"Row {line_no} has no student_id and was skipped.")
            continue
        students.append(
            {
                COL_STUDENT_ID: sid,
                "answers": [cell(row, f"q{i + 1}") for i in range(n_questions)],
            }
        )

    seen: dict[str, int] = {}
    for s in students:
        seen[s[COL_STUDENT_ID]] = seen.get(s[COL_STUDENT_ID], 0) + 1
    dupes = [sid for sid, n in seen.items() if n > 1]
    if dupes:
        problems.append(
            "These student IDs appear more than once; only the last row for "
            f"each is kept: {', '.join(dupes)}."
        )
    return students, problems


def _grade_bulk(grader: BertGrader) -> None:
    questions = st.session_state.questions
    n_q = len(questions)
    st.markdown(
        "Upload a CSV with **one row per student**. Columns: "
        f"`{', '.join(_bulk_csv_columns(n_q))}` — one column per exam "
        "question, in the same order as the **Setup** tab."
    )
    st.caption(
        "Every answer is graded exactly as in single-student mode: by meaning "
        "(the NLI cross-encoder), with the same contradiction, keyword-soup "
        "and coverage checks."
    )

    st.download_button(
        ":arrow_down_small: Download CSV template",
        data=_csv_template_for_exam(questions),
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
        # dtype=str keeps IDs like "007" intact and stops pandas turning
        # numeric-looking answers into floats.
        df = pd.read_csv(uploaded, dtype=str, keep_default_na=False)
    except Exception as e:
        st.error(f"Could not read the CSV file: {e}")
        return

    students, problems = _students_from_csv(df, n_q)
    for p in problems:
        (st.warning if students else st.error)(p)
    if not students:
        return

    st.write(f"Loaded **{len(students)}** student(s). Preview:")
    preview = pd.DataFrame(
        [
            {COL_STUDENT_ID: s[COL_STUDENT_ID]}
            | {f"q{i + 1}": a for i, a in enumerate(s["answers"])}
            for s in students[:8]
        ]
    )
    st.dataframe(preview, hide_index=True, use_container_width=True)

    if st.button(":bar_chart: Grade all", type="primary"):
        with st.spinner(f"Grading {len(students)} students with BERT..."):
            rows = grader.grade_class(students, questions)
        # Merge rather than overwrite, so students graded one at a time
        # earlier are kept and a re-uploaded student's row is updated.
        st.session_state.graded_students = _upsert_graded_rows(
            st.session_state.graded_students, rows
        )
        flagged = sum(1 for r in rows if r.get(COL_NEEDS_REVIEW, 0) > 0)
        msg = f"Graded {len(rows)} student(s). See the **Results** tab."
        if flagged:
            msg += f" {flagged} have answers flagged for review."
        st.success(msg)


def _show_feedback(result: str, note: str) -> None:
    """A student's verdict and written feedback, coloured by verdict."""
    box = (
        st.success
        if result == VERDICT_CORRECT
        else st.warning
        if result == VERDICT_PARTIAL
        else st.error
    )
    box(f"**{result}** — {note}")


def _feedback_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.endswith("_result") or c.endswith("_feedback")]


def _student_feedback_section(df: pd.DataFrame, edited: pd.DataFrame) -> None:
    fb_cols = _feedback_columns(df)
    if not fb_cols:
        return
    st.markdown("### Feedback for students")
    st.caption(
        "Written feedback for each answer: what the student got right, what "
        "they missed, and any errors. It reflects the automatic grade, so "
        "check it if you changed that student's mark above."
    )
    ids = df[COL_STUDENT_ID].astype(str).tolist()
    pick = st.selectbox("Student", ids, key="feedback_student")
    i = ids.index(pick)
    questions = st.session_state.questions
    n_q = sum(1 for c in fb_cols if c.endswith("_result"))
    for q in range(n_q):
        res_col, fb_col, mark_col = f"q{q + 1}_result", f"q{q + 1}_feedback", f"q{q + 1}_mark"
        if res_col not in df.columns:
            continue
        title = questions[q]["question"] if q < len(questions) else f"Q{q + 1}"
        mark = edited[mark_col].iloc[i] if mark_col in edited.columns else None
        max_mark = questions[q]["max_mark"] if q < len(questions) else None
        mark_txt = f" — {mark:.2f} / {max_mark:.0f}" if mark is not None and max_mark else ""
        st.markdown(f"**Q{q + 1}. {title}**{mark_txt}")
        _show_feedback(str(df[res_col].iloc[i]), str(df[fb_col].iloc[i]))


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

    # Per-question marks are editable; total_mark/total_max/percentage are
    # derived (recomputed below from the per-question marks) so they must be
    # disabled in the editor — otherwise a teacher can type into total_mark
    # and have their edit silently discarded a moment later.
    mark_cols = [c for c in df.columns if c.endswith("_mark") and c != COL_TOTAL_MARK]
    extras = [
        c
        for c in [COL_TOTAL_MARK, COL_TOTAL_MAX, COL_PERCENTAGE, COL_NEEDS_REVIEW]
        if c in df.columns
    ]
    edit_cols = [COL_STUDENT_ID] + mark_cols + extras

    edited = st.data_editor(
        df[edit_cols],
        hide_index=True,
        use_container_width=True,
        disabled=[COL_STUDENT_ID] + extras,
        key="results_editor",
    )

    if COL_NEEDS_REVIEW in df.columns:
        flagged = int((df[COL_NEEDS_REVIEW] > 0).sum())
        if flagged:
            st.caption(
                f":warning: {flagged} student(s) have at least one question "
                f"flagged for **manual review** — the mark landed mid-range, "
                f"or the answer contradicts the reference."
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

    _student_feedback_section(df, edited)

    st.markdown("### Export")
    fname_safe = (
        st.session_state.exam_name.replace(" ", "_").replace("/", "-")
        or "graded_results"
    )
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")

    # Marks (with any manual overrides) plus each answer's verdict and
    # written feedback, so the exported file can be shared with students.
    export = edited.copy()
    for c in _feedback_columns(df):
        export[c] = df[c].values
    csv_buf = io.StringIO()
    export.to_csv(csv_buf, index=False)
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
