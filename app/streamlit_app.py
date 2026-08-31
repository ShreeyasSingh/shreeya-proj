"""Teacher-facing Short Answer Grader (BERT-powered).

A teacher:
  1. Sets up an exam (questions + reference answers + max marks per question).
  2. Grades student answers, one student at a time.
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
    scorer.available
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

    _grade_single(grader)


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
                st.markdown(f"**Feedback:** {feedback_summary(g.feedback)}")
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
