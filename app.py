"""Streamlit prototype for the Context-Based Automated Paper Checking System.

Run locally with:
    streamlit run app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline import TfidfBaselineGrader
from src.grading_engine import DEFAULT_MODEL_NAME, SBERTGradingEngine, load_tuned_config
from src.keywords import fit_keyword_tfidf, parse_custom_keywords
from src.preprocessing import validate_inputs

DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

st.set_page_config(
    page_title="Automated Paper Checking System",
    page_icon="📝",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean, modern styling for keyword badges and metric cards
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .chip-matched {
        display: inline-block;
        background-color: #dcfce7;
        color: #166534;
        border: 1px solid #86efac;
        border-radius: 999px;
        padding: 0.2rem 0.65rem;
        margin: 0.18rem 0.22rem 0.18rem 0;
        font-size: 0.85rem;
        font-weight: 500;
    }
    .chip-missing {
        display: inline-block;
        background-color: #fee2e2;
        color: #991b1b;
        border: 1px solid #fca5a5;
        border-radius: 999px;
        padding: 0.2rem 0.65rem;
        margin: 0.18rem 0.22rem 0.18rem 0;
        font-size: 0.85rem;
        font-weight: 500;
    }
    .formula-box {
        background-color: #f8fafc;
        border-left: 4px solid #2563eb;
        padding: 0.85rem 1rem;
        border-radius: 0.35rem;
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        font-size: 0.92rem;
        color: #0f172a;
    }
    .disclaimer-box {
        background-color: #fffbeb;
        border: 1px solid #fcd34d;
        border-radius: 0.4rem;
        padding: 0.65rem 0.9rem;
        color: #92400e;
        font-size: 0.88rem;
        margin-top: 0.75rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading frozen Sentence-BERT model (all-mpnet-base-v2)...")
def load_engine_and_vectorizers():
    """Load and cache the frozen SBERT grading engine and optional train-fitted vectorizers."""
    cfg = load_tuned_config()
    kw_tfidf = None
    baseline = TfidfBaselineGrader()

    train_path = DATA_DIR / "train.csv"
    if train_path.exists():
        train_df = pd.read_csv(train_path)
        kw_tfidf = fit_keyword_tfidf(train_df["reference_answer"].astype(str).tolist())
        corpus = pd.concat(
            [train_df["reference_answer"].astype(str), train_df["student_answer"].astype(str)],
            ignore_index=True,
        ).tolist()
        baseline.fit(corpus)

    engine = SBERTGradingEngine(
        model_name=cfg["model_name"],
        weight_semantic=cfg["weight_semantic"],
        weight_keyword=cfg["weight_keyword"],
        keyword_method=cfg["keyword_method"],
        max_keywords=cfg["max_keywords"],
        tfidf_vectorizer=kw_tfidf,
    )
    return engine, baseline, cfg


@st.cache_data
def load_sample_examples() -> List[Dict]:
    """Load sample CS short-answer items from Mohler test split or built-in fallbacks."""
    test_path = DATA_DIR / "test.csv"
    samples: List[Dict] = []
    if test_path.exists():
        df = pd.read_csv(test_path)
        # Pick up to 6 diverse examples spanning low, medium, and high human grades
        high = df[df["score_avg"] >= 4.5].head(2)
        mid = df[(df["score_avg"] >= 2.5) & (df["score_avg"] <= 3.5)].head(2)
        low = df[df["score_avg"] <= 1.5].head(2)
        picked = pd.concat([high, mid, low], ignore_index=True)
        for i, row in picked.iterrows():
            samples.append(
                {
                    "label": f"Mohler Sample #{i + 1} (Human: {row['score_avg']:.1f}/5.0)",
                    "question": str(row["question"]),
                    "reference": str(row["reference_answer"]),
                    "student": str(row["student_answer"]),
                    "max_marks": 5.0,
                    "human_score": float(row["score_avg"]),
                }
            )
    if not samples:
        samples = [
            {
                "label": "Built-in Example: Polymorphism (Good Paraphrase)",
                "question": "What is polymorphism in object-oriented programming?",
                "reference": (
                    "Polymorphism allows objects of different classes to be treated through "
                    "a common interface, enabling the same method call to behave differently "
                    "depending on the object's actual type at runtime."
                ),
                "student": (
                    "In OOP, polymorphism lets a single interface represent multiple object "
                    "types so the same function name can produce different behavior based on "
                    "which class instance executes it."
                ),
                "max_marks": 5.0,
                "human_score": None,
            },
            {
                "label": "Built-in Example: Stack vs Queue (Incomplete)",
                "question": "Explain the main difference between a stack and a queue.",
                "reference": (
                    "A stack follows Last-In First-Out (LIFO) order where elements are pushed "
                    "and popped from the top, whereas a queue follows First-In First-Out (FIFO) "
                    "order where elements are enqueued at the rear and dequeued from the front."
                ),
                "student": (
                    "A stack removes the most recently added item first using LIFO ordering."
                ),
                "max_marks": 5.0,
                "human_score": None,
            },
        ]
    return samples


def load_metrics_json() -> Optional[dict]:
    path = OUTPUTS_DIR / "metrics.json"
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
    return None


def render_keyword_chips(items: List[str], css_class: str, empty_msg: str) -> None:
    if not items:
        st.caption(empty_msg)
        return
    html_chips = "".join(f'<span class="{css_class}">{kw}</span>' for kw in items)
    st.markdown(html_chips, unsafe_allow_html=True)


# --- Header ---
st.title("Context-Based Automated Paper Checking System")
st.caption(
    "NLP & Semantic Similarity prototype · Frozen Sentence-BERT (`all-mpnet-base-v2`) "
    "+ Keyword Coverage · UET Lahore (Department of Computer Science)"
)

engine, baseline_grader, tuned_cfg = load_engine_and_vectorizers()
samples = load_sample_examples()

# --- Sidebar Controls ---
with st.sidebar:
    st.header("Scoring Configuration")
    if tuned_cfg["calibrated"]:
        st.success("Loaded dev-set tuned weights from `outputs/metrics.json`.")
    else:
        st.info("Using default weights (run `src/evaluate.py` to tune on Mohler val split).")

    weight_semantic = st.slider(
        "Semantic Similarity Weight (w_s)",
        min_value=0.0,
        max_value=1.0,
        value=float(tuned_cfg["weight_semantic"]),
        step=0.05,
        help="Weight assigned to frozen SBERT cosine similarity between reference and student answers.",
    )
    weight_keyword = round(1.0 - weight_semantic, 2)
    st.write(f"**Keyword Coverage Weight (w_k):** `{weight_keyword:.2f}`")

    kw_method_options = ["content_terms", "tfidf"]
    default_idx = kw_method_options.index(tuned_cfg["keyword_method"]) if tuned_cfg["keyword_method"] in kw_method_options else 0
    keyword_method = st.selectbox(
        "Keyword Selection Method",
        options=kw_method_options,
        index=default_idx,
        format_func=lambda x: "Content Terms (CS-preserving)" if x == "content_terms" else "TF-IDF Ranked Terms",
    )

    st.divider()
    st.markdown("**Quick Demo Loader**")
    sample_labels = ["-- Select a sample --"] + [s["label"] for s in samples]
    selected_label = st.selectbox("Load Example", sample_labels)
    if st.button("Load Selected Example", use_container_width=True) and selected_label != "-- Select a sample --":
        chosen = next(s for s in samples if s["label"] == selected_label)
        st.session_state["q_input"] = chosen["question"]
        st.session_state["ref_input"] = chosen["reference"]
        st.session_state["stud_input"] = chosen["student"]
        st.session_state["max_marks_input"] = chosen["max_marks"]
        st.session_state["sample_human_score"] = chosen["human_score"]
        st.rerun()

    st.divider()
    st.markdown(
        f"**Model:** `{DEFAULT_MODEL_NAME}`  \n"
        "**Mode:** Inference only (frozen weights)  \n"
        "**Question Subtraction:** Disabled (per proposal)"
    )

# Initialize session defaults
st.session_state.setdefault("q_input", samples[0]["question"])
st.session_state.setdefault("ref_input", samples[0]["reference"])
st.session_state.setdefault("stud_input", samples[0]["student"])
st.session_state.setdefault("max_marks_input", float(samples[0]["max_marks"]))
st.session_state.setdefault("sample_human_score", samples[0]["human_score"])

# --- Tabs ---
tab_single, tab_batch, tab_eval = st.tabs(
    ["Single-Answer Grading", "Batch CSV Grading (Optional)", "Evaluation Report & Metrics"]
)

# ==============================================================================
# TAB 1: Single-Answer Grading (Core Proposal Deliverable)
# ==============================================================================
with tab_single:
    col_in, col_out = st.columns([1.15, 1.0], gap="large")

    with col_in:
        st.subheader("Instructor & Student Inputs")
        question = st.text_area(
            "Question (Context)",
            key="q_input",
            height=80,
            placeholder="Enter the examination question...",
        )
        reference_answer = st.text_area(
            "Reference Answer (Model Answer)",
            key="ref_input",
            height=130,
            placeholder="Enter the instructor's reference answer...",
        )
        student_answer = st.text_area(
            "Student Response (Typed English)",
            key="stud_input",
            height=130,
            placeholder="Enter one student's typed answer...",
        )

        c_marks, c_kw = st.columns([0.45, 0.55])
        with c_marks:
            max_marks = st.number_input(
                "Maximum Marks",
                min_value=0.5,
                max_value=100.0,
                step=0.5,
                key="max_marks_input",
            )
        with c_kw:
            custom_kw_raw = st.text_input(
                "Mandatory Keywords (optional, comma-separated)",
                placeholder="e.g., LIFO, push, pop",
                help="Leave blank to automatically extract keywords from the reference answer.",
            )

        grade_clicked = st.button("Grade Answer", type="primary", use_container_width=True)

    with col_out:
        st.subheader("Grading Result & Feedback")
        if grade_clicked:
            is_valid, errors = validate_inputs(question, reference_answer, student_answer, max_marks)
            if not is_valid:
                for err in errors:
                    st.error(err)
            else:
                custom_kws = parse_custom_keywords(custom_kw_raw)
                with st.spinner("Computing frozen SBERT embeddings and keyword coverage..."):
                    result = engine.grade_answer(
                        question=question,
                        reference_answer=reference_answer,
                        student_answer=student_answer,
                        max_marks=float(max_marks),
                        custom_keywords=custom_kws if custom_kws else None,
                        weight_semantic=weight_semantic,
                        weight_keyword=weight_keyword,
                        keyword_method=keyword_method,
                    )
                    tfidf_res = baseline_grader.grade_one(reference_answer, student_answer, float(max_marks))

                st.session_state["last_result"] = result
                st.session_state["last_tfidf"] = tfidf_res

        if "last_result" in st.session_state:
            res = st.session_state["last_result"]
            tfidf_res = st.session_state["last_tfidf"]

            m1, m2, m3 = st.columns(3)
            m1.metric("Estimated Marks", f"{res.estimated_marks:.2f} / {res.max_marks:.2f}")
            m2.metric("Semantic Similarity", f"{res.semantic_similarity * 100:.1f}%")
            m3.metric("Keyword Coverage", f"{res.keyword_coverage * 100:.1f}%")

            human_ref = st.session_state.get("sample_human_score")
            if human_ref is not None and abs(res.max_marks - 5.0) < 1e-6:
                st.caption(f"Reference human-assigned score (loaded Mohler sample): **{human_ref:.2f} / 5.00**")

            st.progress(min(max(res.combined_score, 0.0), 1.0), text=f"Combined weighted score: {res.combined_score * 100:.1f}%")

            st.markdown("**Transparent Weighted Formula Breakdown**")
            st.markdown(f'<div class="formula-box">{res.formula_text}</div>', unsafe_allow_html=True)

            st.markdown(f"**Matched Keywords** ({len(res.matched_keywords)} / {len(res.all_keywords)} · method: `{res.keyword_method}`)")
            render_keyword_chips(res.matched_keywords, "chip-matched", "No reference keywords matched.")

            st.markdown(f"**Missing Keywords** ({len(res.missing_keywords)})")
            render_keyword_chips(res.missing_keywords, "chip-missing", "All reference keywords matched!")

            with st.expander("Compare with TF-IDF Lexical Baseline"):
                b1, b2 = st.columns(2)
                b1.metric("TF-IDF Similarity", f"{tfidf_res['similarity'] * 100:.1f}%")
                b2.metric("TF-IDF Baseline Marks", f"{tfidf_res['estimated_marks']:.2f} / {res.max_marks:.2f}")
                st.caption(f"Raw (unclipped) SBERT cosine similarity: `{res.raw_cosine_similarity:.4f}`")

            st.markdown(
                '<div class="disclaimer-box"><strong>Decision Support Notice:</strong> '
                "Automated scores are advisory estimates only. Unusual but valid paraphrases may be "
                "underscored; instructors retain final grading authority.</div>",
                unsafe_allow_html=True,
            )
        else:
            st.info("Enter a question, reference answer, and student response, then click **Grade Answer**.")

# ==============================================================================
# TAB 2: Optional Batch CSV Grading
# ==============================================================================
with tab_batch:
    st.subheader("Optional Batch CSV Evaluation")
    st.write(
        "Upload a CSV file containing columns: `question`, `reference_answer`, `student_answer` "
        "(optional: `max_marks`, defaulting to 5.0)."
    )
    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        required = {"question", "reference_answer", "student_answer"}
        if not required.issubset(set(batch_df.columns)):
            st.error(f"CSV is missing required columns: {sorted(required - set(batch_df.columns))}")
        else:
            st.write(f"Loaded **{len(batch_df)}** rows. Preview:")
            st.dataframe(batch_df.head(5), use_container_width=True)
            if st.button("Grade All Rows", type="primary"):
                rows_out = []
                bar = st.progress(0.0)
                for idx, row in batch_df.iterrows():
                    mm = float(row["max_marks"]) if "max_marks" in batch_df.columns and pd.notna(row["max_marks"]) else 5.0
                    r = engine.grade_answer(
                        question=str(row["question"]),
                        reference_answer=str(row["reference_answer"]),
                        student_answer=str(row["student_answer"]),
                        max_marks=mm,
                        weight_semantic=weight_semantic,
                        weight_keyword=weight_keyword,
                        keyword_method=keyword_method,
                    )
                    rows_out.append(
                        {
                            "question": r.question,
                            "student_answer": r.student_answer,
                            "semantic_similarity": r.semantic_similarity,
                            "keyword_coverage": r.keyword_coverage,
                            "estimated_marks": r.estimated_marks,
                            "max_marks": r.max_marks,
                            "matched_keywords": ", ".join(r.matched_keywords),
                            "missing_keywords": ", ".join(r.missing_keywords),
                        }
                    )
                    bar.progress((idx + 1) / len(batch_df))
                out_df = pd.DataFrame(rows_out)
                st.success(f"Graded {len(out_df)} responses.")
                st.dataframe(out_df, use_container_width=True)
                st.download_button(
                    "Download Graded CSV",
                    data=out_df.to_csv(index=False).encode("utf-8"),
                    file_name="graded_results.csv",
                    mime="text/csv",
                )

# ==============================================================================
# TAB 3: Evaluation Metrics & Visualizations
# ==============================================================================
with tab_eval:
    st.subheader("Benchmark Evaluation on Mohler ASAG (Held-Out Test Split)")
    metrics_data = load_metrics_json()
    if metrics_data is None:
        st.warning("Evaluation artifacts not found yet. Run `python src/evaluate.py` to generate metrics and plots.")
    else:
        sel = metrics_data.get("selected_config", {})
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Test Split Size", str(metrics_data.get("test_split_size", "N/A")))
        c2.metric("Tuned w_semantic", f"{sel.get('weight_semantic', 0):.2f}")
        c3.metric("Tuned w_keyword", f"{sel.get('weight_keyword', 0):.2f}")
        c4.metric("Keyword Method", str(sel.get("keyword_method", "N/A")))

        metrics_df = pd.DataFrame(metrics_data["metrics_test"])
        display_df = metrics_df[["model", "pearson_r", "mae", "rmse", "qwk_rounded"]].rename(
            columns={
                "model": "Model / Method",
                "pearson_r": "Pearson r ↑",
                "mae": "MAE ↓",
                "rmse": "RMSE ↓",
                "qwk_rounded": "QWK (rounded) ↑",
            }
        )
        st.dataframe(display_df, use_container_width=True, hide_index=True)

        p1 = OUTPUTS_DIR / "score_comparison.png"
        p2 = OUTPUTS_DIR / "metrics_bar.png"
        p3 = OUTPUTS_DIR / "error_distribution.png"

        if p1.exists():
            st.image(str(p1), caption="Predicted vs. Human-Assigned Scores on Held-Out Test Split", use_container_width=True)
        col_a, col_b = st.columns(2)
        if p2.exists():
            col_a.image(str(p2), caption="Metrics Comparison Across Methods", use_container_width=True)
        if p3.exists():
            col_b.image(str(p3), caption="Prediction Error Distribution (Predicted − Human)", use_container_width=True)

        preds_csv = OUTPUTS_DIR / "test_predictions.csv"
        if preds_csv.exists():
            with st.expander("Inspect Held-Out Test Predictions (Error Analysis)"):
                pdf = pd.read_csv(preds_csv)
                sort_mode = st.radio(
                    "Sort by",
                    ["Largest Errors First", "Smallest Errors First"],
                    horizontal=True,
                )
                shown = pdf.sort_values(
                    "hybrid_abs_err",
                    ascending=(sort_mode == "Smallest Errors First"),
                ).head(25)
                st.dataframe(
                    shown[
                        [
                            "question",
                            "student_answer",
                            "score_avg",
                            "tfidf_pred",
                            "sbert_pred",
                            "keyword_cov",
                            "hybrid_pred",
                            "hybrid_abs_err",
                        ]
                    ],
                    use_container_width=True,
                    hide_index=True,
                )
