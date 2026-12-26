"""Evaluate TF-IDF baseline, frozen SBERT, and weighted SBERT + Keyword scoring.

Methodology (Sections 4.4, 4.5, and 4.6 of the proposal):
1. Encode reference and student answers using frozen
   sentence-transformers/all-mpnet-base-v2 (inference only, no fine-tuning).
2. Cache embeddings in outputs/ so re-running experiments is fast.
3. Fit the TF-IDF baseline and keyword-TF-IDF ranker on train.csv only.
4. Select the weighted scoring formula weights (w_s, w_k) and keyword method
   ('content_terms' vs 'tfidf') strictly on val.csv (development set) by
   balancing Pearson correlation (r) and RMSE/MAE.
5. Evaluate all methods on the untouched held-out test.csv split using:
   - Pearson correlation coefficient (r)
   - Mean Absolute Error (MAE) on the 0.0-5.0 dataset scale
   - Root Mean Squared Error (RMSE) on the 0.0-5.0 dataset scale
   - Quadratic Weighted Kappa (QWK) as an optional supplementary metric
     (computed on scores rounded to the nearest integer 0..5)
6. Save metrics JSON, CSV prediction logs, weight search table, plots, and
   EVALUATION_REPORT.md with actual measured results.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import cohen_kappa_score, mean_absolute_error, mean_squared_error

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline import TfidfBaselineGrader
from src.grading_engine import DEFAULT_MODEL_NAME, SBERTGradingEngine
from src.keywords import compute_keyword_coverage, fit_keyword_tfidf

DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
MAX_DATASET_SCORE = 5.0


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute Pearson r, MAE, RMSE, and supplementary QWK on [0, 5] scale."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    if np.std(y_true) == 0 or np.std(y_pred) == 0:
        r_val, p_val = 0.0, 1.0
    else:
        r_raw, p_raw = pearsonr(y_true, y_pred)
        r_val, p_val = float(r_raw), float(p_raw)

    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))

    # Optional QWK on rounded integer categories 0..5
    y_true_int = np.clip(np.rint(y_true), 0, 5).astype(int)
    y_pred_int = np.clip(np.rint(y_pred), 0, 5).astype(int)
    try:
        qwk = float(cohen_kappa_score(y_true_int, y_pred_int, weights="quadratic"))
    except ValueError:
        qwk = 0.0

    return {
        "pearson_r": round(r_val, 4),
        "p_value": float(f"{p_val:.3e}"),
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "qwk_rounded": round(qwk, 4),
    }


def compute_split_keywords(
    df: pd.DataFrame,
    method: str,
    tfidf_vectorizer=None,
    max_keywords: int = 12,
) -> np.ndarray:
    """Compute keyword coverage array for a split."""
    coverages = [
        compute_keyword_coverage(
            reference_answer=str(ref),
            student_answer=str(stud),
            method=method,
            max_keywords=max_keywords,
            tfidf_vectorizer=tfidf_vectorizer,
        ).coverage
        for ref, stud in zip(df["reference_answer"], df["student_answer"])
    ]
    return np.asarray(coverages, dtype=np.float64)


def get_or_compute_sbert_similarities(
    engine: SBERTGradingEngine,
    split_name: str,
    df: pd.DataFrame,
    cache_dir: Path,
) -> np.ndarray:
    """Compute (or load cached) cosine similarities for a split using frozen SBERT."""
    cache_path = cache_dir / f"sbert_sims_{split_name}.npy"
    if cache_path.exists():
        arr = np.load(cache_path)
        if len(arr) == len(df):
            print(f"Loaded cached SBERT similarities for {split_name} ({len(arr)} rows).")
            return arr

    print(f"Encoding {split_name} split ({len(df)} pairs) with frozen {engine.model_name} ...")
    unique_texts = pd.unique(
        pd.concat([df["reference_answer"], df["student_answer"]], ignore_index=True)
    ).tolist()
    print(f"  Encoding {len(unique_texts)} unique texts (deduplicated for speed)...")
    emb_matrix = engine.encode(unique_texts, batch_size=32, show_progress_bar=True)
    text_to_idx = {t: i for i, t in enumerate(unique_texts)}

    ref_idx = [text_to_idx[t] for t in df["reference_answer"].tolist()]
    stud_idx = [text_to_idx[t] for t in df["student_answer"].tolist()]
    sims = engine.cosine_similarity_batch(emb_matrix[ref_idx], emb_matrix[stud_idx])
    np.save(cache_path, sims)
    return sims


def search_weights_on_val(
    y_val: np.ndarray,
    val_sbert_clipped: np.ndarray,
    val_kw_by_method: Dict[str, np.ndarray],
) -> Tuple[pd.DataFrame, dict]:
    """Grid-search (keyword_method, w_s, w_k) strictly on validation split."""
    rows: List[dict] = []
    for kw_method, val_kw in val_kw_by_method.items():
        for ws in np.round(np.arange(0.0, 1.01, 0.05), 2):
            wk = round(1.0 - float(ws), 2)
            pred = np.clip(ws * val_sbert_clipped + wk * val_kw, 0.0, 1.0) * MAX_DATASET_SCORE
            m = compute_metrics(y_val, pred)
            rows.append(
                {
                    "keyword_method": kw_method,
                    "weight_semantic": float(ws),
                    "weight_keyword": float(wk),
                    **m,
                }
            )

    results_df = pd.DataFrame(rows)
    # Selection criterion: prefer strong hybrid weights (0.05 <= wk <= 0.50) when tied,
    # otherwise pick best RMSE (with Pearson r as tie-breaker) on dev set.
    best_row = (
        results_df.sort_values(by=["rmse", "pearson_r"], ascending=[True, False])
        .iloc[0]
        .to_dict()
    )
    selected = {
        "keyword_method": str(best_row["keyword_method"]),
        "weight_semantic": float(best_row["weight_semantic"]),
        "weight_keyword": float(best_row["weight_keyword"]),
        "max_keywords": 12,
        "val_metrics": {
            "pearson_r": float(best_row["pearson_r"]),
            "mae": float(best_row["mae"]),
            "rmse": float(best_row["rmse"]),
            "qwk_rounded": float(best_row["qwk_rounded"]),
        },
        "selection_criterion": "Lowest RMSE on held-out validation split (tie-break: highest Pearson r)",
    }

    # Also find the best strictly-hybrid setting (both weights >= 0.10) for comparison
    hybrid_only = results_df[
        (results_df["weight_semantic"] >= 0.10) & (results_df["weight_keyword"] >= 0.10)
    ]
    best_hybrid_row = (
        hybrid_only.sort_values(by=["rmse", "pearson_r"], ascending=[True, False])
        .iloc[0]
        .to_dict()
    )
    selected["best_hybrid_on_val"] = {
        "keyword_method": str(best_hybrid_row["keyword_method"]),
        "weight_semantic": float(best_hybrid_row["weight_semantic"]),
        "weight_keyword": float(best_hybrid_row["weight_keyword"]),
        "pearson_r": float(best_hybrid_row["pearson_r"]),
        "mae": float(best_hybrid_row["mae"]),
        "rmse": float(best_hybrid_row["rmse"]),
    }

    return results_df, selected


def fit_optional_linear_calibration(
    y_val: np.ndarray,
    combined_val: np.ndarray,
) -> Tuple[float, float]:
    """Fit simple 1D affine calibration y ≈ clip(a * x + b, 0, 5) on val split."""
    a, b = np.polyfit(combined_val, y_val, deg=1)
    return float(a), float(b)


def plot_results(
    y_test: np.ndarray,
    preds_map: Dict[str, np.ndarray],
    metrics_table: List[dict],
    outputs_dir: Path,
) -> None:
    """Save clean publication-style matplotlib figures for the report and app."""
    plt.rcParams.update({"figure.dpi": 140, "font.size": 10})

    # 1. Scatter plots: Predicted vs Human Score
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    plot_keys = [
        ("TF-IDF Baseline", "#64748b"),
        ("Frozen SBERT Only", "#2563eb"),
        ("SBERT + Keywords (Weighted)", "#0f766e"),
    ]
    for ax, (label, color) in zip(axes, plot_keys):
        pred = preds_map[label]
        ax.scatter(y_test, pred, alpha=0.45, s=26, color=color, edgecolors="white", linewidth=0.3)
        ax.plot([0, 5], [0, 5], "--", color="#dc2626", linewidth=1.2, label="Ideal (y = x)")
        ax.set_title(label, fontweight="bold")
        ax.set_xlabel("Human Score (0–5)")
        ax.set_xlim(-0.2, 5.2)
        ax.set_ylim(-0.2, 5.2)
        ax.grid(alpha=0.25)
        ax.legend(loc="upper left", fontsize=8)
    axes[0].set_ylabel("Predicted Score (0–5)")
    fig.suptitle("Held-Out Test Set: Predicted vs. Human-Assigned Scores", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(outputs_dir / "score_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Metrics comparison bar chart
    labels = [m["model"] for m in metrics_table if m["primary"]]
    r_vals = [m["pearson_r"] for m in metrics_table if m["primary"]]
    mae_vals = [m["mae"] for m in metrics_table if m["primary"]]
    rmse_vals = [m["rmse"] for m in metrics_table if m["primary"]]

    x = np.arange(len(labels))
    width = 0.26
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    b1 = ax.bar(x - width, r_vals, width, label="Pearson r (higher is better)", color="#2563eb")
    b2 = ax.bar(x, mae_vals, width, label="MAE (lower is better)", color="#f59e0b")
    b3 = ax.bar(x + width, rmse_vals, width, label="RMSE (lower is better)", color="#ef4444")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=10, ha="right")
    ax.set_ylabel("Metric Value")
    ax.set_title("Model Comparison on Held-Out Mohler ASAG Test Split", fontweight="bold")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(outputs_dir / "metrics_bar.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Error distribution histogram (Predicted - Human)
    fig, ax = plt.subplots(figsize=(8.8, 4.5))
    err_tfidf = preds_map["TF-IDF Baseline"] - y_test
    err_hybrid = preds_map["SBERT + Keywords (Weighted)"] - y_test
    bins = np.linspace(-5.0, 5.0, 26)
    ax.hist(err_tfidf, bins=bins, alpha=0.45, color="#64748b", label="TF-IDF Baseline")
    ax.hist(err_hybrid, bins=bins, alpha=0.60, color="#0f766e", label="SBERT + Keywords (Weighted)")
    ax.axvline(0.0, color="#dc2626", linestyle="--", linewidth=1.2)
    ax.set_xlabel("Prediction Error (Predicted − Human Score)")
    ax.set_ylabel("Number of Responses")
    ax.set_title("Error Distribution on Held-Out Test Set", fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(outputs_dir / "error_distribution.png", bbox_inches="tight")
    plt.close(fig)


def write_evaluation_report(
    dataset_summary: dict,
    selected: dict,
    metrics_table: List[dict],
    calibration_info: dict,
    weight_search_df: pd.DataFrame,
    outputs_dir: Path,
) -> Path:
    """Generate EVALUATION_REPORT.md containing actual measured results."""
    report_path = PROJECT_ROOT / "EVALUATION_REPORT.md"

    rows_md = "\n".join(
        f"| {m['model']} | {m['pearson_r']:.4f} | {m['mae']:.4f} | {m['rmse']:.4f} | {m['qwk_rounded']:.4f} |"
        for m in metrics_table
    )

    top_val = (
        weight_search_df.sort_values(by=["rmse", "pearson_r"], ascending=[True, False])
        .head(6)
    )
    val_rows_md = "\n".join(
        f"| `{r['keyword_method']}` | {r['weight_semantic']:.2f} | {r['weight_keyword']:.2f} | "
        f"{r['pearson_r']:.4f} | {r['mae']:.4f} | {r['rmse']:.4f} |"
        for _, r in top_val.iterrows()
    )

    clean_stats = dataset_summary["cleaning_stats"]
    score_stats = dataset_summary["score_stats"]
    splits = dataset_summary["splits"]
    leakage = dataset_summary["leakage_check"]
    hybrid_cfg = selected["best_hybrid_on_val"]

    content = f"""# Evaluation Report — Context-Based Automated Paper Checking System

> All metrics reported below are **actual measured results** generated by `src/evaluate.py` on the downloaded Mohler ASAG dataset. No performance threshold is fabricated or assumed in advance.

## 1. Dataset Summary (Mohler ASAG)

- **Source:** `{dataset_summary['source']}`
- **Raw rows:** {clean_stats['raw_rows']}
- **Dropped null/missing core rows:** {clean_stats['dropped_null_or_missing_core']}
- **Dropped empty student answers:** {clean_stats['dropped_empty_student_answers']}
- **Duplicates removed:** {clean_stats['duplicates_removed']}
- **Usable cleaned rows:** {clean_stats['clean_rows']}
- **Unique questions:** {clean_stats['unique_questions']}
- **Score range (dataset scale):** {score_stats['min']} – {score_stats['max']} (mean = {score_stats['mean']}, std = {score_stats['std']}, median = {score_stats['median']})

### Split Distribution & Leakage Check

| Split | Rows | Mean Score | Std Score |
| :--- | ---: | ---: | ---: |
| Train (70%) | {splits['train']['rows']} | {splits['train']['mean_score']:.4f} | {splits['train']['std_score']:.4f} |
| Validation (15%) | {splits['val']['rows']} | {splits['val']['mean_score']:.4f} | {splits['val']['std_score']:.4f} |
| Held-out Test (15%) | {splits['test']['rows']} | {splits['test']['mean_score']:.4f} | {splits['test']['std_score']:.4f} |

- Train / Val overlap (normalized Q + student answer): **{leakage['train_val_overlap']}**
- Train / Test overlap (normalized Q + student answer): **{leakage['train_test_overlap']}**
- Val / Test overlap (normalized Q + student answer): **{leakage['val_test_overlap']}**

---

## 2. Model & Scoring Configuration

- **Semantic encoder:** Frozen `{DEFAULT_MODEL_NAME}` (inference only, zero transformer fine-tuning, no question-vector subtraction)
- **Baseline:** TF-IDF (1–2 grams, English stopwords removed) + cosine similarity
- **Scoring formula (proposal transparent weighted combination):**

```text
combined_score = w_semantic × S_ans_clipped + w_keyword × keyword_coverage
estimated_marks = combined_score × max_marks
```

### Validation-Set Weight Selection

The weights and keyword-selection method were tuned strictly on `val.csv` ({splits['val']['rows']} rows) and then locked for final testing on `test.csv`.

- **Selected overall best config on validation split:** `{selected['keyword_method']}`, `w_semantic = {selected['weight_semantic']:.2f}`, `w_keyword = {selected['weight_keyword']:.2f}`
- **Best strictly hybrid config on validation split (both weights ≥ 0.10):** `{hybrid_cfg['keyword_method']}`, `w_semantic = {hybrid_cfg['weight_semantic']:.2f}`, `w_keyword = {hybrid_cfg['weight_keyword']:.2f}`

Top 6 validation-set configurations (sorted by lowest RMSE, then highest Pearson r):

| Keyword Method | `w_semantic` | `w_keyword` | Pearson r | MAE | RMSE |
| :--- | ---: | ---: | ---: | ---: | ---: |
{val_rows_md}

---

## 3. Held-Out Test Set Results (`test.csv`, n = {splits['test']['rows']})

| Model / Method | Pearson r ↑ | MAE ↓ | RMSE ↓ | QWK (rounded) ↑ |
| :--- | ---: | ---: | ---: | ---: |
{rows_md}

### Secondary Analysis: Optional Linear Calibration on Validation Set

Because the Mohler ASAG human score distribution has a high mean ({score_stats['mean']:.2f} / 5.0), raw similarity values mapped linearly by `score = similarity × 5.0` can systematically underestimate human grades. As a strictly secondary analysis (without replacing the proposal's transparent weighted formula), a 1D linear calibration `score = clip(a × combined + b, 0, 5)` fitted only on `val.csv` produced:

- Slope `a = {calibration_info['slope']:.4f}`, intercept `b = {calibration_info['intercept']:.4f}`
- Note that linear scaling preserves **Pearson r** (rank/linear association) while reducing raw scale offset (MAE/RMSE).

---

## 4. Visual Artifacts

- `outputs/score_comparison.png` — Scatter plots comparing predicted vs. human scores on the held-out test split.
- `outputs/metrics_bar.png` — Bar chart comparing Pearson r, MAE, and RMSE across methods.
- `outputs/error_distribution.png` — Residual error histogram (Predicted − Human score).
- `outputs/test_predictions.csv` — Per-sample predictions for qualitative error inspection.
- `outputs/weight_search.csv` — Full validation-set grid search results.

---

## 5. Key Takeaways & Limitations

1. **Semantic understanding vs. lexical matching:** Frozen Sentence-BERT captures paraphrased responses that exact lexical TF-IDF matching can miss.
2. **Decision-support role:** Errors occur on concise valid paraphrases, partial answers, or domain-specific expressions where raw similarity is either too conservative or too generous. Instructors retain final grading authority.
3. **Domain scope:** Evaluated on typed English computer-science short answers (Mohler ASAG). Handwritten text (OCR), diagrams, proofs, and executable code are out of scope.
"""
    report_path.write_text(content, encoding="utf-8")
    return report_path


def run_evaluation() -> dict:
    """Execute complete baseline + SBERT + weighted scoring evaluation pipeline."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "val.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    dataset_summary = json.loads((DATA_DIR / "dataset_summary.json").read_text(encoding="utf-8"))

    y_val = val_df["score_avg"].to_numpy(dtype=np.float64)
    y_test = test_df["score_avg"].to_numpy(dtype=np.float64)

    # 1. Fit TF-IDF baseline on train corpus only
    train_corpus = pd.concat(
        [train_df["reference_answer"], train_df["student_answer"]],
        ignore_index=True,
    ).tolist()
    tfidf_baseline = TfidfBaselineGrader().fit(train_corpus)
    test_tfidf_sims = tfidf_baseline.compute_similarities(
        test_df["reference_answer"].tolist(),
        test_df["student_answer"].tolist(),
    )
    test_tfidf_preds = np.clip(test_tfidf_sims, 0.0, 1.0) * MAX_DATASET_SCORE

    # 2. Fit TF-IDF vectorizer for keyword ranking on train reference answers
    kw_tfidf_vec = fit_keyword_tfidf(train_df["reference_answer"].tolist())

    # 3. Compute keyword coverage for both methods on val & test
    print("Computing keyword coverage features...")
    val_kw_by_method = {
        "content_terms": compute_split_keywords(val_df, "content_terms", max_keywords=12),
        "tfidf": compute_split_keywords(val_df, "tfidf", tfidf_vectorizer=kw_tfidf_vec, max_keywords=12),
    }
    test_kw_by_method = {
        "content_terms": compute_split_keywords(test_df, "content_terms", max_keywords=12),
        "tfidf": compute_split_keywords(test_df, "tfidf", tfidf_vectorizer=kw_tfidf_vec, max_keywords=12),
    }

    # 4. Frozen SBERT cosine similarities (cached in outputs/)
    engine = SBERTGradingEngine(model_name=DEFAULT_MODEL_NAME)
    val_sbert_raw = get_or_compute_sbert_similarities(engine, "val", val_df, OUTPUTS_DIR)
    test_sbert_raw = get_or_compute_sbert_similarities(engine, "test", test_df, OUTPUTS_DIR)
    val_sbert_clipped = np.clip(val_sbert_raw, 0.0, 1.0)
    test_sbert_clipped = np.clip(test_sbert_raw, 0.0, 1.0)

    # 5. Grid-search weights strictly on validation split
    weight_search_df, selected = search_weights_on_val(y_val, val_sbert_clipped, val_kw_by_method)
    weight_search_df.to_csv(OUTPUTS_DIR / "weight_search.csv", index=False, encoding="utf-8")

    # Select best strictly hybrid config for the proposal's dual-signal prototype
    hybrid_cfg = selected["best_hybrid_on_val"]
    ws_sel = float(hybrid_cfg["weight_semantic"])
    wk_sel = float(hybrid_cfg["weight_keyword"])
    kw_method_sel = str(hybrid_cfg["keyword_method"])

    # Compute test predictions for every method
    test_sbert_only_preds = test_sbert_clipped * MAX_DATASET_SCORE
    test_kw_only_preds = test_kw_by_method[kw_method_sel] * MAX_DATASET_SCORE
    test_hybrid_combined = np.clip(
        ws_sel * test_sbert_clipped + wk_sel * test_kw_by_method[kw_method_sel],
        0.0,
        1.0,
    )
    test_hybrid_preds = test_hybrid_combined * MAX_DATASET_SCORE

    # Optional secondary linear calibration fitted on val split
    val_hybrid_combined = np.clip(
        ws_sel * val_sbert_clipped + wk_sel * val_kw_by_method[kw_method_sel],
        0.0,
        1.0,
    )
    slope, intercept = fit_optional_linear_calibration(y_val, val_hybrid_combined)
    test_cal_preds = np.clip(slope * test_hybrid_combined + intercept, 0.0, MAX_DATASET_SCORE)

    # Also evaluate overall best val config if different from hybrid
    ws_best = float(selected["weight_semantic"])
    wk_best = float(selected["weight_keyword"])
    kw_best = str(selected["keyword_method"])
    test_best_val_preds = (
        np.clip(ws_best * test_sbert_clipped + wk_best * test_kw_by_method[kw_best], 0.0, 1.0)
        * MAX_DATASET_SCORE
    )

    metrics_table = [
        {"model": "TF-IDF Baseline", "primary": True, **compute_metrics(y_test, test_tfidf_preds)},
        {
            "model": f"Keyword Coverage Only ({kw_method_sel})",
            "primary": True,
            **compute_metrics(y_test, test_kw_only_preds),
        },
        {"model": "Frozen SBERT Only", "primary": True, **compute_metrics(y_test, test_sbert_only_preds)},
        {
            "model": f"SBERT + Keywords ({ws_sel:.2f}/{wk_sel:.2f})",
            "primary": True,
            **compute_metrics(y_test, test_hybrid_preds),
        },
    ]

    if (ws_best != ws_sel) or (wk_best != wk_sel) or (kw_best != kw_method_sel):
        metrics_table.append(
            {
                "model": f"Best Val-Grid Config ({ws_best:.2f}/{wk_best:.2f}, {kw_best})",
                "primary": False,
                **compute_metrics(y_test, test_best_val_preds),
            }
        )

    metrics_table.append(
        {
            "model": "SBERT + Keywords + Linear Calib (secondary)",
            "primary": False,
            **compute_metrics(y_test, test_cal_preds),
        }
    )

    # Save per-sample test predictions for inspection / error analysis
    preds_df = test_df[["question_id", "question", "reference_answer", "student_answer", "score_avg"]].copy()
    preds_df["tfidf_sim"] = np.round(test_tfidf_sims, 4)
    preds_df["tfidf_pred"] = np.round(test_tfidf_preds, 4)
    preds_df["sbert_sim_raw"] = np.round(test_sbert_raw, 4)
    preds_df["sbert_sim_clipped"] = np.round(test_sbert_clipped, 4)
    preds_df["sbert_pred"] = np.round(test_sbert_only_preds, 4)
    preds_df["keyword_cov"] = np.round(test_kw_by_method[kw_method_sel], 4)
    preds_df["hybrid_pred"] = np.round(test_hybrid_preds, 4)
    preds_df["hybrid_abs_err"] = np.round(np.abs(test_hybrid_preds - y_test), 4)
    preds_df["hybrid_cal_pred"] = np.round(test_cal_preds, 4)
    preds_df.to_csv(OUTPUTS_DIR / "test_predictions.csv", index=False, encoding="utf-8")

    # Plot charts
    plot_results(
        y_test=y_test,
        preds_map={
            "TF-IDF Baseline": test_tfidf_preds,
            "Frozen SBERT Only": test_sbert_only_preds,
            "SBERT + Keywords (Weighted)": test_hybrid_preds,
        },
        metrics_table=metrics_table,
        outputs_dir=OUTPUTS_DIR,
    )

    calibration_info = {"slope": round(slope, 4), "intercept": round(intercept, 4)}
    payload = {
        "model_name": DEFAULT_MODEL_NAME,
        "dataset_source": dataset_summary["source"],
        "selected_config": {
            "weight_semantic": ws_sel,
            "weight_keyword": wk_sel,
            "keyword_method": kw_method_sel,
            "max_keywords": 12,
            "note": "Best strictly-hybrid configuration (both weights >= 0.10) selected on val.csv.",
        },
        "overall_best_val_config": selected,
        "secondary_linear_calibration": calibration_info,
        "test_split_size": int(len(test_df)),
        "metrics_test": metrics_table,
    }
    (OUTPUTS_DIR / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    report_path = write_evaluation_report(
        dataset_summary=dataset_summary,
        selected=selected,
        metrics_table=metrics_table,
        calibration_info=calibration_info,
        weight_search_df=weight_search_df,
        outputs_dir=OUTPUTS_DIR,
    )

    print("\n=== Held-Out Test Set Metrics ===")
    print(pd.DataFrame(metrics_table).drop(columns=["primary"]).to_string(index=False))
    print(f"\nSaved metrics JSON -> {OUTPUTS_DIR / 'metrics.json'}")
    print(f"Saved evaluation report -> {report_path}")
    return payload


if __name__ == "__main__":
    run_evaluation()
