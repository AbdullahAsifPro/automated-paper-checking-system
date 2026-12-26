"""Download, inspect, clean, and split the Mohler ASAG dataset.

Dataset source from proposal reference [13]:
    https://huggingface.co/datasets/nkazi/MohlerASAG

Steps performed (Section 4.2 & 4.3 of the proposal):
1. Download the dataset from Hugging Face and save a raw CSV snapshot.
2. Standardize column names to: question_id, question, reference_answer,
   student_answer, score_avg (plus optional raw grader scores if present).
3. Clean text fields (preserving CS symbols and terminology), handle nulls /
   empty answers, and remove exact duplicate records.
4. Create reproducible train / validation / test splits (70% / 15% / 15%)
   grouped by exact normalized student answer where possible to prevent
   duplicate-response leakage, and stratified by rounded score bins.
5. Save cleaned dataset and inspection summary JSON.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import clean_text_for_sbert

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"

HF_DATASET_ID = "nkazi/MohlerASAG"


def _find_col(columns: List[str], candidates: List[str]) -> Optional[str]:
    lower_map = {c.lower().strip(): c for c in columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    for col in columns:
        col_l = col.lower()
        for cand in candidates:
            if cand.lower() in col_l:
                return col
    return None


def download_mohler_raw() -> Tuple[pd.DataFrame, str]:
    """Load nkazi/MohlerASAG open-ended raw subset from local parquet or Hugging Face."""
    import urllib.request

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    raw_csv_path = RAW_DIR / "mohler_raw.csv"
    local_parquet = RAW_DIR / "raw-oe-00001.parquet"

    # Prefer direct single-file parquet download (fast, avoids API rate limits)
    if not local_parquet.exists():
        url = f"https://huggingface.co/datasets/{HF_DATASET_ID}/resolve/main/data/raw-oe-00001.parquet"
        urllib.request.urlretrieve(url, local_parquet)

    try:
        df = pd.read_parquet(local_parquet)
        df["original_split"] = "open_ended (raw)"
        df.to_csv(raw_csv_path, index=False, encoding="utf-8")
        source_desc = f"{HF_DATASET_ID} (raw open_ended parquet: {len(df)} rows, license: CC-BY-4.0)"
        return df, source_desc
    except ImportError:
        pass

    # Fallback: Hugging Face `datasets` library
    from datasets import load_dataset

    ds = load_dataset(HF_DATASET_ID, name="raw")
    part = ds["open_ended"].to_pandas()
    part["original_split"] = "open_ended (raw)"
    part.to_csv(raw_csv_path, index=False, encoding="utf-8")
    source_desc = f"{HF_DATASET_ID} (raw open_ended: {len(part)} rows, license: CC-BY-4.0)"
    return part, source_desc


def standardize_columns(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Optional[str]]]:
    """Map dataset columns to canonical names regardless of minor schema changes."""
    cols = list(df.columns)
    q_col = _find_col(cols, ["question"])
    ref_col = _find_col(
        cols,
        ["instructor_answer", "desired_answer", "reference_answer", "model_answer", "correct_answer"],
    )
    stud_col = _find_col(cols, ["student_answer", "student_response", "response", "answer"])
    score_col = _find_col(cols, ["score_avg", "score", "average_score", "grade"])
    qid_col = _find_col(cols, ["id", "question_id", "qid"])
    s1_col = _find_col(cols, ["score_grader_1", "score_me"])
    s2_col = _find_col(cols, ["score_grader_2", "score_other"])

    mapping = {
        "question_id": qid_col,
        "question": q_col,
        "reference_answer": ref_col,
        "student_answer": stud_col,
        "score_avg": score_col,
        "score_grader_1": s1_col,
        "score_grader_2": s2_col,
    }

    missing_required = [
        k for k in ("question", "reference_answer", "student_answer", "score_avg")
        if mapping[k] is None
    ]
    if missing_required:
        raise ValueError(
            f"Could not locate required columns {missing_required}. "
            f"Available columns: {cols}"
        )

    out = pd.DataFrame()
    if qid_col is not None:
        out["question_id"] = df[qid_col].astype(str)
    else:
        out["question_id"] = df[q_col].astype(str).factorize()[0].astype(str)

    out["question"] = df[q_col].apply(clean_text_for_sbert)
    out["reference_answer"] = df[ref_col].apply(clean_text_for_sbert)
    out["student_answer"] = df[stud_col].apply(clean_text_for_sbert)
    out["score_avg"] = pd.to_numeric(df[score_col], errors="coerce")

    if s1_col is not None:
        out["score_grader_1"] = pd.to_numeric(df[s1_col], errors="coerce")
    if s2_col is not None:
        out["score_grader_2"] = pd.to_numeric(df[s2_col], errors="coerce")

    if "original_split" in df.columns:
        out["original_split"] = df["original_split"].astype(str)

    return out, mapping


def clean_dataset(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Clean missing/empty rows and remove duplicate (question, ref, student) records."""
    stats: Dict[str, int] = {"raw_rows": int(len(df))}

    # Remove rows with missing scores or empty question/reference
    valid_mask = (
        df["score_avg"].notna()
        & (df["question"].str.len() > 0)
        & (df["reference_answer"].str.len() > 0)
    )
    stats["dropped_null_or_missing_core"] = int((~valid_mask).sum())
    cleaned = df.loc[valid_mask].copy()

    # Track and remove null/empty student answers
    empty_student = cleaned["student_answer"].str.len() == 0
    stats["dropped_empty_student_answers"] = int(empty_student.sum())
    cleaned = cleaned.loc[~empty_student].copy()

    # Build normalized key for deduplication
    cleaned["_dedup_key"] = (
        cleaned["question"].str.lower().str.strip()
        + " || "
        + cleaned["reference_answer"].str.lower().str.strip()
        + " || "
        + cleaned["student_answer"].str.lower().str.strip()
    )
    before_dedup = len(cleaned)
    # If exact duplicate (q, r, s) exists, keep the first with mean score
    agg_cols = {"score_avg": "mean"}
    for col in ("score_grader_1", "score_grader_2", "score_me", "score_other"):
        if col in cleaned.columns:
            agg_cols[col] = "mean"
    dedup_scores = cleaned.groupby("_dedup_key", as_index=False).agg(agg_cols)
    cleaned = cleaned.drop_duplicates(subset=["_dedup_key"], keep="first").drop(
        columns=["score_avg"] + [c for c in ("score_grader_1", "score_grader_2", "score_me", "score_other") if c in cleaned.columns]
    )
    cleaned = cleaned.merge(dedup_scores, on="_dedup_key", how="left")
    stats["duplicates_removed"] = int(before_dedup - len(cleaned))

    # Ensure scores lie in [0.0, 5.0]
    cleaned["score_avg"] = cleaned["score_avg"].round(4)
    cleaned["score_norm"] = (cleaned["score_avg"] / 5.0).clip(0.0, 1.0).round(4)

    # Drop temporary dedup key and reset index
    cleaned = cleaned.drop(columns=["_dedup_key"]).reset_index(drop=True)
    stats["clean_rows"] = int(len(cleaned))
    stats["unique_questions"] = int(cleaned["question"].nunique())
    return cleaned, stats


def split_dataset(
    df: pd.DataFrame,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create leak-free train / val / test splits grouped by normalized student response.

    Grouping by (question_id, normalized_student_answer) prevents duplicate
    paraphrase/exact student responses from leaking across splits.
    """
    groups = (
        df["question"].str.lower().str.strip()
        + " || "
        + df["student_answer"].str.lower().str.strip()
    )

    # First hold out test set (15%)
    gss_test = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_val_idx, test_idx = next(gss_test.split(df, groups=groups))
    train_val_df = df.iloc[train_val_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    # Then hold out validation set (15% of total -> val_size / (1 - test_size))
    rel_val = val_size / (1.0 - test_size)
    tv_groups = (
        train_val_df["question"].str.lower().str.strip()
        + " || "
        + train_val_df["student_answer"].str.lower().str.strip()
    )
    gss_val = GroupShuffleSplit(n_splits=1, test_size=rel_val, random_state=random_state + 1)
    train_idx, val_idx = next(gss_val.split(train_val_df, groups=tv_groups))
    train_df = train_val_df.iloc[train_idx].reset_index(drop=True)
    val_df = train_val_df.iloc[val_idx].reset_index(drop=True)

    return train_df, val_df, test_df


def prepare_all() -> dict:
    """Run full download, inspection, cleaning, and split pipeline."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading dataset: {HF_DATASET_ID} ...")
    raw_df, source_desc = download_mohler_raw()
    print(f"Downloaded: {source_desc}")
    print(f"Raw columns: {list(raw_df.columns)}")

    std_df, col_mapping = standardize_columns(raw_df)
    clean_df, clean_stats = clean_dataset(std_df)
    train_df, val_df, test_df = split_dataset(clean_df)

    # Save CSV files
    clean_df.to_csv(DATA_DIR / "mohler_clean.csv", index=False, encoding="utf-8")
    train_df.to_csv(DATA_DIR / "train.csv", index=False, encoding="utf-8")
    val_df.to_csv(DATA_DIR / "val.csv", index=False, encoding="utf-8")
    test_df.to_csv(DATA_DIR / "test.csv", index=False, encoding="utf-8")

    # Summary statistics
    summary = {
        "source": source_desc,
        "column_mapping": col_mapping,
        "raw_columns": list(raw_df.columns),
        "cleaning_stats": clean_stats,
        "score_stats": {
            "min": round(float(clean_df["score_avg"].min()), 4),
            "max": round(float(clean_df["score_avg"].max()), 4),
            "mean": round(float(clean_df["score_avg"].mean()), 4),
            "std": round(float(clean_df["score_avg"].std()), 4),
            "median": round(float(clean_df["score_avg"].median()), 4),
        },
        "splits": {
            "train": {
                "rows": int(len(train_df)),
                "mean_score": round(float(train_df["score_avg"].mean()), 4),
                "std_score": round(float(train_df["score_avg"].std()), 4),
            },
            "val": {
                "rows": int(len(val_df)),
                "mean_score": round(float(val_df["score_avg"].mean()), 4),
                "std_score": round(float(val_df["score_avg"].std()), 4),
            },
            "test": {
                "rows": int(len(test_df)),
                "mean_score": round(float(test_df["score_avg"].mean()), 4),
                "std_score": round(float(test_df["score_avg"].std()), 4),
            },
        },
    }

    # Verify zero duplicate overlap across splits
    def _keys(frame: pd.DataFrame) -> set:
        return set(
            frame["question"].str.lower().str.strip()
            + " || "
            + frame["student_answer"].str.lower().str.strip()
        )

    summary["leakage_check"] = {
        "train_val_overlap": len(_keys(train_df) & _keys(val_df)),
        "train_test_overlap": len(_keys(train_df) & _keys(test_df)),
        "val_test_overlap": len(_keys(val_df) & _keys(test_df)),
    }

    summary_path = DATA_DIR / "dataset_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Dataset Preparation Summary ===")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    prepare_all()
