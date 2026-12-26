"""Core grading engine using frozen Sentence-BERT and keyword coverage.

Follows the project proposal strictly:
- Pre-trained Sentence-BERT encoder: sentence-transformers/all-mpnet-base-v2
- Frozen weights (inference only, no fine-tuning, no question-vector subtraction)
- Cosine similarity: S_ans = (u_S · u_R) / (||u_S|| × ||u_R||)
- Lightweight keyword coverage check for key reference-answer terms
- Transparent weighted combination scaled to the instructor's maximum marks
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .keywords import KeywordResult, compute_keyword_coverage
from .preprocessing import clamp01, clean_text_for_sbert, scale_score

DEFAULT_MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
LOCAL_MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "all-mpnet-base-v2"
DEFAULT_WEIGHT_SEMANTIC = 0.75
DEFAULT_WEIGHT_KEYWORD = 0.25
DEFAULT_KEYWORD_METHOD = "content_terms"
DEFAULT_MAX_KEYWORDS = 12

_METRICS_JSON = Path(__file__).resolve().parent.parent / "outputs" / "metrics.json"


def resolve_model_path(model_name: str = DEFAULT_MODEL_NAME) -> str:
    """Use bundled local model directory when present, else Hugging Face Hub ID."""
    if model_name == DEFAULT_MODEL_NAME and (LOCAL_MODEL_DIR / "model.safetensors").exists():
        return str(LOCAL_MODEL_DIR)
    return model_name


def load_tuned_config(metrics_path: Optional[Path] = None) -> dict:
    """Load validated weights/settings from outputs/metrics.json if available."""
    path = metrics_path or _METRICS_JSON
    config = {
        "model_name": DEFAULT_MODEL_NAME,
        "weight_semantic": DEFAULT_WEIGHT_SEMANTIC,
        "weight_keyword": DEFAULT_WEIGHT_KEYWORD,
        "keyword_method": DEFAULT_KEYWORD_METHOD,
        "max_keywords": DEFAULT_MAX_KEYWORDS,
        "calibrated": False,
    }
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            selected = data.get("selected_config", {})
            if selected:
                config.update(
                    {
                        "weight_semantic": float(selected.get("weight_semantic", config["weight_semantic"])),
                        "weight_keyword": float(selected.get("weight_keyword", config["weight_keyword"])),
                        "keyword_method": str(selected.get("keyword_method", config["keyword_method"])),
                        "max_keywords": int(selected.get("max_keywords", config["max_keywords"])),
                        "calibrated": True,
                    }
                )
        except (OSError, json.JSONDecodeError, ValueError):
            pass
    return config


@dataclass
class GradingResult:
    """Complete, transparent grading output for a single student response."""

    question: str
    reference_answer: str
    student_answer: str
    max_marks: float
    raw_cosine_similarity: float
    semantic_similarity: float
    keyword_coverage: float
    weight_semantic: float
    weight_keyword: float
    combined_score: float
    estimated_marks: float
    matched_keywords: List[str]
    missing_keywords: List[str]
    all_keywords: List[str]
    keyword_method: str
    model_name: str
    formula_text: str


class SBERTGradingEngine:
    """Decision-support grading engine using frozen Sentence-BERT embeddings."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        weight_semantic: float = DEFAULT_WEIGHT_SEMANTIC,
        weight_keyword: float = DEFAULT_WEIGHT_KEYWORD,
        keyword_method: str = DEFAULT_KEYWORD_METHOD,
        max_keywords: int = DEFAULT_MAX_KEYWORDS,
        tfidf_vectorizer: Optional[TfidfVectorizer] = None,
        device: Optional[str] = None,
    ) -> None:
        if weight_semantic < 0 or weight_keyword < 0 or (weight_semantic + weight_keyword) <= 0:
            raise ValueError("Weights must be non-negative and sum to a positive value.")

        total_w = float(weight_semantic) + float(weight_keyword)
        self.model_name = model_name
        self.weight_semantic = float(weight_semantic) / total_w
        self.weight_keyword = float(weight_keyword) / total_w
        self.keyword_method = keyword_method
        self.max_keywords = max_keywords
        self.tfidf_vectorizer = tfidf_vectorizer
        self.device = device
        self._model = None

    def _load_model(self):
        """Lazily load the frozen Sentence-BERT model."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            load_target = resolve_model_path(self.model_name)
            self._model = SentenceTransformer(load_target, device=self.device)
            self._model.eval()
            for param in self._model.parameters():
                param.requires_grad = False
        return self._model

    def encode(self, texts: Sequence[str], batch_size: int = 32, show_progress_bar: bool = False) -> np.ndarray:
        """Generate L2-normalized sentence embeddings with frozen SBERT weights."""
        model = self._load_model()
        cleaned = [clean_text_for_sbert(t) for t in texts]
        embeddings = model.encode(
            cleaned,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return np.asarray(embeddings, dtype=np.float32)

    @staticmethod
    def cosine_similarity_pair(u_ref: np.ndarray, u_stud: np.ndarray) -> float:
        """Compute S_ans = (u_S · u_R) / (||u_S|| × ||u_R||)."""
        norm_r = float(np.linalg.norm(u_ref))
        norm_s = float(np.linalg.norm(u_stud))
        if norm_r == 0.0 or norm_s == 0.0:
            return 0.0
        return float(np.dot(u_stud, u_ref) / (norm_s * norm_r))

    @staticmethod
    def cosine_similarity_batch(ref_embeddings: np.ndarray, stud_embeddings: np.ndarray) -> np.ndarray:
        """Compute row-wise cosine similarities for two arrays of embeddings."""
        ref_norms = np.linalg.norm(ref_embeddings, axis=1, keepdims=True)
        stud_norms = np.linalg.norm(stud_embeddings, axis=1, keepdims=True)
        denom = np.maximum(ref_norms * stud_norms, 1e-12)
        sims = np.sum(ref_embeddings * stud_embeddings, axis=1, keepdims=True) / denom
        return sims.ravel()

    def grade_answer(
        self,
        question: str,
        reference_answer: str,
        student_answer: str,
        max_marks: float = 5.0,
        custom_keywords: Optional[Sequence[str]] = None,
        weight_semantic: Optional[float] = None,
        weight_keyword: Optional[float] = None,
        keyword_method: Optional[str] = None,
    ) -> GradingResult:
        """Grade a single student answer transparently against a reference answer."""
        q_clean = clean_text_for_sbert(question)
        r_clean = clean_text_for_sbert(reference_answer)
        s_clean = clean_text_for_sbert(student_answer)

        # Resolve weights (allow UI override for exploration)
        ws = self.weight_semantic if weight_semantic is None else float(weight_semantic)
        wk = self.weight_keyword if weight_keyword is None else float(weight_keyword)
        total_w = ws + wk
        if total_w <= 0:
            ws, wk = 1.0, 0.0
        else:
            ws, wk = ws / total_w, wk / total_w

        kw_method = keyword_method or self.keyword_method

        # Keyword coverage
        kw_res: KeywordResult = compute_keyword_coverage(
            reference_answer=r_clean,
            student_answer=s_clean,
            method=kw_method,
            max_keywords=self.max_keywords,
            tfidf_vectorizer=self.tfidf_vectorizer,
            custom_keywords=custom_keywords,
        )

        # Handle empty student answer explicitly
        if not s_clean:
            raw_sim = 0.0
            sim_clamped = 0.0
        elif s_clean.lower() == r_clean.lower():
            raw_sim = 1.0
            sim_clamped = 1.0
        else:
            emb = self.encode([r_clean, s_clean])
            raw_sim = self.cosine_similarity_pair(emb[0], emb[1])
            sim_clamped = clamp01(raw_sim)

        combined = clamp01(ws * sim_clamped + wk * kw_res.coverage)
        estimated = scale_score(combined, max_marks)
        formula = (
            f"({ws:.2f} × {sim_clamped:.4f} + {wk:.2f} × {kw_res.coverage:.4f}) "
            f"× {float(max_marks):.2f} = {estimated:.2f} / {float(max_marks):.2f}"
        )

        return GradingResult(
            question=q_clean,
            reference_answer=r_clean,
            student_answer=s_clean,
            max_marks=float(max_marks),
            raw_cosine_similarity=round(raw_sim, 4),
            semantic_similarity=round(sim_clamped, 4),
            keyword_coverage=round(kw_res.coverage, 4),
            weight_semantic=round(ws, 4),
            weight_keyword=round(wk, 4),
            combined_score=round(combined, 4),
            estimated_marks=estimated,
            matched_keywords=kw_res.matched,
            missing_keywords=kw_res.missing,
            all_keywords=kw_res.keywords,
            keyword_method=kw_res.method,
            model_name=self.model_name,
            formula_text=formula,
        )
