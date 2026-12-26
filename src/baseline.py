"""TF-IDF + cosine similarity lexical baseline for comparison."""

from __future__ import annotations

from typing import Iterable, List, Optional, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .preprocessing import clean_text_for_sbert, clamp01, scale_score


class TfidfBaselineGrader:
    """Lightweight lexical baseline using TF-IDF vectors and cosine similarity."""

    def __init__(self, ngram_range: tuple[int, int] = (1, 2)) -> None:
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=ngram_range,
            sublinear_tf=True,
        )
        self._fitted = False

    def fit(self, corpus: Iterable[str]) -> "TfidfBaselineGrader":
        cleaned = [clean_text_for_sbert(doc) for doc in corpus]
        self.vectorizer.fit(cleaned)
        self._fitted = True
        return self

    def compute_similarities(
        self,
        reference_answers: Sequence[str],
        student_answers: Sequence[str],
    ) -> np.ndarray:
        """Compute row-wise cosine similarities between reference and student answers."""
        refs = [clean_text_for_sbert(r) for r in reference_answers]
        studs = [clean_text_for_sbert(s) for s in student_answers]

        if not self._fitted:
            self.fit(refs + studs)

        ref_vecs = self.vectorizer.transform(refs)
        stud_vecs = self.vectorizer.transform(studs)

        # Element-wise cosine similarity for L2-normalized sparse TF-IDF matrices
        sims = np.asarray(ref_vecs.multiply(stud_vecs).sum(axis=1)).ravel()
        return np.clip(sims, 0.0, 1.0)

    def predict_scores(
        self,
        reference_answers: Sequence[str],
        student_answers: Sequence[str],
        max_marks: float = 5.0,
    ) -> np.ndarray:
        """Predict scores on [0, max_marks] from TF-IDF cosine similarity."""
        sims = self.compute_similarities(reference_answers, student_answers)
        return np.round(sims * float(max_marks), 4)

    def grade_one(
        self,
        reference_answer: str,
        student_answer: str,
        max_marks: float = 5.0,
    ) -> dict:
        """Grade a single answer pair using pair-wise TF-IDF if not corpus-fitted."""
        ref = clean_text_for_sbert(reference_answer)
        stud = clean_text_for_sbert(student_answer)
        if not ref or not stud:
            return {"similarity": 0.0, "estimated_marks": 0.0}

        if self._fitted:
            sim = float(self.compute_similarities([ref], [stud])[0])
        else:
            local_vec = TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2))
            try:
                mat = local_vec.fit_transform([ref, stud])
                sim = float(cosine_similarity(mat[0:1], mat[1:2])[0, 0])
            except ValueError:
                sim = 0.0

        sim_clamped = clamp01(sim)
        return {
            "similarity": sim_clamped,
            "estimated_marks": scale_score(sim_clamped, max_marks),
        }
