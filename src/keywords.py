"""Lightweight keyword extraction and coverage matching for ASAG.

Supports:
1. Content-term extraction (stopword-filtered, CS-symbol-preserving terms from
   the reference answer).
2. TF-IDF-ranked extraction (selects top-K highest-weight reference terms using
   a fitted TF-IDF vectorizer when available).
3. Optional instructor-curated mandatory keywords.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Sequence, Set

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .preprocessing import (
    IMPORTANT_SHORT_TERMS,
    STOPWORDS,
    clean_text_for_sbert,
    light_stem,
    tokenize_for_keywords,
)


@dataclass
class KeywordResult:
    """Structured result for reference-answer keyword coverage."""

    keywords: List[str] = field(default_factory=list)
    matched: List[str] = field(default_factory=list)
    missing: List[str] = field(default_factory=list)
    coverage: float = 0.0
    method: str = "content_terms"


def _unique_preserve_order(items: Iterable[str]) -> List[str]:
    seen: Set[str] = set()
    out: List[str] = []
    for item in items:
        key = item.lower().strip()
        if key and key not in seen:
            seen.add(key)
            out.append(key)
    return out


def extract_content_terms(reference_answer: str, max_keywords: int = 12) -> List[str]:
    """Extract unique content terms from a reference answer, preserving CS tokens."""
    tokens = tokenize_for_keywords(reference_answer)
    candidates = [
        tok for tok in tokens
        if tok not in STOPWORDS and (len(tok) >= 3 or tok in IMPORTANT_SHORT_TERMS)
        and not tok.isdigit()
    ]
    # Deduplicate by light stem so e.g. 'node' and 'nodes' don't double-count.
    seen_stems: Set[str] = set()
    selected: List[str] = []
    for tok in candidates:
        stem = light_stem(tok)
        if stem not in seen_stems:
            seen_stems.add(stem)
            selected.append(tok)
        if len(selected) >= max_keywords:
            break
    return selected


def _tfidf_tokenizer(text: str) -> List[str]:
    """Tokenize and filter stopwords cleanly for TfidfVectorizer."""
    return [tok for tok in tokenize_for_keywords(text) if tok not in STOPWORDS]


def fit_keyword_tfidf(corpus: Sequence[str]) -> TfidfVectorizer:
    """Fit a lightweight TF-IDF vectorizer for ranking reference-answer terms."""
    vectorizer = TfidfVectorizer(
        tokenizer=_tfidf_tokenizer,
        lowercase=True,
        token_pattern=None,
        stop_words=None,
        min_df=1,
        max_features=5000,
    )
    cleaned = [clean_text_for_sbert(doc) for doc in corpus]
    vectorizer.fit(cleaned)
    return vectorizer


def extract_tfidf_keywords(
    reference_answer: str,
    vectorizer: Optional[TfidfVectorizer] = None,
    max_keywords: int = 10,
) -> List[str]:
    """Extract top-K keywords from a reference answer ranked by TF-IDF weight."""
    if vectorizer is None:
        return extract_content_terms(reference_answer, max_keywords=max_keywords)

    cleaned = clean_text_for_sbert(reference_answer)
    if not cleaned:
        return []

    vec = vectorizer.transform([cleaned])
    row = vec.toarray().ravel()
    if row.size == 0 or not np.any(row > 0):
        return extract_content_terms(reference_answer, max_keywords=max_keywords)

    feature_names = vectorizer.get_feature_names_out()
    order = np.argsort(row)[::-1]

    seen_stems: Set[str] = set()
    selected: List[str] = []
    for idx in order:
        if row[idx] <= 0:
            break
        term = str(feature_names[idx])
        if term in STOPWORDS or term.isdigit():
            continue
        if len(term) < 3 and term not in IMPORTANT_SHORT_TERMS:
            continue
        stem = light_stem(term)
        if stem not in seen_stems:
            seen_stems.add(stem)
            selected.append(term)
        if len(selected) >= max_keywords:
            break

    if not selected:
        return extract_content_terms(reference_answer, max_keywords=max_keywords)
    return selected


def parse_custom_keywords(raw_keywords: str) -> List[str]:
    """Parse comma- or newline-separated instructor keywords."""
    if not raw_keywords or not raw_keywords.strip():
        return []
    parts = [p.strip() for p in raw_keywords.replace("\n", ",").split(",")]
    return _unique_preserve_order(parts)


def compute_keyword_coverage(
    reference_answer: str,
    student_answer: str,
    method: str = "content_terms",
    max_keywords: int = 12,
    tfidf_vectorizer: Optional[TfidfVectorizer] = None,
    custom_keywords: Optional[Sequence[str]] = None,
) -> KeywordResult:
    """Compute matched/missing keywords and coverage ratio in [0, 1].

    Args:
        reference_answer: Instructor-provided reference answer.
        student_answer: Student's typed response.
        method: 'content_terms' or 'tfidf'.
        max_keywords: Maximum keywords extracted automatically from the reference.
        tfidf_vectorizer: Optional fitted TfidfVectorizer (used when method='tfidf').
        custom_keywords: Optional instructor-curated list overriding auto extraction.
    """
    if custom_keywords is not None and len(custom_keywords) > 0:
        keywords = _unique_preserve_order(custom_keywords)
        used_method = "curated"
    elif method == "tfidf":
        keywords = extract_tfidf_keywords(
            reference_answer,
            vectorizer=tfidf_vectorizer,
            max_keywords=max_keywords,
        )
        used_method = "tfidf"
    else:
        keywords = extract_content_terms(reference_answer, max_keywords=max_keywords)
        used_method = "content_terms"

    if not keywords:
        return KeywordResult(keywords=[], matched=[], missing=[], coverage=1.0, method=used_method)

    student_clean = clean_text_for_sbert(student_answer).lower()
    student_tokens = tokenize_for_keywords(student_answer)
    student_token_set = set(student_tokens)
    student_stem_set = {light_stem(t) for t in student_tokens}
    # Also expand hyphenated/snake_case student tokens into component parts
    expanded_stems = set(student_stem_set)
    for tok in student_tokens:
        if "-" in tok or "_" in tok:
            for part in tok.replace("_", "-").split("-"):
                if part:
                    expanded_stems.add(light_stem(part))

    matched: List[str] = []
    missing: List[str] = []

    for kw in keywords:
        kw_lower = kw.lower().strip()
        is_match = False

        if " " in kw_lower:
            # Multi-word phrase: check direct substring or all content stems present
            if kw_lower in student_clean:
                is_match = True
            else:
                kw_toks = [
                    t for t in tokenize_for_keywords(kw_lower)
                    if t not in STOPWORDS
                ]
                if kw_toks and all(light_stem(t) in expanded_stems for t in kw_toks):
                    is_match = True
        else:
            kw_stem = light_stem(kw_lower)
            if (
                kw_lower in student_token_set
                or kw_stem in expanded_stems
                or (len(kw_lower) >= 4 and ("-" in kw_lower or "_" in kw_lower)
                    and kw_lower.replace("-", " ").replace("_", " ") in student_clean)
            ):
                is_match = True

        if is_match:
            matched.append(kw)
        else:
            missing.append(kw)

    coverage = len(matched) / len(keywords)
    return KeywordResult(
        keywords=keywords,
        matched=matched,
        missing=missing,
        coverage=float(coverage),
        method=used_method,
    )
