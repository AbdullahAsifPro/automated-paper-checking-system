"""Text preprocessing, validation, and score scaling utilities.

Preserves computer-science terminology and symbols (e.g., C++, C#, O(n log n),
!=, ->) while normalizing text cleanly for keyword matching and keeping the
original text intact for frozen Sentence-BERT encoding.
"""

from __future__ import annotations

import html
import re
from typing import List, Tuple

# Compact, self-contained English stopword list tailored for CS short answers.
# Avoids requiring an external NLTK corpus download at runtime.
STOPWORDS = frozenset(
    {
        "a", "about", "above", "after", "again", "against", "all", "am", "an",
        "and", "any", "are", "aren't", "as", "at", "be", "because", "been",
        "before", "being", "below", "between", "both", "but", "by", "can",
        "can't", "cannot", "could", "couldn't", "did", "didn't", "do", "does",
        "doesn't", "doing", "don't", "down", "during", "each", "few", "for",
        "from", "further", "had", "hadn't", "has", "hasn't", "have", "haven't",
        "having", "he", "he'd", "he'll", "he's", "her", "here", "here's",
        "hers", "herself", "him", "himself", "his", "how", "how's", "i", "i'd",
        "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't", "it", "it's",
        "its", "itself", "just", "let's", "me", "more", "most", "mustn't", "my",
        "myself", "no", "nor", "not", "of", "off", "on", "once", "only", "or",
        "other", "ought", "our", "ours", "ourselves", "out", "over", "own",
        "same", "shan't", "she", "she'd", "she'll", "she's", "should",
        "shouldn't", "so", "some", "such", "than", "that", "that's", "the",
        "their", "theirs", "them", "themselves", "then", "there", "there's",
        "these", "they", "they'd", "they'll", "they're", "they've", "this",
        "those", "through", "to", "too", "under", "until", "up", "very", "was",
        "wasn't", "we", "we'd", "we'll", "we're", "we've", "were", "weren't",
        "what", "what's", "when", "when's", "where", "where's", "which",
        "while", "who", "who's", "whom", "why", "why's", "with", "won't",
        "would", "wouldn't", "you", "you'd", "you'll", "you're", "you've",
        "your", "yours", "yourself", "yourselves", "also", "may", "might",
        "must", "shall", "will", "etc", "e.g", "i.e", "one", "two", "using",
        "used", "use", "uses", "make", "makes", "made", "give", "given",
        "gives", "get", "gets", "got", "way", "like", "well", "many", "much",
        "within", "without", "however", "therefore", "thus", "another",
        "called", "means", "meaning", "refer", "refers", "thing", "things",
        "type", "types", "kind", "part", "parts", "case", "cases", "example",
    }
)

# Token pattern that keeps CS technical terms such as c++, c#, o(n),
# hyphenated concepts (b-tree, breadth-first), and snake_case identifiers.
_CS_TOKEN_RE = re.compile(
    r"(?:o\([a-z0-9\s\^*+\-/\.]+\)"  # Big-O expressions like O(n log n)
    r"|[a-z]+\+\+"                   # C++
    r"|[a-z]+#"                      # C#, F#
    r"|[a-z0-9]+(?:[-_][a-z0-9]+)+"  # hyphenated/snake_case terms
    r"|[a-z0-9]+)",                  # standard alphanumeric words/acronyms
    flags=re.IGNORECASE,
)

# Important short CS tokens (length < 3) that should not be filtered out.
IMPORTANT_SHORT_TERMS = frozenset(
    {
        "ai", "bi", "db", "gc", "id", "io", "ip", "ml", "nl", "nn", "os", "ui",
        "ux", "vm", "c#", "f#", "c", "r", "2d", "3d", "n",
    }
)

_MULTISPACE_RE = re.compile(r"\s+")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def clean_text_for_sbert(text: object) -> str:
    """Lightly clean text while keeping original casing, punctuation, and CS symbols.

    Designed for pre-trained Sentence-BERT (all-mpnet-base-v2), which benefits
    from natural sentence structure rather than aggressive stopword stripping.
    """
    if text is None:
        return ""
    value = str(text)
    if value.lower() == "nan":
        return ""
    value = html.unescape(value)
    # Replace non-breaking spaces and literal escaped newlines/tabs
    value = value.replace("\xa0", " ").replace("<br>", " ").replace("<br/>", " ")
    value = _CONTROL_RE.sub(" ", value)
    value = _MULTISPACE_RE.sub(" ", value).strip()
    return value


def tokenize_for_keywords(text: object) -> List[str]:
    """Tokenize text into normalized tokens while retaining CS terminology."""
    cleaned = clean_text_for_sbert(text).lower()
    if not cleaned:
        return []
    tokens = _CS_TOKEN_RE.findall(cleaned)
    # Collapse internal spaces in Big-O tokens like "o(n log n)" -> "o(nlogn)"
    normalized: List[str] = []
    for tok in tokens:
        if tok.startswith("o(") and tok.endswith(")"):
            normalized.append(re.sub(r"\s+", "", tok))
        else:
            normalized.append(tok)
    return normalized


def light_stem(token: str) -> str:
    """Apply conservative, rule-based suffix stripping for English/CS terms.

    Handles common plural and verb inflections without corrupting short tokens
    or CS symbols like 'c++', 'o(n)', 'dfs', 'bfs', 'os', or 'bus'.
    """
    if len(token) <= 3 or any(ch in token for ch in "+#()"):
        return token
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("es") and len(token) > 4 and (
        token[:-2].endswith(("s", "x", "z", "ch", "sh"))
    ):
        return token[:-2]
    if token.endswith("ing") and len(token) > 5:
        stem = token[:-3]
        if len(stem) >= 2 and stem[-1] == stem[-2]:
            stem = stem[:-1]
        return stem
    if token.endswith("ed") and len(token) > 4:
        stem = token[:-2]
        if len(stem) >= 2 and stem[-1] == stem[-2]:
            stem = stem[:-1]
        return stem
    if token.endswith("s") and not token.endswith(("ss", "us", "is")) and len(token) > 3:
        return token[:-1]
    return token


def normalize_for_keywords(text: object) -> str:
    """Produce a normalized space-joined content-token string for keyword checks."""
    tokens = tokenize_for_keywords(text)
    filtered = [
        tok for tok in tokens
        if tok not in STOPWORDS and (len(tok) >= 3 or tok in IMPORTANT_SHORT_TERMS)
    ]
    return " ".join(filtered)


def clamp01(value: float) -> float:
    """Clamp a floating-point value to the inclusive range [0.0, 1.0]."""
    return max(0.0, min(1.0, float(value)))


def scale_score(normalized_score: float, max_marks: float, decimals: int = 2) -> float:
    """Scale a normalized [0, 1] score to the instructor's maximum marks."""
    return round(clamp01(normalized_score) * float(max_marks), decimals)


def validate_inputs(
    question: str,
    reference_answer: str,
    student_answer: str,
    max_marks: float,
) -> Tuple[bool, List[str]]:
    """Validate single-answer grading inputs from the Streamlit interface."""
    errors: List[str] = []
    if not clean_text_for_sbert(question):
        errors.append("Question cannot be empty.")
    if not clean_text_for_sbert(reference_answer):
        errors.append("Reference answer cannot be empty.")
    if not clean_text_for_sbert(student_answer):
        errors.append("Student answer cannot be empty.")
    try:
        marks_val = float(max_marks)
        if marks_val <= 0:
            errors.append("Maximum marks must be greater than 0.")
    except (TypeError, ValueError):
        errors.append("Maximum marks must be a valid positive number.")
    return (len(errors) == 0, errors)
