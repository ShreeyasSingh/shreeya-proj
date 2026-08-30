"""Text preprocessing for the ASAG pipeline.

TF-IDF benefits from aggressive cleanup (lowercase, punctuation removal,
stopword removal). SBERT does its own subword tokenization and *loses*
information when stopwords are stripped, so it gets only `clean()`.
"""

from __future__ import annotations

import re
import string
from functools import lru_cache

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize


_PUNCT_RE = re.compile(f"[{re.escape(string.punctuation)}]")
_WS_RE = re.compile(r"\s+")


def _ensure_nltk() -> None:
    for resource, path in [
        ("punkt", "tokenizers/punkt"),
        ("punkt_tab", "tokenizers/punkt_tab"),
        ("stopwords", "corpora/stopwords"),
    ]:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(resource, quiet=True)


@lru_cache(maxsize=1)
def _stopword_set() -> frozenset[str]:
    _ensure_nltk()
    return frozenset(stopwords.words("english"))


def clean(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace."""
    if not text:
        return ""
    text = text.lower()
    text = _PUNCT_RE.sub(" ", text)
    text = _WS_RE.sub(" ", text).strip()
    return text


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    """Clean + word-tokenize. Used by the TF-IDF branch."""
    _ensure_nltk()
    tokens = word_tokenize(clean(text))
    if remove_stopwords:
        sw = _stopword_set()
        tokens = [t for t in tokens if t not in sw]
    return tokens


def tfidf_preprocess(text: str) -> str:
    """Single-string preprocessor compatible with TfidfVectorizer."""
    return " ".join(tokenize(text, remove_stopwords=True))


def bert_preprocess(text: str) -> str:
    """Light cleanup for SBERT — keep stopwords, keep word order."""
    if not text:
        return ""
    return _WS_RE.sub(" ", text).strip()
