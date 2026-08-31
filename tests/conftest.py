"""Shared pytest fixtures + sys.path setup for the test suite."""

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


@pytest.fixture(scope="session")
def bert_scorer():
    """One BertScorer per test session — model load is the slow part."""
    from src.bert_model import BertScorer
    return BertScorer()


@pytest.fixture(scope="session")
def nli_scorer():
    """One NliScorer per session — the cross-encoder load is the slow part."""
    from src.entailment import NliScorer
    return NliScorer()


@pytest.fixture(scope="session")
def bert_grader(bert_scorer, nli_scorer):
    from src.grader import BertGrader
    return BertGrader(bert=bert_scorer, nli=nli_scorer)


@pytest.fixture(scope="session")
def similarity_only_grader(bert_scorer):
    """Grader with the cross-encoder disabled, i.e. the offline fallback."""
    from src.grader import BertGrader
    return BertGrader(bert=bert_scorer, use_nli=False)
