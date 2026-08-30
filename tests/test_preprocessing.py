from src.preprocessing import bert_preprocess, clean, tfidf_preprocess, tokenize


def test_clean_lowercases_and_strips_punct():
    assert clean("Hello, World!") == "hello world"


def test_clean_collapses_whitespace():
    assert clean("a   b\t\nc") == "a b c"


def test_clean_handles_empty():
    assert clean("") == ""
    assert clean(None) == ""  # type: ignore[arg-type]


def test_tokenize_removes_stopwords_by_default():
    tokens = tokenize("The quick brown fox jumps over the lazy dog")
    assert "the" not in tokens
    assert "quick" in tokens
    assert "fox" in tokens


def test_tokenize_keeps_stopwords_when_disabled():
    tokens = tokenize("The cat", remove_stopwords=False)
    assert "the" in tokens


def test_tfidf_preprocess_returns_string():
    out = tfidf_preprocess("The cats are running quickly!")
    assert isinstance(out, str)
    assert "the" not in out.split()


def test_bert_preprocess_keeps_stopwords_and_case_words():
    out = bert_preprocess("The cat is on the mat.")
    assert "the" in out.lower()
    assert "cat" in out
