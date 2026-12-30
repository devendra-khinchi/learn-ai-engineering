import numpy as np
import pytest

from ai_engineering.embedding import core
from ai_engineering.embedding.core import SemanticSearch, load_texts
from ai_engineering.errors import AppError

# Every text is a tiny 3-number vector, so we can predict the results by hand.
VECTORS = {
    "cat": [1, 0, 0],
    "dog": [0.9, 0.1, 0],
    "pasta": [0, 1, 0],
    "rain": [0, 0, 1],
    "pet": [1, 0.2, 0],  # closest to dog, then cat, then a little to pasta
}
TEXTS = ["cat", "dog", "pasta", "rain"]


class FakeModel:
    def __init__(self):
        self.calls = []

    def encode(self, texts):
        self.calls.append(texts)
        if isinstance(texts, str):
            return np.array(VECTORS[texts], dtype=np.float32)
        return np.array([VECTORS[t] for t in texts], dtype=np.float32)


def make_search(texts=TEXTS):
    return SemanticSearch(texts, model=FakeModel())


# ------------- searching -------------


def test_result_are_best_first():
    results = make_search().search("pet", top_k=2)

    assert [r.text for r in results] == ["dog", "cat"]
    assert results[0].score == pytest.approx(0.996, abs=0.001)
    assert results[0].score > results[1].score


@pytest.mark.parametrize("top_k, expected", [(1, 1), (3, 3), (10, 4)])
def test_top_k_is_respected(top_k, expected):
    # 10 is more than the 4 texts we have: we get all 4, not an error
    assert len(make_search().search("pet", top_k=top_k)) == expected


def test_min_score_filters_weak_matches():
    results = make_search().search("pet", top_k=4, min_score=0.5)
    # pasta (0.2) is dropped
    assert [r.text for r in results] == ["dog", "cat"]


def test_no_good_match_returns_empty_list():
    assert make_search().search("pet", min_score=0.999) == []


# ---------------- bad input -------------


def test_no_texts_raises():
    with pytest.raises(AppError):
        SemanticSearch([])


@pytest.mark.parametrize("query", ["", "  "])
def test_empty_query_raises(query):
    with pytest.raises(AppError):
        make_search().search(query)


def test_model_failure_becomes_friendly_error():
    class BrokenModel:
        def encode(self, texts):
            raise RuntimeError("out of memory")

    search = SemanticSearch(TEXTS, model=BrokenModel())
    with pytest.raises(AppError):
        search.search("pet")


# --------------- laziness -------------


def test_texts_are_embedded_only_once():
    model = FakeModel()
    search = SemanticSearch(TEXTS, model=model)

    search.search("pet")
    search.search("cat")

    corpus_calls = [c for c in model.calls if isinstance(c, list)]
    assert len(corpus_calls) == 1  # the list of texts: once
    assert len(model.calls) == 3  # + one call for each of the 2 queries


def test_model_is_loaded_lazily_and_only_once(monkeypatch):
    loads = []

    def fake_load(name):
        loads.append(name)
        return FakeModel()

    monkeypatch.setattr(core, "SentenceTransformer", fake_load)

    search = SemanticSearch(TEXTS)
    assert loads == []  # creating the object loads nothing

    search.search("pet")
    search.search("pet")
    assert len(loads) == 1


# -------------- loading the file --------------


def test_load_texts_skips_blank_lines_and_comments(tmp_path):
    file = tmp_path / "texts.txt"
    file.write_text(
        "# a comment\n\n  first  \nsecond\n   \n# another\n", encoding="utf-8"
    )

    assert load_texts(file) == ["first", "second"]


def test_load_texts_missing_file_raises(tmp_path):
    with pytest.raises(AppError):
        load_texts(tmp_path / "nope.txt")
