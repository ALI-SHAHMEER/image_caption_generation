import pytest
from utils import CaptionResult, deduplicate, rank_captions, _jaccard


def cap(text, score=0.5, strategy="beam"):
    return CaptionResult(text=text, score=score, strategy=strategy)


# --- _jaccard ---

def test_jaccard_identical_strings():
    assert _jaccard("a cat", "a cat") == 1.0


def test_jaccard_no_overlap():
    assert _jaccard("a cat", "big dog") == 0.0


def test_jaccard_partial_overlap():
    j = _jaccard("a cat sat", "a cat ran")
    assert 0.0 < j < 1.0


def test_jaccard_empty_strings():
    assert _jaccard("", "") == 1.0


# --- deduplicate ---

def test_deduplicate_removes_exact_match():
    caps = [cap("a cat"), cap("a cat"), cap("a dog")]
    result = deduplicate(caps)
    assert len(result) == 2
    assert result[0].text == "a cat"
    assert result[1].text == "a dog"


def test_deduplicate_case_insensitive():
    caps = [cap("A Cat"), cap("a cat")]
    result = deduplicate(caps)
    assert len(result) == 1


def test_deduplicate_removes_near_duplicate():
    caps = [
        cap("a cat sitting on a mat"),
        cap("a cat sitting on a mat pad"),
        cap("a dog running in the park"),
    ]
    result = deduplicate(caps, threshold=0.7)
    assert len(result) == 2
    assert result[-1].text == "a dog running in the park"


def test_deduplicate_keeps_distinct_captions():
    caps = [cap("a cat"), cap("a dog"), cap("a bird")]
    result = deduplicate(caps)
    assert len(result) == 3


def test_deduplicate_preserves_order():
    caps = [cap("first"), cap("second"), cap("third")]
    result = deduplicate(caps)
    assert [c.text for c in result] == ["first", "second", "third"]


# --- rank_captions ---

def test_rank_captions_descending():
    caps = [cap("a", 0.3), cap("b", 0.9), cap("c", 0.1)]
    ranked = rank_captions(caps)
    assert ranked[0].score == 0.9
    assert ranked[1].score == 0.3
    assert ranked[2].score == 0.1


def test_rank_single_caption():
    caps = [cap("a", 0.5)]
    assert rank_captions(caps) == caps


def test_rank_empty_list():
    assert rank_captions([]) == []
