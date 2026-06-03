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


# --- export_captions ---

from pathlib import Path
from utils import export_captions
import json
import csv as csv_mod


def test_export_txt(tmp_path):
    caps = [cap("a cat", 0.9), cap("a dog", 0.8)]
    path = export_captions(caps, "txt", tmp_path)
    content = path.read_text()
    assert "Caption 1: a cat" in content
    assert "Caption 2: a dog" in content


def test_export_txt_uses_refined_text_when_present(tmp_path):
    caps = [CaptionResult(text="a cat", score=0.9, strategy="beam", refined_text="A cat rests.")]
    path = export_captions(caps, "txt", tmp_path)
    assert "A cat rests." in path.read_text()


def test_export_csv_has_correct_columns(tmp_path):
    caps = [cap("a cat", 0.9), cap("a dog", 0.8)]
    path = export_captions(caps, "csv", tmp_path)
    with open(path) as f:
        reader = csv_mod.DictReader(f)
        rows = list(reader)
    assert rows[0]["text"] == "a cat"
    assert rows[1]["text"] == "a dog"
    assert "strategy" in rows[0]
    assert "score" in rows[0]


def test_export_json_structure(tmp_path):
    caps = [cap("a cat", 0.9)]
    path = export_captions(caps, "json", tmp_path)
    data = json.loads(path.read_text())
    assert data[0]["text"] == "a cat"
    assert data[0]["score"] == 0.9
    assert data[0]["strategy"] == "beam"


def test_export_invalid_format_raises(tmp_path):
    with pytest.raises(ValueError, match="Unknown export format"):
        export_captions([cap("a")], "xml", tmp_path)


def test_export_creates_output_dir(tmp_path):
    subdir = tmp_path / "new_dir"
    export_captions([cap("a")], "txt", subdir)
    assert subdir.exists()


from utils import compute_metrics


def test_compute_metrics_returns_all_four_keys():
    scores = compute_metrics(["a cat sits on a mat"], "a cat sits on a mat")
    assert set(scores.keys()) == {"bleu4", "rouge_l", "meteor", "cider"}


def test_compute_metrics_perfect_match_is_high():
    scores = compute_metrics(["a cat sits on a mat"], "a cat sits on a mat")
    assert scores["bleu4"] > 0.5
    assert scores["rouge_l"] > 0.5
    assert scores["meteor"] > 0.5
    assert scores["cider"] > 0.5


def test_compute_metrics_no_overlap_is_low():
    scores = compute_metrics(["xyz foo bar"], "cat dog bird fish")
    assert scores["bleu4"] < 0.3
    assert scores["rouge_l"] < 0.3


def test_compute_metrics_empty_hypotheses():
    scores = compute_metrics([], "a cat")
    assert all(v == 0.0 for v in scores.values())


def test_compute_metrics_multiple_hypotheses():
    hyps = ["a cat on a mat", "a dog in the park"]
    scores = compute_metrics(hyps, "a cat on a mat")
    assert all(isinstance(v, float) for v in scores.values())
