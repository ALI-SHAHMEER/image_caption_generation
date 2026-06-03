import pytest
from unittest.mock import patch, MagicMock
from utils import CaptionResult
import refinement


def make_caps():
    return [
        CaptionResult(text="a cat sit on mat", score=0.9, strategy="beam_search"),
        CaptionResult(text="dog run park fast", score=0.8, strategy="diverse_beam"),
    ]


def test_no_api_key_returns_captions_unchanged():
    with patch.object(refinement.config, "GEMINI_API_KEY", ""):
        caps = make_caps()
        result = refinement.refine_captions(caps)
    assert result[0].refined_text is None
    assert result[1].refined_text is None
    assert result[0].text == "a cat sit on mat"


def test_with_api_key_sets_refined_text():
    mock_resp = MagicMock()
    mock_resp.text = "1. A cat sits on a mat.\n2. A dog runs quickly in the park."

    with patch.object(refinement.config, "GEMINI_API_KEY", "fake-key"), \
         patch.object(refinement, "genai") as mock_genai:
        mock_model = MagicMock()
        mock_genai.GenerativeModel.return_value = mock_model
        mock_model.generate_content.return_value = mock_resp

        result = refinement.refine_captions(make_caps())

    assert result[0].refined_text == "A cat sits on a mat."
    assert result[1].refined_text == "A dog runs quickly in the park."


def test_api_error_returns_original_captions():
    with patch.object(refinement.config, "GEMINI_API_KEY", "fake-key"), \
         patch.object(refinement, "genai") as mock_genai:
        mock_model = MagicMock()
        mock_genai.GenerativeModel.return_value = mock_model
        mock_model.generate_content.side_effect = Exception("timeout")

        result = refinement.refine_captions(make_caps())

    assert result[0].refined_text is None
    assert result[0].text == "a cat sit on mat"


def test_original_text_preserved_alongside_refined():
    mock_resp = MagicMock()
    mock_resp.text = "1. A cat sits on a mat.\n2. A dog runs in the park."

    with patch.object(refinement.config, "GEMINI_API_KEY", "fake-key"), \
         patch.object(refinement, "genai") as mock_genai:
        mock_model = MagicMock()
        mock_genai.GenerativeModel.return_value = mock_model
        mock_model.generate_content.return_value = mock_resp

        result = refinement.refine_captions(make_caps())

    assert result[0].text == "a cat sit on mat"
    assert result[0].refined_text == "A cat sits on a mat."


def test_parse_response_strips_numbering():
    parsed = refinement._parse_response("1. Hello world.\n2. Goodbye world.", 2)
    assert parsed[0] == "Hello world."
    assert parsed[1] == "Goodbye world."


def test_parse_response_pads_when_too_short():
    parsed = refinement._parse_response("1. Only one line.", 3)
    assert parsed[0] == "Only one line."
    assert parsed[1] is None
    assert parsed[2] is None
