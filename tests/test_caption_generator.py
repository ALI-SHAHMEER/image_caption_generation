import pytest
from PIL import Image
from caption_generator import CaptionGenerator


@pytest.fixture(scope="module")
def generator():
    return CaptionGenerator()


@pytest.fixture
def blue_image():
    return Image.new("RGB", (224, 224), color=(100, 149, 237))


def test_generate_returns_requested_count(generator, blue_image):
    results = generator.generate(blue_image, n=5)
    assert len(results) == 5


def test_captions_are_non_empty_strings(generator, blue_image):
    results = generator.generate(blue_image, n=5)
    for r in results:
        assert isinstance(r.text, str)
        assert len(r.text.strip()) > 0


def test_captions_have_strategy_field(generator, blue_image):
    results = generator.generate(blue_image, n=5)
    valid_strategies = {
        "beam_search", "diverse_beam", "topk_sampling", "topp_sampling", "temperature_sampling"
    }
    for r in results:
        assert r.strategy in valid_strategies


def test_captions_are_unique(generator, blue_image):
    results = generator.generate(blue_image, n=5)
    texts = [r.text.lower().strip() for r in results]
    assert len(set(texts)) == len(texts)


def test_generate_from_file_path(generator):
    from pathlib import Path
    path = Path("sample_images/test_cornflower.jpg")
    results = generator.generate(path, n=5)
    assert len(results) == 5


def test_generate_respects_enabled_strategies(generator, blue_image):
    # beam + diverse_beam only — topk/topp/temperature must not appear
    results = generator.generate(
        blue_image, n=5, enabled_strategies=["beam", "diverse_beam"]
    )
    allowed = {"beam_search", "diverse_beam"}
    for r in results:
        assert r.strategy in allowed
