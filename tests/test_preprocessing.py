import io
import pytest
from PIL import Image
from preprocessing import load_image, _preprocess


def make_rgb(w=100, h=100):
    return Image.new("RGB", (w, h), color=(128, 128, 128))


def test_rgb_passes_through():
    result = _preprocess(make_rgb())
    assert result.mode == "RGB"


def test_rgba_converted_to_rgb():
    img = Image.new("RGBA", (100, 100), color=(255, 0, 0, 128))
    result = _preprocess(img)
    assert result.mode == "RGB"


def test_palette_mode_converted_to_rgb():
    img = Image.new("P", (100, 100))
    result = _preprocess(img)
    assert result.mode == "RGB"


def test_resize_large_image_longest_side():
    img = make_rgb(1000, 800)
    result = _preprocess(img)
    assert max(result.size) == 384


def test_aspect_ratio_preserved_on_resize():
    img = make_rgb(800, 400)
    result = _preprocess(img)
    w, h = result.size
    assert w == 384
    assert h == 192


def test_small_image_not_resized():
    img = make_rgb(200, 150)
    result = _preprocess(img)
    assert result.size == (200, 150)


def test_image_too_small_raises():
    img = make_rgb(20, 20)
    with pytest.raises(ValueError, match="too small"):
        _preprocess(img)


def test_unsupported_format_raises(tmp_path):
    p = tmp_path / "test.bmp"
    make_rgb().save(str(p))
    with pytest.raises(ValueError, match="Unsupported format"):
        load_image(p)


def test_load_from_file_path(tmp_path):
    p = tmp_path / "img.jpg"
    make_rgb().save(str(p))
    result = load_image(p)
    assert result.mode == "RGB"


def test_load_from_bytes():
    img = make_rgb()
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    result = load_image(buf.getvalue())
    assert result.mode == "RGB"


def test_load_from_pil_image():
    img = make_rgb()
    result = load_image(img)
    assert result.mode == "RGB"
    assert result is not img or result.size == img.size
