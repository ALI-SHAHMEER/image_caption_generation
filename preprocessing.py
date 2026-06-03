import io
import logging
from pathlib import Path
from PIL import Image
import config

logger = logging.getLogger(__name__)


def load_image(source) -> Image.Image:
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.suffix.lower() not in config.SUPPORTED_FORMATS:
            raise ValueError(
                f"Unsupported format '{path.suffix}'. Use JPG, PNG, or WEBP."
            )
        img = Image.open(path)
    elif isinstance(source, bytes):
        img = Image.open(io.BytesIO(source))
    elif isinstance(source, Image.Image):
        img = source
    else:
        raise ValueError(f"Unsupported source type: {type(source)}")

    return _preprocess(img)


def _preprocess(img: Image.Image) -> Image.Image:
    if img.mode in ("RGBA", "P", "LA"):
        img = img.convert("RGB")
    elif img.mode != "RGB":
        img = img.convert("RGB")

    w, h = img.size
    if w < config.IMAGE_MIN_SIZE or h < config.IMAGE_MIN_SIZE:
        raise ValueError(
            f"Image too small ({w}x{h} px). "
            f"Minimum size is {config.IMAGE_MIN_SIZE}x{config.IMAGE_MIN_SIZE} px."
        )

    if max(w, h) > config.IMAGE_MAX_SIZE:
        scale = config.IMAGE_MAX_SIZE / max(w, h)
        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))
        img = img.resize((new_w, new_h), Image.LANCZOS)
        logger.debug(f"Resized from {w}x{h} to {new_w}x{new_h}")

    return img
