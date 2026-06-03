import os
from pathlib import Path

ROOT_DIR = Path(__file__).parent
MODELS_DIR = ROOT_DIR / "models"
OUTPUTS_DIR = ROOT_DIR / "outputs"
SAMPLE_IMAGES_DIR = ROOT_DIR / "sample_images"

MODEL_ID = "Salesforce/blip-image-captioning-base"
MODEL_CACHE_DIR = str(MODELS_DIR)

IMAGE_MAX_SIZE = 384
IMAGE_MIN_SIZE = 32
SUPPORTED_FORMATS = {".jpg", ".jpeg", ".png", ".webp"}

DEFAULT_CAPTION_COUNT = 5

BEAM_SEARCH_PARAMS = {"num_beams": 5, "max_new_tokens": 50}
DIVERSE_BEAM_PARAMS = {
    "num_beams": 6,
    "num_beam_groups": 3,
    "diversity_penalty": 0.8,
    "max_new_tokens": 50,
    "num_return_sequences": 6,
}
TOPK_SAMPLING_PARAMS = {"top_k": 50, "do_sample": True, "max_new_tokens": 50}
TOPP_SAMPLING_PARAMS = {"top_p": 0.9, "do_sample": True, "max_new_tokens": 50}
TEMPERATURE_PARAMS = {"temperature": 1.3, "do_sample": True, "max_new_tokens": 50}

JACCARD_THRESHOLD = 0.85
MAX_RETRY_COUNT = 3
RETRY_TEMP_INCREMENT = 0.2

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = "gemini-2.0-flash"

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
