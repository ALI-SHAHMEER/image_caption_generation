import logging
import config
from utils import CaptionResult

logger = logging.getLogger(__name__)

try:
    import google.generativeai as genai
except ImportError:
    genai = None  # type: ignore

_PROMPT = """\
You are a caption editor. Improve the grammar, naturalness, and fluency of each caption below.
Keep the original meaning. Return exactly one improved sentence per caption, numbered.

{captions}"""


def refine_captions(captions: list[CaptionResult]) -> list[CaptionResult]:
    if not config.GEMINI_API_KEY:
        logger.warning("GEMINI_API_KEY not set; skipping refinement.")
        return captions
    if genai is None:
        logger.warning("google-generativeai not installed; skipping refinement.")
        return captions
    try:
        return _call_gemini(captions)
    except Exception as e:
        logger.warning(f"Gemini refinement failed ({e}); returning original captions.")
        return captions


def _call_gemini(captions: list[CaptionResult]) -> list[CaptionResult]:
    genai.configure(api_key=config.GEMINI_API_KEY)
    model = genai.GenerativeModel(config.GEMINI_MODEL)
    numbered = "\n".join(f"{i + 1}. {c.text}" for i, c in enumerate(captions))
    response = model.generate_content(_PROMPT.format(captions=numbered))
    refined = _parse_response(response.text, len(captions))
    return [
        CaptionResult(
            text=cap.text,
            score=cap.score,
            strategy=cap.strategy,
            refined_text=r,
        )
        for cap, r in zip(captions, refined)
    ]


def _parse_response(text: str, expected_count: int) -> list[str | None]:
    lines = [ln.strip() for ln in text.strip().split("\n") if ln.strip()]
    parsed: list[str | None] = []
    for line in lines:
        if line and line[0].isdigit() and len(line) > 2 and line[1] == ".":
            parsed.append(line[2:].strip())
        elif line and line[0].isdigit() and len(line) > 3 and line[2] == ".":
            parsed.append(line[3:].strip())
        else:
            parsed.append(line)
    while len(parsed) < expected_count:
        parsed.append(None)
    return parsed[:expected_count]
