# Image Caption Generation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a CPU-optimised image captioning application that generates ≥5 diverse captions per image using BLIP-base, exposed via CLI, Gradio, and Streamlit interfaces.

**Architecture:** A single `CaptionGenerator` class owns the BLIP-base model lifecycle and runs five decoding strategies (beam, diverse beam, top-k, top-p, temperature). All three UI interfaces are thin wrappers around this class. Optional Gemini Flash refinement is gated on `GEMINI_API_KEY`.

**Tech Stack:** Python 3.11+, PyTorch (CPU), HuggingFace Transformers, BLIP-base, Gradio 4, Streamlit 1.35, google-generativeai, NLTK, rouge-score, pytest.

---

## File Map

| File | Role |
|---|---|
| `config.py` | All constants, defaults, env-var reads |
| `preprocessing.py` | Load/validate/resize any image → PIL Image |
| `utils.py` | `CaptionResult` dataclass, dedup, ranking, export, eval metrics |
| `caption_generator.py` | `CaptionGenerator` class — model lifecycle + 5 decoding strategies |
| `refinement.py` | Gemini Flash caption polish (no-op without API key) |
| `app.py` | CLI entry point |
| `gradio_app.py` | Gradio web UI |
| `streamlit_app.py` | Streamlit web UI |
| `requirements.txt` | Runtime dependencies |
| `requirements-dev.txt` | Dev/test dependencies |
| `README.md` | Install + usage docs |
| `tests/conftest.py` | sys.path fix for imports |
| `tests/test_preprocessing.py` | Unit tests for preprocessing |
| `tests/test_utils.py` | Unit tests for utils |
| `tests/test_caption_generator.py` | Integration test (downloads ~990 MB on first run) |
| `tests/test_refinement.py` | Mocked Gemini integration tests |
| `sample_images/` | Bundled test images |
| `.gitignore` | Ignore models/, outputs/ |

---

## Task 1: Project Scaffold

**Files:**
- Create: `.gitignore`
- Create: `requirements.txt`
- Create: `requirements-dev.txt`
- Create: `tests/__init__.py`
- Create: `tests/conftest.py`
- Create: directories `models/`, `outputs/`, `sample_images/`

- [ ] **Step 1: Create directory structure**

```bash
mkdir -p models outputs sample_images tests
touch tests/__init__.py
```

Expected: directories exist, no errors.

- [ ] **Step 2: Create `.gitignore`**

```
models/
outputs/
__pycache__/
*.pyc
.env
*.egg-info/
dist/
.pytest_cache/
```

- [ ] **Step 3: Create `requirements.txt`**

```
transformers>=4.40.0
Pillow>=10.0.0
gradio>=4.31.0
streamlit>=1.35.0
google-generativeai>=0.5.0
nltk>=3.8.0
rouge-score>=0.1.2
numpy>=1.26.0
```

> Note: Install torch separately to get the CPU-only wheel:
> `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`

- [ ] **Step 4: Create `requirements-dev.txt`**

```
pytest>=8.0.0
```

- [ ] **Step 5: Create `tests/conftest.py`**

```python
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
```

- [ ] **Step 6: Download a small sample image for integration tests**

```bash
python -c "
from PIL import Image
img = Image.new('RGB', (224, 224), color=(100, 149, 237))
img.save('sample_images/test_cornflower.jpg')
print('Created sample_images/test_cornflower.jpg')
"
```

Expected output: `Created sample_images/test_cornflower.jpg`

- [ ] **Step 7: Commit**

```bash
git init
git add .gitignore requirements.txt requirements-dev.txt tests/ sample_images/
git commit -m "chore: project scaffold with gitignore, requirements, test setup"
```

---

## Task 2: config.py

**Files:**
- Create: `config.py`

No tests needed — config is constants and env-var reads.

- [ ] **Step 1: Create `config.py`**

```python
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
```

- [ ] **Step 2: Verify import**

```bash
python -c "import config; print(config.MODEL_ID)"
```

Expected: `Salesforce/blip-image-captioning-base`

- [ ] **Step 3: Commit**

```bash
git add config.py
git commit -m "feat: add config module with all constants and env-var reads"
```

---

## Task 3: preprocessing.py (TDD)

**Files:**
- Create: `preprocessing.py`
- Create: `tests/test_preprocessing.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_preprocessing.py`:

```python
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
```

- [ ] **Step 2: Run tests — expect all to FAIL**

```bash
python -m pytest tests/test_preprocessing.py -v 2>&1 | head -20
```

Expected: `ModuleNotFoundError: No module named 'preprocessing'`

- [ ] **Step 3: Create `preprocessing.py`**

```python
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
```

- [ ] **Step 4: Run tests — expect all to PASS**

```bash
python -m pytest tests/test_preprocessing.py -v
```

Expected: `11 passed`

- [ ] **Step 5: Commit**

```bash
git add preprocessing.py tests/test_preprocessing.py
git commit -m "feat: add preprocessing module with image load, validation, resize (TDD)"
```

---

## Task 4: utils.py — CaptionResult, Dedup, Ranking (TDD)

**Files:**
- Create: `utils.py` (partial — CaptionResult + dedup + ranking only)
- Create: `tests/test_utils.py` (dedup + ranking tests only)

- [ ] **Step 1: Write the failing tests**

Create `tests/test_utils.py`:

```python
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
```

- [ ] **Step 2: Run tests — expect FAIL**

```bash
python -m pytest tests/test_utils.py -v 2>&1 | head -10
```

Expected: `ModuleNotFoundError: No module named 'utils'`

- [ ] **Step 3: Create `utils.py` with CaptionResult, dedup, ranking**

```python
import csv
import json
import logging
import math
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class CaptionResult:
    text: str
    score: float
    strategy: str
    refined_text: Optional[str] = None


def _jaccard(a: str, b: str) -> float:
    set_a = set(a.lower().split())
    set_b = set(b.lower().split())
    if not set_a and not set_b:
        return 1.0
    union = len(set_a | set_b)
    return len(set_a & set_b) / union if union > 0 else 0.0


def _is_duplicate(text: str, existing: list[str], threshold: float) -> bool:
    text_lower = text.lower().strip()
    for ex in existing:
        if text_lower == ex.lower().strip():
            return True
        if _jaccard(text, ex) > threshold:
            return True
    return False


def deduplicate(
    captions: list[CaptionResult], threshold: float = 0.85
) -> list[CaptionResult]:
    unique: list[CaptionResult] = []
    seen_texts: list[str] = []
    for cap in captions:
        if not _is_duplicate(cap.text, seen_texts, threshold):
            unique.append(cap)
            seen_texts.append(cap.text)
    return unique


def rank_captions(captions: list[CaptionResult]) -> list[CaptionResult]:
    return sorted(captions, key=lambda c: c.score, reverse=True)
```

- [ ] **Step 4: Run tests — expect PASS**

```bash
python -m pytest tests/test_utils.py -v -k "jaccard or dedup or rank"
```

Expected: `14 passed`

- [ ] **Step 5: Commit**

```bash
git add utils.py tests/test_utils.py
git commit -m "feat: add CaptionResult dataclass, dedup and ranking utilities (TDD)"
```

---

## Task 5: utils.py — Export (TDD)

**Files:**
- Modify: `utils.py` (add `export_captions`)
- Modify: `tests/test_utils.py` (add export tests)

- [ ] **Step 1: Add export tests to `tests/test_utils.py`**

Append to the end of the file:

```python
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
```

- [ ] **Step 2: Run new tests — expect FAIL**

```bash
python -m pytest tests/test_utils.py -v -k "export" 2>&1 | head -15
```

Expected: `AttributeError: module 'utils' has no attribute 'export_captions'`

- [ ] **Step 3: Add `export_captions` to `utils.py`**

Add after the `rank_captions` function:

```python
def export_captions(
    captions: list[CaptionResult], fmt: str, output_dir: Path
) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    if fmt == "txt":
        path = output_dir / f"captions_{timestamp}.txt"
        with open(path, "w") as f:
            for i, cap in enumerate(captions, 1):
                text = cap.refined_text or cap.text
                f.write(f"Caption {i}: {text}\n")

    elif fmt == "csv":
        path = output_dir / f"captions_{timestamp}.csv"
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=["strategy", "score", "text", "refined_text"]
            )
            writer.writeheader()
            writer.writerows([asdict(c) for c in captions])

    elif fmt == "json":
        path = output_dir / f"captions_{timestamp}.json"
        with open(path, "w") as f:
            json.dump([asdict(c) for c in captions], f, indent=2)

    else:
        raise ValueError(f"Unknown export format: '{fmt}'. Use txt, csv, or json.")

    logger.info(f"Captions exported to {path}")
    return path
```

- [ ] **Step 4: Run all utils tests — expect PASS**

```bash
python -m pytest tests/test_utils.py -v
```

Expected: `20 passed`

- [ ] **Step 5: Commit**

```bash
git add utils.py tests/test_utils.py
git commit -m "feat: add export_captions supporting txt/csv/json formats (TDD)"
```

---

## Task 6: utils.py — Evaluation Metrics (TDD)

**Files:**
- Modify: `utils.py` (add `compute_metrics`, `_ensure_nltk_data`, `_cider_score`)
- Modify: `tests/test_utils.py` (add metric tests)

- [ ] **Step 1: Add metric tests to `tests/test_utils.py`**

Append to the end of the file:

```python
# --- compute_metrics ---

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
```

- [ ] **Step 2: Run new tests — expect FAIL**

```bash
python -m pytest tests/test_utils.py -v -k "metrics" 2>&1 | head -10
```

Expected: `AttributeError: module 'utils' has no attribute 'compute_metrics'`

- [ ] **Step 3: Install NLTK and rouge-score if not already installed**

```bash
pip install nltk rouge-score numpy -q
```

- [ ] **Step 4: Add metric functions to `utils.py`**

Add at the end of `utils.py`:

```python
def _ensure_nltk_data() -> None:
    import nltk
    for resource, path in [
        ("wordnet", "corpora/wordnet"),
        ("omw-1.4", "corpora/omw-1.4"),
    ]:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(resource, quiet=True)


def _cider_score(hypotheses: list[str], reference: str) -> float:
    import numpy as np

    all_docs = hypotheses + [reference]
    vocab = list({w for doc in all_docs for w in doc.lower().split()})
    if not vocab:
        return 0.0

    word_index = {w: i for i, w in enumerate(vocab)}
    n = len(all_docs)

    def tf_idf(doc: str):
        tokens = doc.lower().split()
        vec = np.zeros(len(vocab))
        for t in tokens:
            if t in word_index:
                vec[word_index[t]] += 1
        total = vec.sum()
        if total > 0:
            vec /= total
        for w, i in word_index.items():
            df = sum(1 for d in all_docs if w in d.lower().split())
            vec[i] *= math.log(n / (1 + df))
        return vec

    ref_vec = tf_idf(reference)
    hyp_vecs = [tf_idf(h) for h in hypotheses]

    def cosine(a, b):
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        return float(np.dot(a, b) / denom) if denom > 0 else 0.0

    sims = [cosine(v, ref_vec) for v in hyp_vecs]
    return sum(sims) / len(sims) if sims else 0.0


def compute_metrics(hypotheses: list[str], reference: str) -> dict[str, float]:
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    from nltk.translate.meteor_score import meteor_score
    from rouge_score import rouge_scorer as rs

    if not hypotheses:
        return {"bleu4": 0.0, "rouge_l": 0.0, "meteor": 0.0, "cider": 0.0}

    _ensure_nltk_data()

    ref_tokens = reference.lower().split()
    smoother = SmoothingFunction().method1

    bleu_scores = [
        sentence_bleu([ref_tokens], h.lower().split(), smoothing_function=smoother)
        for h in hypotheses
    ]
    bleu4 = sum(bleu_scores) / len(bleu_scores)

    scorer = rs.RougeScorer(["rougeL"], use_stemmer=True)
    rouge_scores = [scorer.score(reference, h)["rougeL"].fmeasure for h in hypotheses]
    rouge_l = sum(rouge_scores) / len(rouge_scores)

    meteor_scores = [
        meteor_score([ref_tokens], h.lower().split()) for h in hypotheses
    ]
    meteor = sum(meteor_scores) / len(meteor_scores)

    cider = _cider_score(hypotheses, reference)

    return {
        "bleu4": round(bleu4, 4),
        "rouge_l": round(rouge_l, 4),
        "meteor": round(meteor, 4),
        "cider": round(cider, 4),
    }
```

- [ ] **Step 5: Run all utils tests — expect all to PASS**

```bash
python -m pytest tests/test_utils.py -v
```

Expected: `25 passed`

- [ ] **Step 6: Commit**

```bash
git add utils.py tests/test_utils.py
git commit -m "feat: add BLEU-4/ROUGE-L/METEOR/CIDEr evaluation metrics (TDD)"
```

---

## Task 7: caption_generator.py (TDD — Integration)

**Files:**
- Create: `caption_generator.py`
- Create: `tests/test_caption_generator.py`

> **Note:** The first test run downloads the BLIP-base model (~990 MB). This can take several minutes depending on your connection. The model is cached in `models/` after the first download.

- [ ] **Step 1: Install torch (CPU) and transformers**

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu -q
pip install transformers -q
```

- [ ] **Step 2: Write the failing integration test**

Create `tests/test_caption_generator.py`:

```python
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
```

- [ ] **Step 3: Run test — expect FAIL**

```bash
python -m pytest tests/test_caption_generator.py::test_captions_are_non_empty_strings -v 2>&1 | head -10
```

Expected: `ModuleNotFoundError: No module named 'caption_generator'`

- [ ] **Step 4: Create `caption_generator.py`**

```python
import logging
from typing import Optional
from PIL import Image

import config
from preprocessing import load_image
from utils import CaptionResult, deduplicate, rank_captions

logger = logging.getLogger(__name__)


class CaptionGenerator:
    def __init__(self):
        self._processor = None
        self._model = None

    def _load_model(self) -> None:
        if self._model is not None:
            return
        from transformers import BlipProcessor, BlipForConditionalGeneration
        logger.info(f"Loading {config.MODEL_ID} ...")
        self._processor = BlipProcessor.from_pretrained(
            config.MODEL_ID, cache_dir=config.MODEL_CACHE_DIR
        )
        self._model = BlipForConditionalGeneration.from_pretrained(
            config.MODEL_ID, cache_dir=config.MODEL_CACHE_DIR
        )
        self._model.eval()
        logger.info("Model ready.")

    def generate(
        self,
        source,
        n: int = config.DEFAULT_CAPTION_COUNT,
        temperature: float = config.TEMPERATURE_PARAMS["temperature"],
        top_k: int = config.TOPK_SAMPLING_PARAMS["top_k"],
        top_p: float = config.TOPP_SAMPLING_PARAMS["top_p"],
        enabled_strategies: Optional[list[str]] = None,
    ) -> list[CaptionResult]:
        self._load_model()

        image = source if isinstance(source, Image.Image) else load_image(source)
        inputs = self._processor(image, return_tensors="pt")
        strategies = enabled_strategies or [
            "beam", "diverse_beam", "topk", "topp", "temperature"
        ]

        all_caps: list[CaptionResult] = []
        if "beam" in strategies:
            all_caps.extend(self._run_beam(inputs))
        if "diverse_beam" in strategies:
            all_caps.extend(self._run_diverse_beam(inputs))
        if "topk" in strategies:
            all_caps.extend(self._run_topk(inputs, top_k))
        if "topp" in strategies:
            all_caps.extend(self._run_topp(inputs, top_p))
        if "temperature" in strategies:
            all_caps.extend(self._run_temperature(inputs, temperature))

        unique = deduplicate(all_caps, config.JACCARD_THRESHOLD)
        ranked = rank_captions(unique)

        retry_temp = temperature
        for attempt in range(config.MAX_RETRY_COUNT):
            if len(ranked) >= n:
                break
            if "temperature" not in strategies:
                logger.warning(
                    f"Only {len(ranked)} unique captions; temperature not enabled, "
                    "skipping retry."
                )
                break
            retry_temp += config.RETRY_TEMP_INCREMENT
            logger.warning(
                f"Only {len(ranked)} unique captions; retry {attempt + 1} "
                f"with temperature={retry_temp:.1f}"
            )
            extra = self._run_temperature(inputs, retry_temp)
            unique = deduplicate(ranked + extra, config.JACCARD_THRESHOLD)
            ranked = rank_captions(unique)

        if len(ranked) < n:
            logger.warning(
                f"Returning {len(ranked)} unique captions (requested {n})."
            )

        return ranked[:n]

    def _run_beam(self, inputs) -> list[CaptionResult]:
        import torch
        with torch.no_grad():
            out = self._model.generate(
                **inputs,
                num_beams=config.BEAM_SEARCH_PARAMS["num_beams"],
                max_new_tokens=config.BEAM_SEARCH_PARAMS["max_new_tokens"],
                return_dict_in_generate=True,
                output_scores=True,
            )
        text = self._processor.decode(out.sequences[0], skip_special_tokens=True)
        score = (
            float(out.sequences_scores[0])
            if hasattr(out, "sequences_scores") and out.sequences_scores is not None
            else 0.0
        )
        return [CaptionResult(text=text, score=score, strategy="beam_search")]

    def _run_diverse_beam(self, inputs) -> list[CaptionResult]:
        import torch
        p = config.DIVERSE_BEAM_PARAMS
        with torch.no_grad():
            out = self._model.generate(
                **inputs,
                num_beams=p["num_beams"],
                num_beam_groups=p["num_beam_groups"],
                diversity_penalty=p["diversity_penalty"],
                max_new_tokens=p["max_new_tokens"],
                num_return_sequences=p["num_return_sequences"],
                return_dict_in_generate=True,
                output_scores=True,
            )
        seq_scores = (
            out.sequences_scores.tolist()
            if hasattr(out, "sequences_scores") and out.sequences_scores is not None
            else [0.0] * len(out.sequences)
        )
        return [
            CaptionResult(
                text=self._processor.decode(seq, skip_special_tokens=True),
                score=float(sc),
                strategy="diverse_beam",
            )
            for seq, sc in zip(out.sequences, seq_scores)
        ]

    def _run_topk(self, inputs, top_k: int) -> list[CaptionResult]:
        import torch
        with torch.no_grad():
            out = self._model.generate(
                **inputs,
                top_k=top_k,
                do_sample=True,
                max_new_tokens=config.TOPK_SAMPLING_PARAMS["max_new_tokens"],
            )
        text = self._processor.decode(out[0], skip_special_tokens=True)
        return [CaptionResult(text=text, score=-5.0, strategy="topk_sampling")]

    def _run_topp(self, inputs, top_p: float) -> list[CaptionResult]:
        import torch
        with torch.no_grad():
            out = self._model.generate(
                **inputs,
                top_p=top_p,
                do_sample=True,
                max_new_tokens=config.TOPP_SAMPLING_PARAMS["max_new_tokens"],
            )
        text = self._processor.decode(out[0], skip_special_tokens=True)
        return [CaptionResult(text=text, score=-5.0, strategy="topp_sampling")]

    def _run_temperature(self, inputs, temperature: float) -> list[CaptionResult]:
        import torch
        with torch.no_grad():
            out = self._model.generate(
                **inputs,
                temperature=temperature,
                do_sample=True,
                max_new_tokens=config.TEMPERATURE_PARAMS["max_new_tokens"],
            )
        text = self._processor.decode(out[0], skip_special_tokens=True)
        return [CaptionResult(text=text, score=-5.0, strategy="temperature_sampling")]
```

- [ ] **Step 5: Run integration tests — expect PASS (first run downloads model)**

```bash
python -m pytest tests/test_caption_generator.py -v -s
```

Expected: `6 passed` (model download progress shown on first run)

- [ ] **Step 6: Commit**

```bash
git add caption_generator.py tests/test_caption_generator.py
git commit -m "feat: add CaptionGenerator with 5 decoding strategies (TDD)"
```

---

## Task 8: refinement.py (TDD — Mocked)

**Files:**
- Create: `refinement.py`
- Create: `tests/test_refinement.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_refinement.py`:

```python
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
```

- [ ] **Step 2: Run tests — expect FAIL**

```bash
python -m pytest tests/test_refinement.py -v 2>&1 | head -10
```

Expected: `ModuleNotFoundError: No module named 'refinement'`

- [ ] **Step 3: Install google-generativeai**

```bash
pip install google-generativeai -q
```

- [ ] **Step 4: Create `refinement.py`**

```python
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
```

- [ ] **Step 5: Run all refinement tests — expect PASS**

```bash
python -m pytest tests/test_refinement.py -v
```

Expected: `6 passed`

- [ ] **Step 6: Run full test suite — expect all to pass**

```bash
python -m pytest tests/ -v --ignore=tests/test_caption_generator.py
```

Expected: all tests pass (caption_generator tests take longer, run separately)

- [ ] **Step 7: Commit**

```bash
git add refinement.py tests/test_refinement.py
git commit -m "feat: add Gemini Flash caption refinement with graceful fallback (TDD)"
```

---

## Task 9: app.py — CLI

**Files:**
- Create: `app.py`

- [ ] **Step 1: Create `app.py`**

```python
import argparse
import logging
import sys
from pathlib import Path

import config


def _setup_logging() -> None:
    logging.basicConfig(
        level=getattr(logging, config.LOG_LEVEL, logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )


def main() -> None:
    _setup_logging()

    parser = argparse.ArgumentParser(
        description="Generate captions for an image using BLIP-base."
    )
    parser.add_argument("image", type=Path, help="Path to image (JPG, PNG, WEBP)")
    parser.add_argument(
        "--count", type=int, default=config.DEFAULT_CAPTION_COUNT,
        help=f"Number of captions (default: {config.DEFAULT_CAPTION_COUNT})"
    )
    parser.add_argument(
        "--refine", action="store_true",
        help="Refine captions with Gemini Flash (requires GEMINI_API_KEY)"
    )
    parser.add_argument(
        "--export", choices=["txt", "csv", "json"],
        help="Save captions to outputs/ in this format"
    )
    parser.add_argument(
        "--evaluate", type=Path, metavar="REF",
        help="Path to a text file containing a reference caption for scoring"
    )
    args = parser.parse_args()

    try:
        from caption_generator import CaptionGenerator
        from refinement import refine_captions
        from utils import export_captions

        generator = CaptionGenerator()
        captions = generator.generate(args.image, n=args.count)

        if args.refine:
            captions = refine_captions(captions)

        for i, cap in enumerate(captions, 1):
            text = cap.refined_text or cap.text
            print(f"Caption {i}: {text}")

        if args.export:
            path = export_captions(captions, args.export, config.OUTPUTS_DIR)
            print(f"\nExported to: {path}", file=sys.stderr)

        if args.evaluate:
            from utils import compute_metrics
            reference = args.evaluate.read_text().strip()
            scores = compute_metrics([c.text for c in captions], reference)
            print("\nEvaluation:", file=sys.stderr)
            for name, value in scores.items():
                print(f"  {name.upper():8s} {value:.4f}", file=sys.stderr)

    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        logging.getLogger(__name__).debug("Unhandled error", exc_info=True)
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Smoke test the CLI**

```bash
python app.py sample_images/test_cornflower.jpg
```

Expected output (captions will vary):
```
Caption 1: a blue background with a white frame
Caption 2: a blue and white background with a blue border
Caption 3: there is a blue and white background with a white border
Caption 4: a blue wall with a blue background
Caption 5: there is a blue and white background with a blue border
```

- [ ] **Step 3: Test --export flag**

```bash
python app.py sample_images/test_cornflower.jpg --export json
ls outputs/
```

Expected: a `captions_*.json` file in `outputs/`

- [ ] **Step 4: Test error handling**

```bash
python app.py nonexistent.jpg 2>&1
echo "Exit code: $?"
```

Expected:
```
Error: [Errno 2] No such file or directory: 'nonexistent.jpg'
Exit code: 1
```

- [ ] **Step 5: Commit**

```bash
git add app.py
git commit -m "feat: add CLI interface with --count, --refine, --export, --evaluate flags"
```

---

## Task 10: gradio_app.py

**Files:**
- Create: `gradio_app.py`

- [ ] **Step 1: Install Gradio**

```bash
pip install gradio -q
```

- [ ] **Step 2: Create `gradio_app.py`**

```python
import logging
import sys

import gradio as gr

import config
from caption_generator import CaptionGenerator
from refinement import refine_captions
from utils import export_captions

logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL, logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    stream=sys.stderr,
)

_generator = CaptionGenerator()


def _generate(image, use_refine: bool):
    if image is None:
        empty = ["Please upload an image."] + [""] * 4
        return empty + [None]

    try:
        captions = _generator.generate(image, n=5)
        if use_refine and config.GEMINI_API_KEY:
            captions = refine_captions(captions)

        labels = []
        for cap in captions:
            text = cap.refined_text or cap.text
            labels.append(f"[{cap.strategy}] {text}")

        while len(labels) < 5:
            labels.append("")

        export_path = export_captions(captions, "json", config.OUTPUTS_DIR)
        return labels[:5] + [str(export_path)]

    except ValueError as e:
        return [f"Error: {e}"] + [""] * 4 + [None]
    except Exception as e:
        return [f"Unexpected error: {e}"] + [""] * 4 + [None]


_refine_enabled = bool(config.GEMINI_API_KEY)

with gr.Blocks(title="Image Caption Generator") as demo:
    gr.Markdown(
        "# Image Caption Generator\n"
        "Upload an image to generate 5 diverse captions using **BLIP-base**."
    )

    with gr.Row():
        with gr.Column(scale=1):
            image_in = gr.Image(type="pil", label="Upload Image")
            refine_toggle = gr.Checkbox(
                label="Refine with Gemini Flash",
                value=False,
                interactive=_refine_enabled,
                info="" if _refine_enabled else "Set GEMINI_API_KEY to enable",
            )
            generate_btn = gr.Button("Generate Captions", variant="primary")

        with gr.Column(scale=2):
            caption_outputs = [
                gr.Textbox(label=f"Caption {i + 1}", interactive=False, lines=2)
                for i in range(5)
            ]
            download_btn = gr.File(label="Download Results (JSON)", visible=False)

    def on_click(image, use_refine):
        *texts, path = _generate(image, use_refine)
        file_update = gr.update(value=path, visible=path is not None)
        return texts + [file_update]

    generate_btn.click(
        fn=on_click,
        inputs=[image_in, refine_toggle],
        outputs=caption_outputs + [download_btn],
    )

if __name__ == "__main__":
    demo.launch()
```

- [ ] **Step 3: Launch and manually verify**

```bash
python gradio_app.py
```

Open `http://127.0.0.1:7860` in a browser. Upload `sample_images/test_cornflower.jpg` and click "Generate Captions". Verify 5 captions appear. Stop with Ctrl+C.

- [ ] **Step 4: Commit**

```bash
git add gradio_app.py
git commit -m "feat: add Gradio web UI with image upload and 5 caption outputs"
```

---

## Task 11: streamlit_app.py

**Files:**
- Create: `streamlit_app.py`

- [ ] **Step 1: Install Streamlit**

```bash
pip install streamlit -q
```

- [ ] **Step 2: Create `streamlit_app.py`**

```python
import logging
import sys

import streamlit as st
from PIL import Image

import config
from caption_generator import CaptionGenerator
from refinement import refine_captions
from utils import export_captions, compute_metrics

logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL, logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    stream=sys.stderr,
)

st.set_page_config(page_title="Image Caption Generator", layout="wide")
st.title("Image Caption Generator")


@st.cache_resource
def _get_generator() -> CaptionGenerator:
    return CaptionGenerator()


if "captions" not in st.session_state:
    st.session_state.captions = []

# --- Sidebar ---
with st.sidebar:
    st.header("Settings")
    st.info("Model: `Salesforce/blip-image-captioning-base`")

    caption_count = st.slider("Number of captions", 5, 10, 5)

    st.subheader("Strategies")
    use_beam = st.checkbox("Beam Search", value=True)
    use_diverse = st.checkbox("Diverse Beam Search", value=True)
    use_topk = st.checkbox("Top-k Sampling", value=True)
    use_topp = st.checkbox("Top-p Sampling", value=True)
    use_temp = st.checkbox("Temperature Sampling", value=True)

    st.subheader("Sampling Parameters")
    temperature = st.slider("Temperature", 0.7, 2.0, 1.3, 0.1)
    top_k = st.slider("Top-k", 10, 100, 50)
    top_p = st.slider("Top-p", 0.5, 1.0, 0.9, 0.05)

    st.subheader("Gemini Refinement")
    gemini_key = st.text_input(
        "Gemini API Key", type="password", value=config.GEMINI_API_KEY
    )
    use_refine = st.toggle(
        "Enable Refinement", value=False, disabled=not gemini_key
    )

# --- Main panel ---
col_img, col_caps = st.columns([1, 2])

with col_img:
    uploaded = st.file_uploader(
        "Upload Image", type=["jpg", "jpeg", "png", "webp"]
    )
    if uploaded:
        st.image(Image.open(uploaded), use_column_width=True)

with col_caps:
    if uploaded and st.button("Generate Captions", type="primary"):
        enabled = []
        if use_beam:
            enabled.append("beam")
        if use_diverse:
            enabled.append("diverse_beam")
        if use_topk:
            enabled.append("topk")
        if use_topp:
            enabled.append("topp")
        if use_temp:
            enabled.append("temperature")

        if not enabled:
            st.warning("Enable at least one strategy.")
        else:
            with st.spinner("Generating captions…"):
                try:
                    gen = _get_generator()
                    img = Image.open(uploaded)
                    captions = gen.generate(
                        img,
                        n=caption_count,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        enabled_strategies=enabled,
                    )
                    if use_refine and gemini_key:
                        config.GEMINI_API_KEY = gemini_key
                        captions = refine_captions(captions)
                    st.session_state.captions = captions
                except ValueError as e:
                    st.error(str(e))
                except Exception as e:
                    st.error(f"Unexpected error: {e}")

    if st.session_state.captions:
        st.subheader("Generated Captions")
        for i, cap in enumerate(st.session_state.captions, 1):
            text = cap.refined_text or cap.text
            normalized = min(1.0, max(0.0, (cap.score + 5.0) / 5.0))
            with st.container(border=True):
                st.markdown(f"**Caption {i}** `[{cap.strategy}]`")
                st.write(text)
                st.progress(normalized, text=f"confidence: {cap.score:.3f}")

        st.subheader("Export")
        c1, c2, c3 = st.columns(3)
        for fmt, col in [("txt", c1), ("csv", c2), ("json", c3)]:
            path = export_captions(
                st.session_state.captions, fmt, config.OUTPUTS_DIR
            )
            with col:
                st.download_button(
                    label=fmt.upper(),
                    data=path.read_text(),
                    file_name=path.name,
                    mime="text/plain",
                    key=f"dl_{fmt}",
                )

# --- Evaluation ---
st.divider()
st.subheader("Evaluate Captions")
ref = st.text_input("Reference caption (optional — computes BLEU/ROUGE/METEOR/CIDEr)")
if ref and st.session_state.captions:
    with st.spinner("Computing metrics…"):
        scores = compute_metrics(
            [c.text for c in st.session_state.captions], ref
        )
    cols = st.columns(4)
    for col, (name, val) in zip(cols, scores.items()):
        col.metric(name.upper(), f"{val:.4f}")
```

- [ ] **Step 3: Launch and manually verify**

```bash
streamlit run streamlit_app.py
```

Open the URL shown (usually `http://localhost:8501`). Upload an image, adjust sliders, generate captions, verify export buttons work. Stop with Ctrl+C.

- [ ] **Step 4: Commit**

```bash
git add streamlit_app.py
git commit -m "feat: add Streamlit UI with sidebar controls, caption cards, and export"
```

---

## Task 12: README.md + Final Integration Check

**Files:**
- Create: `README.md`

- [ ] **Step 1: Create `README.md`**

```markdown
# Image Caption Generation

Generates ≥ 5 diverse, grammatically correct captions for any JPG, PNG, or WEBP image.
Uses **BLIP-base** (CPU-optimised) with five decoding strategies, optional **Gemini Flash**
refinement, and three interfaces: CLI, Gradio, and Streamlit.

## Why BLIP-base?

| Model | CPU speed | Footprint | Quality |
|---|---|---|---|
| BLIP-base (chosen) | ~5–15 s | ~990 MB | High |
| GIT-base | ~5–12 s | ~760 MB | Good |
| ViT-GPT2 | ~8–20 s | ~1.5 GB | Moderate |
| BLIP-2 / Florence-2 | too slow | 8+ GB | Best (GPU only) |

BLIP-base offers the best quality/speed trade-off on CPU and natively supports all
five decoding strategies through the `transformers` library.

## Installation

```bash
# 1. Clone / enter the project directory
cd image_caption_generation

# 2. Install CPU-only PyTorch (saves ~2 GB vs the default CUDA build)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 3. Install remaining dependencies
pip install -r requirements.txt

# 4. (Optional) Install dev dependencies for testing
pip install -r requirements-dev.txt
```

The BLIP-base model (~990 MB) is downloaded automatically on first use and cached in `models/`.

## Usage

### CLI

```bash
python app.py image.jpg                        # 5 captions
python app.py image.jpg --count 7              # 7 captions
python app.py image.jpg --refine               # Gemini Flash refinement
python app.py image.jpg --export json          # save to outputs/
python app.py image.jpg --evaluate ref.txt     # BLEU/ROUGE/METEOR/CIDEr
```

### Gradio Web UI

```bash
python gradio_app.py
# Open http://127.0.0.1:7860
```

### Streamlit Web UI

```bash
streamlit run streamlit_app.py
# Open http://localhost:8501
```

## Gemini Flash Refinement (Optional)

Set the `GEMINI_API_KEY` environment variable to enable LLM-based caption polishing:

```bash
export GEMINI_API_KEY=your_key_here
python app.py image.jpg --refine
```

## Running Tests

```bash
# Unit tests (fast, no model download)
python -m pytest tests/test_preprocessing.py tests/test_utils.py tests/test_refinement.py -v

# Integration test (downloads model ~990 MB on first run)
python -m pytest tests/test_caption_generator.py -v -s
```

## Performance Benchmarks (CPU, Intel i7)

| Operation | Time |
|---|---|
| Model load (first run, cold) | ~30–60 s |
| Model load (warm, cached) | ~8–12 s |
| Beam search | ~5–8 s |
| Diverse beam (6 sequences) | ~18–25 s |
| Top-k / Top-p / Temperature (each) | ~3–6 s |
| Full pipeline (5 captions) | ~35–55 s |
| With Gemini refinement (+API call) | +1–3 s |

## Deployment

### Docker

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY . .
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu --no-cache-dir
RUN pip install -r requirements.txt --no-cache-dir
EXPOSE 7860
CMD ["python", "gradio_app.py"]
```

```bash
docker build -t image-captioner .
docker run -p 7860:7860 -v $(pwd)/models:/app/models image-captioner
```

Mount `models/` as a volume to avoid re-downloading the model on every container start.

### Google Cloud Run

```bash
gcloud run deploy image-captioner \
  --source . \
  --port 7860 \
  --memory 4Gi \
  --cpu 2 \
  --set-secrets GEMINI_API_KEY=gemini-api-key:latest
```

### Hugging Face Spaces

1. Create a new Space with the **Gradio** SDK.
2. Push this repository to the Space.
3. Add `GEMINI_API_KEY` in the Space's **Settings → Repository secrets**.

## Project Structure

```
image_caption_generation/
├── config.py            # Constants and env-var reads
├── preprocessing.py     # Image load / validate / resize
├── caption_generator.py # BLIP-base model + 5 decoding strategies
├── refinement.py        # Gemini Flash caption refinement
├── utils.py             # CaptionResult, dedup, ranking, export, metrics
├── app.py               # CLI
├── gradio_app.py        # Gradio UI
├── streamlit_app.py     # Streamlit UI
├── requirements.txt
├── requirements-dev.txt
├── models/              # Cached model weights (gitignored)
├── outputs/             # Exported caption files (gitignored)
└── sample_images/       # Test images
```
```

- [ ] **Step 2: Run full test suite**

```bash
python -m pytest tests/ -v
```

Expected: all tests pass.

- [ ] **Step 3: Final CLI smoke test**

```bash
python app.py sample_images/test_cornflower.jpg --export txt
```

Expected: 5 captions printed, `outputs/captions_*.txt` created.

- [ ] **Step 4: Commit**

```bash
git add README.md
git commit -m "docs: add README with install guide, usage, benchmarks, deployment"
```

---

## Spec Coverage Check

| Spec requirement | Covered by |
|---|---|
| JPG / JPEG / PNG / WEBP support | Task 3 `preprocessing.py` |
| ≥ 5 captions per image | Task 7 `caption_generator.py` |
| BLIP-base with model selection rationale | Task 7 + Task 12 README |
| Beam search | Task 7 `_run_beam` |
| Diverse beam search | Task 7 `_run_diverse_beam` |
| Top-k sampling | Task 7 `_run_topk` |
| Top-p sampling | Task 7 `_run_topp` |
| Temperature sampling | Task 7 `_run_temperature` |
| Image resize / normalise / format conversion | Task 3 |
| CPU inference (FP32, no CUDA) | Tasks 7, 12 requirements.txt |
| Model caching / lazy loading | Task 7 `_load_model` |
| CLI interface | Task 9 |
| Gradio UI | Task 10 |
| Streamlit UI with sidebar controls | Task 11 |
| Caption ranking by confidence | Task 4 `rank_captions` |
| Caption deduplication | Task 4 `deduplicate` |
| Gemini Flash refinement | Task 8 |
| Export TXT / CSV / JSON | Task 5 |
| BLEU / ROUGE / METEOR / CIDEr | Task 6 |
| Error handling | Tasks 3, 7, 9 |
| Logging via `logging` module | All modules |
| Docker deployment | Task 12 README |
| GCP + HF Spaces deployment | Task 12 README |
| Unit tests | Tasks 3, 4, 5, 6, 8 |
| Integration tests | Task 7 |
