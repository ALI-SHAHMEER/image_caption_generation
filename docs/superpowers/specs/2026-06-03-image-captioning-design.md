# Image Caption Generation Application — Design Spec

**Date:** 2026-06-03
**Status:** Approved

---

## Overview

A production-ready, CPU-optimised image captioning application that accepts JPG, JPEG, PNG, and WEBP images and generates at least 5 diverse, grammatically correct captions per image. The system exposes three interfaces — CLI, Gradio web UI, and Streamlit web UI — all sharing a single captioning backend.

---

## Constraints

- **Hardware:** CPU-only (no GPU). All inference runs in FP32 on CPU.
- **LLM refinement:** Google Gemini Flash via API (optional; activated by `GEMINI_API_KEY` env var).
- **Python:** 3.11+

---

## Model Selection

**Chosen model:** `Salesforce/blip-image-captioning-base` (BLIP-base)

**Why BLIP-base:**

| Criterion | BLIP-base | GIT-base | ViT-GPT2 | BLIP-2 / Florence-2 |
|---|---|---|---|---|
| CPU inference speed | ~5–15 s | ~5–12 s | ~8–20 s | Too slow (OOM risk) |
| Disk/memory footprint | ~990 MB | ~760 MB | ~1.5 GB | 8+ GB |
| Caption quality | High | Good | Moderate | Best (GPU only) |
| Diverse beam support | Native | Native | Limited | N/A |
| Community/docs | Excellent | Good | Moderate | Good |

BLIP-base provides the best quality-to-speed ratio on CPU, has native support for all five required decoding strategies, and is well-maintained under the `transformers` library. GIT-base is slightly smaller but produces lower-quality captions; BLIP-2 and Florence-2 are ruled out due to memory requirements.

---

## Project Structure

```
image_caption_generation/       # working directory root
├── config.py
├── preprocessing.py
├── caption_generator.py
├── refinement.py
├── utils.py
├── app.py
├── gradio_app.py
├── streamlit_app.py
├── requirements.txt
├── README.md
├── models/                # Auto-downloaded model cache (gitignored)
├── outputs/               # Saved caption results (gitignored)
└── sample_images/         # Bundled test images
```

### Component Responsibilities

| File | Single Responsibility | Depends On |
|---|---|---|
| `config.py` | All constants, defaults, and env-var reads | nothing |
| `preprocessing.py` | Accept path/bytes, return validated PIL Image | `config.py` |
| `caption_generator.py` | Own BLIP model lifecycle and all generation logic | `preprocessing.py`, `config.py` |
| `refinement.py` | Call Gemini Flash for caption polish; no-op without key | `config.py` |
| `utils.py` | Export, dedup, ranking, evaluation metrics | nothing |
| `app.py` | CLI entry point | all of the above |
| `gradio_app.py` | Gradio UI wrapper | `caption_generator.py`, `refinement.py`, `utils.py` |
| `streamlit_app.py` | Streamlit UI wrapper | `caption_generator.py`, `refinement.py`, `utils.py` |

---

## Data Flow

```
Input (file path / URL / bytes)
  │
  ▼ preprocessing.py
  ├─ Validate format (JPG, JPEG, PNG, WEBP) → ValueError if unsupported
  ├─ Reject images < 32 px on any side
  ├─ Resize: longest side → 384 px, preserve aspect ratio
  ├─ Convert RGBA / P mode → RGB
  └─ Return PIL Image
  │
  ▼ CaptionGenerator.generate(image, n=5)
  ├─ Run BLIP processor → pixel_values tensor (float32)
  ├─ Strategy 1 — Beam Search         num_beams=5, deterministic
  ├─ Strategy 2 — Diverse Beam Search num_beams=6, num_beam_groups=3, diversity_penalty=0.8
  ├─ Strategy 3 — Top-k Sampling      top_k=50, do_sample=True
  ├─ Strategy 4 — Top-p Sampling      top_p=0.9, do_sample=True
  └─ Strategy 5 — Temperature         temperature=1.3, do_sample=True
  │  (strategies run sequentially; ~2–5 s each on CPU)
  │
  ▼ utils.py post-processing
  ├─ Deduplicate: case-insensitive exact match + Jaccard similarity > 0.85 → drop
  ├─ Rank by model confidence score (beam log-prob)
  └─ Retry with higher temperature if < n unique captions (max 3 retries)
  │
  ▼ refinement.py  (only if GEMINI_API_KEY set)
  └─ Gemini Flash prompt: "Improve grammar and naturalness. Keep meaning. One sentence each."
  │
  ▼ Output: list[CaptionResult(text, score, strategy, refined_text?)]
  ├─ CLI: numbered stdout
  ├─ Gradio: labeled text rows + download button
  ├─ Streamlit: cards with confidence bars + export buttons
  └─ utils.export(): TXT / CSV / JSON → outputs/
```

---

## Caption Generation Strategy Details

| Strategy | Key Parameters | Character |
|---|---|---|
| Beam Search | `num_beams=5` | Highest confidence, most conservative |
| Diverse Beam | `num_beams=6, num_beam_groups=3, diversity_penalty=0.8` | Forced structural diversity |
| Top-k Sampling | `top_k=50, do_sample=True` | Moderate creativity |
| Top-p Sampling | `top_p=0.9, do_sample=True` | Adaptive vocabulary selection |
| Temperature | `temperature=1.3, do_sample=True` | Highest variety |

All parameters are overridable via `config.py` and Streamlit sliders.

---

## Interfaces

### CLI (`app.py`)

```bash
python app.py image.jpg                     # 5 captions
python app.py image.jpg --count 7          # N captions
python app.py image.jpg --refine           # enable Gemini refinement
python app.py image.jpg --export json      # save to outputs/
python app.py image.jpg --evaluate ref.txt # score against reference
```

Errors go to stderr. Stack traces suppressed in user-facing output; full traces logged at DEBUG level.

### Gradio (`gradio_app.py`)

- Image upload (JPG, JPEG, PNG, WEBP)
- "Generate Captions" button with loading spinner
- 5 labeled text boxes (caption text + strategy name)
- "Refine with Gemini" toggle (auto-disabled if no API key)
- "Download Results" button → JSON export

### Streamlit (`streamlit_app.py`)

Sidebar:
- Model info (read-only)
- Caption count slider (5–10)
- Per-strategy enable/disable toggles
- Temperature slider (0.7–2.0)
- Top-k slider (10–100)
- Top-p slider (0.5–1.0)
- Gemini refinement toggle + masked API key input

Main panel:
- Image preview
- Caption cards with confidence score progress bar
- Evaluation section: paste reference → BLEU / ROUGE / METEOR / CIDEr scores
- Export buttons (TXT / CSV / JSON)

---

## Caption Post-Processing

### Deduplication

Two captions are considered duplicates if:
1. Lowercased strings are identical, **or**
2. Jaccard similarity of word sets > 0.85

Duplicates are dropped before ranking.

### Ranking

Captions ranked by model confidence score (sequence log-probability from beam search). Sampled captions receive a pseudo-score via the model's `scores` output.

### Retry Logic

If deduplication reduces results below the requested count `n`:
- Re-run Temperature strategy with `temperature += 0.2` per retry
- Maximum 3 retries
- If still below `n`, return available captions with a warning log

---

## LLM Refinement (Gemini Flash)

- **Activation:** `GEMINI_API_KEY` environment variable must be set
- **Model:** `gemini-2.0-flash` via `google-generativeai` SDK
- **Prompt template:**
  ```
  You are a caption editor. Improve the grammar, naturalness, and fluency of each caption below.
  Keep the original meaning. Return exactly one improved sentence per caption, numbered.

  {captions}
  ```
- **Failure behaviour:** On API error or timeout, return original captions unchanged and log a warning. Never block caption output due to refinement failure.

---

## Evaluation Metrics (`utils.py`)

All metrics are optional and only computed when a reference caption is supplied.

| Metric | Library | Notes |
|---|---|---|
| BLEU-4 | `nltk` | Standard n-gram precision |
| ROUGE-L | `rouge-score` | Longest common subsequence F1 |
| METEOR | `nltk` | Alignment-based, handles synonyms |
| CIDEr | custom (TF-IDF cosine) | Avoids heavy `pycocoevalcap` dependency |

Output: `dict[str, float]` — e.g. `{"bleu4": 0.42, "rouge_l": 0.58, "meteor": 0.51, "cider": 0.73}`

---

## Export Options (`utils.py`)

All exports saved to `outputs/` with timestamp filename.

| Format | Contents |
|---|---|
| TXT | Numbered captions, one per line |
| CSV | `strategy, score, text, refined_text` columns |
| JSON | Full `CaptionResult` list with all fields |

---

## Error Handling

| Scenario | Behaviour |
|---|---|
| Unsupported format | `ValueError` → user message: "Unsupported format. Use JPG, PNG, or WEBP." |
| Image too small (< 32 px) | `ValueError` → clear message |
| Model not yet downloaded | `transformers` auto-downloads; progress logged at INFO |
| `GEMINI_API_KEY` missing | Refinement silently skipped; warning logged |
| Gemini API error / timeout | Original captions returned; warning shown in UI |
| < n unique captions after dedup | Retry loop (max 3); warning if still below target |
| CPU OOM | Caught `RuntimeError` → "Reduce image size or restart the application" |

All modules use `logging` (not `print`). Log level controlled by `LOG_LEVEL` env var (default: `INFO`).

---

## Testing

| Layer | Target | Method |
|---|---|---|
| Unit | `preprocessing.py` | `pytest` with synthetic PIL images |
| Unit | `utils.py` dedup + export + scoring | `pytest` with fixed strings |
| Integration | `CaptionGenerator.generate()` | Real test image in `sample_images/`; assert ≥ 5 non-empty captions |
| Integration | `refinement.py` | `unittest.mock` patches Gemini client; asserts pass-through on error |

UI layers (Gradio, Streamlit) are thin wrappers — correctness guaranteed by integration tests on `CaptionGenerator`.

---

## Dependencies (requirements.txt outline)

```
torch                  # CPU build
transformers
Pillow
gradio
streamlit
google-generativeai    # Gemini Flash
nltk
rouge-score
numpy
```

No CUDA packages required. `torch` CPU-only wheel reduces install size significantly.

---

## Deployment Targets

| Target | Notes |
|---|---|
| Local | `pip install -r requirements.txt && python app.py image.jpg` |
| Docker | `FROM python:3.11-slim`; mount `models/` as volume to avoid re-download |
| Google Cloud Run | Containerise Gradio app; set `GEMINI_API_KEY` as Secret Manager secret |
| Hugging Face Spaces | Gradio app as `app.py`; add `requirements.txt`; set `GEMINI_API_KEY` in Space secrets |
