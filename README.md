# Image Caption Generation

Automatically generate multiple diverse, grammatically correct captions for any image using **BLIP-base** with five decoding strategies, optional **Gemini Flash** LLM refinement, and built-in evaluation metrics. Comes with three ready-to-use interfaces: CLI, Gradio web UI, and Streamlit web UI.

---

## Table of Contents

- [Overview](#overview)
- [How It Works](#how-it-works)
- [Decoding Strategies](#decoding-strategies)
- [Gemini Flash Refinement](#gemini-flash-refinement)
- [Evaluation Metrics](#evaluation-metrics)
- [Model Comparison](#model-comparison)
- [Installation](#installation)
- [Usage](#usage)
  - [CLI](#cli)
  - [Gradio Web UI](#gradio-web-ui)
  - [Streamlit Web UI](#streamlit-web-ui)
- [Running Tests](#running-tests)
- [Performance Benchmarks](#performance-benchmarks)
- [Project Structure](#project-structure)
- [Deployment](#deployment)
- [Environment Variables](#environment-variables)

---

## Overview

This project takes a single image (JPG, PNG, or WEBP) and returns **at least 5 diverse captions** ranked by quality. It is built around Salesforce's **BLIP-base** model — chosen for its best quality/speed trade-off on CPU — and combines multiple generation strategies to maximise caption diversity. An optional second pass through **Google Gemini Flash** polishes grammar and fluency without changing meaning.

**Key features:**
- 5 distinct decoding strategies for caption diversity
- Jaccard-based deduplication to remove near-duplicate outputs
- Score-based ranking of all generated captions
- Optional LLM-based caption refinement via Gemini Flash
- BLEU-4, ROUGE-L, METEOR, and CIDEr evaluation metrics
- Export to TXT, CSV, or JSON
- Three interfaces: CLI, Gradio, and Streamlit

---

## How It Works

```
Input Image
    │
    ▼
┌─────────────────────┐
│   Preprocessing     │  Validate format, resize to ≤ 384 px,
│   (preprocessing.py)│  convert to RGB PIL Image
└─────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────┐
│         BLIP-base Caption Generator         │
│         (caption_generator.py)              │
│                                             │
│  ┌──────────────┐  ┌──────────────────────┐ │
│  │ Beam Search  │  │  Diverse Beam Search │ │
│  └──────────────┘  └──────────────────────┘ │
│  ┌──────────────┐  ┌──────────────────────┐ │
│  │  Top-k       │  │  Top-p (nucleus)     │ │
│  └──────────────┘  └──────────────────────┘ │
│  ┌──────────────┐                            │
│  │ Temperature  │                            │
│  └──────────────┘                            │
└─────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────┐
│  Deduplication       │  Jaccard similarity threshold (0.85)
│  + Ranking (utils.py)│  Score-based sort
└──────────────────────┘
    │
    ▼ (optional)
┌──────────────────────┐
│  Gemini Flash        │  Grammar & fluency polish
│  Refinement          │  (refinement.py)
└──────────────────────┘
    │
    ▼
 Final Captions  ──►  CLI output / Gradio UI / Streamlit UI / Export file
```

---

## Decoding Strategies

| Strategy | Parameters | Purpose |
|---|---|---|
| **Beam Search** | `num_beams=5` | Highest-confidence single caption |
| **Diverse Beam Search** | `num_beams=6, num_return_sequences=6` | Multiple high-quality beam paths |
| **Top-k Sampling** | `top_k=50, do_sample=True` | Stochastic, high-frequency token sampling |
| **Top-p (Nucleus)** | `top_p=0.9, do_sample=True` | Sampling from the top probability mass |
| **Temperature Sampling** | `temperature=1.3, do_sample=True` | High-diversity creative captions |

All five strategies run in parallel on the same image; results are pooled, de-duplicated, and ranked by log-probability score before the top `n` are returned.

If fewer than the requested `n` unique captions are produced, the generator automatically retries with progressively higher temperature (up to 3 retries, `+0.2` per attempt).

---

## Gemini Flash Refinement

When `GEMINI_API_KEY` is set, each caption is sent to **Gemini 2.0 Flash** with a prompt that instructs it to:

- Correct grammar and punctuation
- Improve naturalness and fluency
- Preserve the original meaning exactly

The refined text is stored alongside the original in every `CaptionResult` object and displayed separately in the UIs. If the API key is missing or the call fails, the original captions are returned unchanged — refinement is always optional and non-blocking.

---

## Evaluation Metrics

Pass `--evaluate <reference.txt>` to score all generated captions against a human reference:

| Metric | What it measures |
|---|---|
| **BLEU-4** | N-gram precision overlap (standard MT / captioning metric) |
| **ROUGE-L** | Longest common subsequence recall |
| **METEOR** | Unigram F-score with synonym matching via WordNet |
| **CIDEr** | TF-IDF cosine similarity (consensus-based) |

All metrics are averaged across the generated captions and reported as a single score per metric.

---

## Model Comparison

| Model | CPU Speed | Disk Footprint | Quality | Why not chosen |
|---|---|---|---|---|
| **BLIP-base** ✅ | ~5–15 s | ~990 MB | High | — chosen — |
| GIT-base | ~5–12 s | ~760 MB | Good | Lower caption quality |
| ViT-GPT2 | ~8–20 s | ~1.5 GB | Moderate | Slower, lower quality |
| BLIP-2 | too slow | 8+ GB | Best | Requires GPU |
| Florence-2 | too slow | 8+ GB | Best | Requires GPU |

BLIP-base offers the best quality/speed trade-off for CPU-only environments and natively supports all five decoding strategies through the `transformers` library.

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/ALI-SHAHMEER/image_caption_generation.git
cd image_caption_generation

# 2. Install CPU-only PyTorch (saves ~2 GB vs the default CUDA build)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 3. Install remaining dependencies
pip install -r requirements.txt

# 4. (Optional) Install dev dependencies for testing
pip install -r requirements-dev.txt
```

The BLIP-base model (~990 MB) is downloaded automatically on first use and cached in `models/`.

**Requirements:**
- Python 3.10+
- `transformers >= 4.40.0`
- `Pillow >= 10.0.0`
- `gradio >= 4.31.0`
- `google-generativeai >= 0.5.0` (optional, for Gemini refinement)
- `nltk >= 3.8.0`
- `rouge-score >= 0.1.2`
- `numpy >= 1.26.0`

---

## Usage

### CLI

```bash
# Generate 5 captions (default)
python app.py image.jpg

# Generate a custom number of captions
python app.py image.jpg --count 7

# Enable Gemini Flash refinement
python app.py image.jpg --refine

# Export captions to a file (txt / csv / json)
python app.py image.jpg --export json
python app.py image.jpg --export csv
python app.py image.jpg --export txt

# Evaluate against a reference caption
python app.py image.jpg --evaluate reference.txt

# Combine flags
python app.py image.jpg --count 7 --refine --export json --evaluate ref.txt
```

Exported files are saved automatically to the `outputs/` directory with a timestamp in the filename.

---

### Gradio Web UI

```bash
python gradio_app.py
# Open http://127.0.0.1:7860
```

- Upload any JPG, PNG, or WEBP image
- Adjust caption count and decoding parameters via sliders
- Toggle Gemini refinement on/off
- Download exported captions directly from the browser

---

### Streamlit Web UI

```bash
streamlit run streamlit_app.py
# Open http://localhost:8501
```

- Sidebar controls for model parameters and export format
- Caption cards with strategy labels and scores
- One-click export to TXT, CSV, or JSON

---

## Running Tests

```bash
# Unit tests — fast, no model download required
python -m pytest tests/test_preprocessing.py tests/test_utils.py tests/test_refinement.py -v

# Integration test — downloads model (~990 MB) on first run
python -m pytest tests/test_caption_generator.py -v -s

# All tests
python -m pytest -v
```

---

## Performance Benchmarks

Measured on CPU (Intel i7):

| Operation | Time |
|---|---|
| Model load — first run (cold, includes download) | ~30–60 s |
| Model load — warm (cached weights) | ~8–12 s |
| Beam search | ~5–8 s |
| Diverse beam (6 sequences) | ~18–25 s |
| Top-k sampling | ~3–6 s |
| Top-p (nucleus) sampling | ~3–6 s |
| Temperature sampling | ~3–6 s |
| **Full pipeline (5 captions, all strategies)** | **~35–55 s** |
| With Gemini refinement (+ API call) | +1–3 s |

---

## Project Structure

```
image_caption_generation/
├── config.py              # Constants, paths, model params, env-var reads
├── preprocessing.py       # Image load, validate, resize
├── caption_generator.py   # BLIP-base model + 5 decoding strategies
├── refinement.py          # Gemini Flash caption refinement
├── utils.py               # CaptionResult, dedup, ranking, export, metrics
├── app.py                 # CLI entry point
├── gradio_app.py          # Gradio web UI
├── streamlit_app.py       # Streamlit web UI
├── requirements.txt       # Runtime dependencies
├── requirements-dev.txt   # Dev/test dependencies
├── tests/
│   ├── conftest.py
│   ├── test_caption_generator.py
│   ├── test_preprocessing.py
│   ├── test_refinement.py
│   └── test_utils.py
├── sample_images/         # Example images for testing
├── models/                # Cached model weights (gitignored)
└── outputs/               # Exported caption files (gitignored)
```

---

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

---

### Google Cloud Run

```bash
gcloud run deploy image-captioner \
  --source . \
  --port 7860 \
  --memory 4Gi \
  --cpu 2 \
  --set-secrets GEMINI_API_KEY=gemini-api-key:latest
```

---

### Hugging Face Spaces

1. Create a new Space with the **Gradio** SDK.
2. Push this repository to the Space.
3. Add `GEMINI_API_KEY` in **Settings → Repository secrets**.

---

## Environment Variables

| Variable | Required | Description |
|---|---|---|
| `GEMINI_API_KEY` | No | Enables Gemini Flash caption refinement |
| `LOG_LEVEL` | No | Logging verbosity (`INFO`, `DEBUG`, `WARNING`). Default: `INFO` |

```bash
export GEMINI_API_KEY=your_key_here
export LOG_LEVEL=DEBUG
```
