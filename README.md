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
