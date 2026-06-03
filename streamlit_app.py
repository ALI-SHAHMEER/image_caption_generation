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
        st.image(Image.open(uploaded), use_container_width=True)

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
