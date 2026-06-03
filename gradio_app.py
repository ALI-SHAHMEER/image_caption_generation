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
