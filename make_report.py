from docx import Document
from docx.shared import Pt, Inches, RGBColor, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
import datetime

MEMBERS = ["Ali Shahmeer", "Shaheer Ahmed", "Wahaj Ali", "Muhammad Hamza"]

doc = Document()

# ── Page margins ──────────────────────────────────────────────────────────────
for section in doc.sections:
    section.top_margin    = Inches(1.0)
    section.bottom_margin = Inches(1.0)
    section.left_margin   = Inches(1.25)
    section.right_margin  = Inches(1.25)

# ── Base styles ───────────────────────────────────────────────────────────────
normal = doc.styles["Normal"]
normal.font.name = "Calibri"
normal.font.size = Pt(11)

def heading(text, level=1):
    h = doc.add_heading(text, level=level)
    h.style.font.color.rgb = RGBColor(0x1F, 0x49, 0x7D)
    return h

def para(text, bold=False, italic=False, align=WD_ALIGN_PARAGRAPH.JUSTIFY):
    p = doc.add_paragraph()
    p.alignment = align
    run = p.add_run(text)
    run.bold = bold
    run.italic = italic
    run.font.size = Pt(11)
    return p

def bullet(text, bold_prefix=None):
    p = doc.add_paragraph(style="List Bullet")
    if bold_prefix:
        run = p.add_run(bold_prefix)
        run.bold = True
        run.font.size = Pt(11)
    p.add_run(text).font.size = Pt(11)
    return p

def add_table(headers, rows):
    t = doc.add_table(rows=1 + len(rows), cols=len(headers))
    t.style = "Table Grid"
    hdr = t.rows[0]
    for i, h in enumerate(headers):
        cell = hdr.cells[i]
        cell.text = h
        run = cell.paragraphs[0].runs[0]
        run.bold = True
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        tc_pr = cell._tc.get_or_add_tcPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:fill"), "1F497D")
        shd.set(qn("w:color"), "auto")
        shd.set(qn("w:val"),   "clear")
        tc_pr.append(shd)
    for r_idx, row_data in enumerate(rows):
        row = t.rows[r_idx + 1]
        for c_idx, val in enumerate(row_data):
            row.cells[c_idx].text = val
    return t

# ══════════════════════════════════════════════════════════════════════════════
# TITLE PAGE
# ══════════════════════════════════════════════════════════════════════════════
doc.add_paragraph()
doc.add_paragraph()
doc.add_paragraph()

title_p = doc.add_paragraph()
title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = title_p.add_run("Image Caption Generation")
run.bold = True
run.font.size = Pt(26)
run.font.color.rgb = RGBColor(0x1F, 0x49, 0x7D)

sub_p = doc.add_paragraph()
sub_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = sub_p.add_run("A CPU-Optimised System for Diverse Caption Generation\nUsing BLIP-base and Gemini Flash Refinement")
run.font.size = Pt(14)
run.italic = True
run.font.color.rgb = RGBColor(0x40, 0x40, 0x40)

doc.add_paragraph()

course_p = doc.add_paragraph()
course_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = course_p.add_run("Artificial Intelligence Project Report")
run.font.size = Pt(12)
run.font.color.rgb = RGBColor(0x27, 0x96, 0xD3)

doc.add_paragraph()
doc.add_paragraph()

members_heading = doc.add_paragraph()
members_heading.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = members_heading.add_run("Group Members")
run.bold = True
run.font.size = Pt(13)
run.font.color.rgb = RGBColor(0x1F, 0x49, 0x7D)

for name in MEMBERS:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(name)
    run.font.size = Pt(12)

doc.add_paragraph()
date_p = doc.add_paragraph()
date_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = date_p.add_run(f"June 2026")
run.font.size = Pt(11)
run.font.color.rgb = RGBColor(0x60, 0x60, 0x60)

doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# ABSTRACT
# ══════════════════════════════════════════════════════════════════════════════
heading("Abstract")
para(
    "This report presents the design and implementation of an end-to-end image captioning "
    "system that generates a minimum of five diverse, grammatically correct captions for any "
    "JPG, PNG, or WEBP input image. The system leverages the BLIP-base model "
    "(Salesforce/blip-image-captioning-base) running on CPU, applying five distinct decoding "
    "strategies — beam search, diverse beam search, top-k sampling, top-p (nucleus) sampling, "
    "and temperature sampling — to ensure lexical and semantic variety across the generated "
    "captions. An optional refinement stage powered by Google Gemini Flash further improves "
    "grammar and fluency without retraining the base model. The system is exposed through a "
    "Gradio web interface and a full-featured command-line interface (CLI). Evaluation support "
    "includes BLEU-4, ROUGE-L, METEOR, and CIDEr metrics. The entire pipeline runs on commodity "
    "CPU hardware with no GPU requirement, making it accessible for a wide range of deployment "
    "scenarios."
)
doc.add_paragraph()

# ══════════════════════════════════════════════════════════════════════════════
# TABLE OF CONTENTS (manual)
# ══════════════════════════════════════════════════════════════════════════════
heading("Table of Contents")
toc_items = [
    ("1", "Introduction"),
    ("2", "Related Work & Model Selection"),
    ("3", "System Architecture"),
    ("4", "Implementation Details"),
    ("  4.1", "Preprocessing"),
    ("  4.2", "Caption Generation Strategies"),
    ("  4.3", "Deduplication and Ranking"),
    ("  4.4", "Gemini Flash Refinement"),
    ("  4.5", "Export and Evaluation"),
    ("5", "User Interfaces"),
    ("  5.1", "Gradio Web Interface"),
    ("  5.2", "Command-Line Interface"),
    ("6", "Testing"),
    ("7", "Results and Performance"),
    ("8", "Conclusion"),
    ("9", "References"),
]
for num, title in toc_items:
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(2)
    run = p.add_run(f"{num}   {title}")
    run.font.size = Pt(11)

doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 1. INTRODUCTION
# ══════════════════════════════════════════════════════════════════════════════
heading("1. Introduction")
para(
    "Image captioning is the task of automatically generating a natural-language description "
    "of an image. It sits at the intersection of computer vision and natural language processing, "
    "and has applications in accessibility (alt-text generation), content indexing, visual "
    "question answering, and human-robot interaction. Despite significant progress in the field, "
    "most production-facing tools either require GPU acceleration, produce only a single caption "
    "per image, or lack support for exporting and evaluating the results."
)
para(
    "This project addresses these limitations by building a modular, CPU-optimised captioning "
    "system that produces at least five diverse captions per image. The key contributions are:"
)
bullet("A single CaptionGenerator class that runs five decoding strategies over BLIP-base.")
bullet("A deduplication layer using Jaccard similarity to guarantee caption diversity.")
bullet("Optional LLM refinement via Gemini Flash, activated only when an API key is present.")
bullet("Export to TXT, CSV, and JSON formats alongside BLEU-4, ROUGE-L, METEOR, and CIDEr evaluation.")
bullet("A Gradio web UI and a CLI, both thin wrappers over the same core engine.")

doc.add_paragraph()

# ══════════════════════════════════════════════════════════════════════════════
# 2. RELATED WORK & MODEL SELECTION
# ══════════════════════════════════════════════════════════════════════════════
heading("2. Related Work & Model Selection")
para(
    "Several transformer-based models have been proposed for image captioning. The table below "
    "compares the most relevant candidates against our CPU constraint:"
)
doc.add_paragraph()
add_table(
    ["Model", "CPU Speed", "Disk Footprint", "Quality", "Notes"],
    [
        ["BLIP-base (selected)", "~5–15 s/caption", "~990 MB", "High", "Best CPU quality/speed ratio"],
        ["GIT-base",             "~5–12 s/caption", "~760 MB", "Good", "Smaller but lower quality"],
        ["ViT-GPT2",             "~8–20 s/caption", "~1.5 GB", "Moderate", "Slower, lower quality"],
        ["BLIP-2",               "GPU-only",         "8 GB+",   "Best", "Impractical on CPU"],
        ["Florence-2",           "GPU-only",         "8 GB+",   "Best", "Impractical on CPU"],
    ]
)
doc.add_paragraph()
para(
    "BLIP (Bootstrapping Language-Image Pre-training) was introduced by Li et al. (2022) and "
    "achieves state-of-the-art results on standard benchmarks such as COCO and NoCaps. The base "
    "variant provides an excellent trade-off between inference speed on CPU and caption quality, "
    "and its HuggingFace integration natively supports all five decoding strategies used in this "
    "project without requiring custom code or trust_remote_code flags."
)
doc.add_paragraph()

# ══════════════════════════════════════════════════════════════════════════════
# 3. SYSTEM ARCHITECTURE
# ══════════════════════════════════════════════════════════════════════════════
heading("3. System Architecture")
para(
    "The system follows a Modular Monolith pattern: all components live in the same repository "
    "and process, but each module has a single, well-defined responsibility and communicates "
    "through explicit function calls. This avoids the operational complexity of microservices "
    "while keeping the code easy to test and extend."
)
doc.add_paragraph()
add_table(
    ["Module", "Responsibility"],
    [
        ["config.py",            "All constants, defaults, and environment-variable reads"],
        ["preprocessing.py",     "Load, validate, resize, and colour-convert any image to PIL RGB"],
        ["caption_generator.py", "Lazy-load BLIP-base; run 5 decoding strategies; dedup & rank"],
        ["refinement.py",        "Call Gemini Flash to polish captions; graceful no-op fallback"],
        ["utils.py",             "CaptionResult dataclass, dedup, ranking, export, eval metrics"],
        ["app.py",               "argparse CLI wrapping the above modules"],
        ["gradio_app.py",        "Gradio web UI wrapping the above modules"],
    ]
)
doc.add_paragraph()
para(
    "The dependency graph is strictly acyclic: config has no dependencies; preprocessing depends "
    "only on config; utils has no project dependencies; caption_generator depends on config, "
    "preprocessing, and utils; refinement depends on config and utils; the interfaces depend on "
    "all of the above."
)
doc.add_paragraph()

# ══════════════════════════════════════════════════════════════════════════════
# 4. IMPLEMENTATION DETAILS
# ══════════════════════════════════════════════════════════════════════════════
heading("4. Implementation Details")

heading("4.1  Preprocessing", level=2)
para(
    "The preprocessing.py module exposes a single public function, load_image(source), which "
    "accepts a file path (str or pathlib.Path), a raw bytes object, or a PIL Image. The internal "
    "_preprocess function performs three operations:"
)
bullet("Colour conversion: RGBA, P (palette), and LA images are converted to RGB. All other modes are also normalised to RGB.")
bullet("Size validation: images smaller than 32 × 32 pixels are rejected with a descriptive ValueError.")
bullet("Resizing: images whose longest side exceeds 384 pixels are downscaled with LANCZOS resampling, preserving the aspect ratio.")
doc.add_paragraph()

heading("4.2  Caption Generation Strategies", level=2)
para(
    "CaptionGenerator uses lazy loading — the BLIP processor and model are downloaded and "
    "instantiated only on the first call to generate(), then cached in instance variables for "
    "subsequent calls. This avoids a ~30 s startup penalty when the model is not actually needed "
    "(e.g., during unit tests)."
)
para("The five strategies and their key parameters are:")
doc.add_paragraph()
add_table(
    ["Strategy", "Method", "Key Parameters", "Score"],
    [
        ["Beam Search",        "_run_beam",         "num_beams=5, max_new_tokens=50",             "Model log-probability"],
        ["Diverse Beam",       "_run_diverse_beam", "num_beams=6, num_return_sequences=6",         "Model log-probability"],
        ["Top-k Sampling",     "_run_topk",         "top_k=50, do_sample=True",                   "−5.0 (fixed)"],
        ["Top-p Sampling",     "_run_topp",         "top_p=0.9, do_sample=True",                  "−5.0 (fixed)"],
        ["Temperature",        "_run_temperature",  "temperature=1.3, do_sample=True",             "−5.0 (fixed)"],
    ]
)
doc.add_paragraph()
para(
    "Sampling-based strategies receive a fixed score of −5.0 so that deterministic beam-search "
    "results always rank higher, while still appearing in the output when fewer than n unique "
    "captions are available from the deterministic strategies alone. A retry loop increases the "
    "temperature by 0.2 (up to three times) if the number of unique captions falls below the "
    "requested count."
)
doc.add_paragraph()

heading("4.3  Deduplication and Ranking", level=2)
para(
    "After collecting all candidate captions, the pipeline removes near-duplicates using Jaccard "
    "similarity on word sets. Two captions are considered duplicates if their Jaccard similarity "
    "exceeds a configurable threshold (default 0.85) or if they are identical after case folding. "
    "The remaining unique captions are sorted by score in descending order, and the top n are "
    "returned."
)
doc.add_paragraph()

heading("4.4  Gemini Flash Refinement", level=2)
para(
    "The refinement module sends all n captions as a numbered list to the gemini-2.0-flash model "
    "via the google-generativeai SDK. The prompt instructs the model to improve grammar, "
    "naturalness, and fluency while preserving the original meaning. The module handles three "
    "failure modes gracefully:"
)
bullet("No API key configured — returns the original captions unchanged.")
bullet("google-generativeai not installed — returns the original captions unchanged.")
bullet("Any API or network exception — logs a warning and returns the original captions.")
para(
    "The original text is always preserved in CaptionResult.text alongside the refined text in "
    "CaptionResult.refined_text, so consumers can choose which to display."
)
doc.add_paragraph()

heading("4.5  Export and Evaluation", level=2)
para("Captions can be exported to three formats via export_captions():")
bullet("TXT — one line per caption using refined_text when available, otherwise text.")
bullet("CSV — tabular format with columns: strategy, score, text, refined_text.")
bullet("JSON — list of dictionaries, one per caption, with all fields.")
para("The compute_metrics() function evaluates a list of hypotheses against a reference string:")
bullet("BLEU-4: sentence-level 4-gram BLEU with NLTK SmoothingFunction.method1.")
bullet("ROUGE-L: longest common subsequence F1 from the rouge-score library.")
bullet("METEOR: alignment-based score with stemming and synonym matching via NLTK.")
bullet("CIDEr: custom TF-IDF cosine similarity implementation to avoid heavy dependencies.")
doc.add_paragraph()

# ══════════════════════════════════════════════════════════════════════════════
# 5. USER INTERFACES
# ══════════════════════════════════════════════════════════════════════════════
heading("5. User Interfaces")

heading("5.1  Gradio Web Interface", level=2)
para(
    "The Gradio interface is built with gr.Blocks and provides a two-column layout. The left "
    "column contains an image upload component, a Gemini refinement toggle (disabled when no "
    "API key is detected), and a 'Generate Captions' button. The right column displays five "
    "caption text boxes and a download button that becomes visible after generation. The "
    "CaptionGenerator instance is created at module level for fast subsequent calls. "
    "Launch with:"
)
code_p = doc.add_paragraph()
code_p.paragraph_format.left_indent = Inches(0.5)
run = code_p.add_run("python gradio_app.py")
run.font.name = "Courier New"
run.font.size = Pt(10)
para("The interface is then available at http://127.0.0.1:7860.")
doc.add_paragraph()

heading("5.2  Command-Line Interface", level=2)
para("The CLI (app.py) uses argparse and exposes four optional flags:")
doc.add_paragraph()
add_table(
    ["Flag", "Type", "Description"],
    [
        ["--count N",       "int",          "Number of captions to generate (default: 5)"],
        ["--refine",        "flag",         "Enable Gemini Flash refinement"],
        ["--export FORMAT", "txt/csv/json", "Save captions to outputs/ directory"],
        ["--evaluate REF",  "Path",         "Reference caption file for metric computation"],
    ]
)
doc.add_paragraph()
para(
    "All exceptions are caught at the top level, printed to stderr, and result in exit code 1, "
    "making the CLI safe to use in shell pipelines."
)
doc.add_paragraph()

# ══════════════════════════════════════════════════════════════════════════════
# 6. TESTING
# ══════════════════════════════════════════════════════════════════════════════
heading("6. Testing")
para(
    "The project follows Test-Driven Development (TDD): tests are written before the "
    "implementation for every module. The test suite comprises 46 tests across four files:"
)
doc.add_paragraph()
add_table(
    ["Test File", "Tests", "Type", "Description"],
    [
        ["test_preprocessing.py",    "11", "Unit",        "Image loading, resizing, colour conversion, error cases"],
        ["test_utils.py",            "23", "Unit",        "Jaccard, dedup, ranking, export (TXT/CSV/JSON), all 4 metrics"],
        ["test_refinement.py",       " 6", "Unit/Mocked", "Gemini API mocked with unittest.mock; no API key needed"],
        ["test_caption_generator.py"," 6", "Integration", "Real BLIP-base model, real image, end-to-end pipeline"],
    ]
)
doc.add_paragraph()
para(
    "The integration tests use a module-scoped pytest fixture to load the model once per test "
    "session, reducing the total test runtime. The model is cached in models/ after the first "
    "run, so subsequent test runs complete in approximately 100 seconds."
)
doc.add_paragraph()

# ══════════════════════════════════════════════════════════════════════════════
# 7. RESULTS AND PERFORMANCE
# ══════════════════════════════════════════════════════════════════════════════
heading("7. Results and Performance")
para(
    "All 46 tests pass. The following table summarises the measured performance on an Intel i7 "
    "CPU (no GPU):"
)
doc.add_paragraph()
add_table(
    ["Operation", "Time"],
    [
        ["Model load — first run (cold, includes download)", "~10–15 min (990 MB)"],
        ["Model load — warm (cached weights)",              "~8–12 s"],
        ["Beam search (1 caption)",                         "~5–8 s"],
        ["Diverse beam search (6 captions)",                "~18–25 s"],
        ["Top-k / Top-p / Temperature (1 caption each)",   "~3–6 s each"],
        ["Full pipeline — 5 unique captions",              "~35–55 s"],
        ["Gemini Flash refinement (API call)",              "+1–3 s"],
    ]
)
doc.add_paragraph()
para(
    "The deduplication step reliably filters near-duplicate outputs from the diverse beam and "
    "sampling strategies. In all test runs with a solid-colour synthetic image (a worst case "
    "for diversity), the retry loop ensured exactly 5 unique captions were returned."
)
doc.add_paragraph()

# ══════════════════════════════════════════════════════════════════════════════
# 8. CONCLUSION
# ══════════════════════════════════════════════════════════════════════════════
heading("8. Conclusion")
para(
    "This project demonstrates that high-quality, diverse image captioning is achievable on "
    "commodity CPU hardware without GPU acceleration. By combining five decoding strategies, "
    "Jaccard-based deduplication, and an optional LLM refinement step, the system consistently "
    "delivers at least five unique, fluent captions per image. The modular architecture ensures "
    "that individual components can be upgraded or replaced independently — for example, "
    "swapping BLIP-base for a larger model, or replacing Gemini Flash with a locally hosted LLM."
)
para(
    "Future work could explore batched inference to reduce per-image latency, integration with "
    "a vector database for caption-based image retrieval, and a Hugging Face Spaces deployment "
    "for zero-configuration public access."
)
doc.add_paragraph()

# ══════════════════════════════════════════════════════════════════════════════
# 9. REFERENCES
# ══════════════════════════════════════════════════════════════════════════════
heading("9. References")
refs = [
    "Li, J., Li, D., Xiong, C., & Hoi, S. (2022). BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation. ICML 2022.",
    "Wolf, T. et al. (2020). Transformers: State-of-the-Art Natural Language Processing. EMNLP 2020.",
    "Papineni, K. et al. (2002). BLEU: a Method for Automatic Evaluation of Machine Translation. ACL 2002.",
    "Lin, C.-Y. (2004). ROUGE: A Package for Automatic Evaluation of Summaries. ACL Workshop 2004.",
    "Banerjee, S., & Lavie, A. (2005). METEOR: An Automatic Metric for MT Evaluation. ACL Workshop 2005.",
    "Vedantam, R., Zitnick, C. L., & Parikh, D. (2015). CIDEr: Consensus-based Image Description Evaluation. CVPR 2015.",
    "Google DeepMind. (2024). Gemini: A Family of Highly Capable Multimodal Models.",
    "Radford, A. et al. (2021). Learning Transferable Visual Models From Natural Language Supervision. ICML 2021.",
]
for i, ref in enumerate(refs, 1):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.3)
    p.paragraph_format.first_line_indent = Inches(-0.3)
    run = p.add_run(f"[{i}]  {ref}")
    run.font.size = Pt(10)

doc.save("Image_Caption_Generation_Report.docx")
print("Saved: Image_Caption_Generation_Report.docx")
