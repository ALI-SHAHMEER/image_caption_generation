"""
Image Caption Generation — Presentation Builder
Theme: Dark Tech (charcoal bg, cyan accents, white text)
Includes architecture diagram and pipeline flowchart.
"""
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt
import copy

# ── Palette ────────────────────────────────────────────────────────────────
BG          = RGBColor(0x12, 0x17, 0x26)   # near-black navy
PANEL       = RGBColor(0x1E, 0x27, 0x3E)   # dark card
BORDER      = RGBColor(0x2A, 0x3A, 0x5C)   # subtle border
CYAN        = RGBColor(0x00, 0xD4, 0xFF)   # primary accent
TEAL        = RGBColor(0x00, 0xB4, 0xA0)   # secondary accent
PURPLE      = RGBColor(0x7C, 0x5C, 0xD8)   # tertiary accent
ORANGE      = RGBColor(0xFF, 0x8C, 0x00)   # highlight
GREEN       = RGBColor(0x2E, 0xCC, 0x71)   # success
RED_SOFT    = RGBColor(0xFF, 0x5C, 0x5C)   # warning
WHITE       = RGBColor(0xFF, 0xFF, 0xFF)
LIGHT       = RGBColor(0xC8, 0xD6, 0xE5)   # body text
DIM         = RGBColor(0x70, 0x85, 0xA0)   # muted text

MEMBERS = ["Ali Shahmeer", "Shaheer Ahmed", "Wahaj Ali", "Muhammad Hamza"]

# ── Helpers ────────────────────────────────────────────────────────────────
def set_bg(slide, color: RGBColor):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color

def rect(slide, left, top, width, height, fill, line_color=None, line_width=Pt(0)):
    from pptx.util import Pt as _Pt
    shape = slide.shapes.add_shape(
        1, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    if line_color:
        shape.line.color.rgb = line_color
        shape.line.width = line_width
    else:
        shape.line.fill.background()
    return shape

def rounded_rect(slide, left, top, width, height, fill, line_color=None, line_width=Pt(1.5), radius=0.05):
    shape = slide.shapes.add_shape(
        5,  # ROUNDED_RECTANGLE
        Inches(left), Inches(top), Inches(width), Inches(height)
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    if line_color:
        shape.line.color.rgb = line_color
        shape.line.width = line_width
    else:
        shape.line.fill.background()
    # set corner radius
    adj = shape.adjustments
    try:
        adj[0] = radius
    except Exception:
        pass
    return shape

def txt(slide, text, left, top, width, height,
        size=14, bold=False, color=WHITE, align=PP_ALIGN.LEFT, wrap=True, italic=False):
    tb = slide.shapes.add_textbox(
        Inches(left), Inches(top), Inches(width), Inches(height)
    )
    tf = tb.text_frame
    tf.word_wrap = wrap
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    return tb

def arrow_right(slide, left, top, width=0.5, height=0.18, color=CYAN):
    """Thin horizontal arrow pointing right."""
    shape = slide.shapes.add_shape(
        13,  # RIGHT_ARROW
        Inches(left), Inches(top), Inches(width), Inches(height)
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()
    return shape

def arrow_down(slide, left, top, width=0.18, height=0.4, color=CYAN):
    shape = slide.shapes.add_shape(
        36,  # DOWN_ARROW
        Inches(left), Inches(top), Inches(width), Inches(height)
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()
    return shape

def slide_header(slide, title, subtitle=None):
    """Standard dark-theme slide header."""
    set_bg(slide, BG)
    # top bar gradient simulation
    rect(slide, 0, 0, 10, 0.06, CYAN)
    rect(slide, 0, 0.06, 10, 0.04, TEAL)
    # title
    txt(slide, title, 0.35, 0.18, 9.3, 0.65,
        size=30, bold=True, color=WHITE, align=PP_ALIGN.LEFT)
    if subtitle:
        txt(slide, subtitle, 0.35, 0.82, 9.3, 0.3,
            size=12, color=CYAN, italic=True)
    # thin divider
    rect(slide, 0.35, 1.08, 9.3, 0.025, CYAN)

def card(slide, left, top, width, height, title=None, title_color=CYAN):
    """Dark panel card with optional title bar."""
    rounded_rect(slide, left, top, width, height, PANEL, BORDER, Pt(1))
    if title:
        rect(slide, left, top, width, 0.32, title_color)
        txt(slide, title, left + 0.12, top + 0.04, width - 0.2, 0.28,
            size=11, bold=True, color=WHITE)

# ══════════════════════════════════════════════════════════════════════════════
prs = Presentation()
prs.slide_width  = Inches(13.33)
prs.slide_height = Inches(7.5)

BLANK = prs.slide_layouts[6]

# ── Slide 1: Title ────────────────────────────────────────────────────────────
s = prs.slides.add_slide(BLANK)
set_bg(s, BG)

# Background geometric decoration
rect(s, 0, 0, 13.33, 7.5, BG)
rect(s, 8.5, 0, 4.83, 7.5, PANEL)      # right panel
rect(s, 8.48, 0, 0.05, 7.5, CYAN)      # accent line

# Top & bottom bars
rect(s, 0, 0, 13.33, 0.07, CYAN)
rect(s, 0, 7.43, 13.33, 0.07, TEAL)

# Decorative circles (using rounded rects approximation)
for cx, cy, sz, col in [
    (9.5, 1.2, 1.8, BORDER),
    (11.2, 3.8, 2.5, BORDER),
    (9.0, 5.5, 1.2, BORDER),
]:
    rounded_rect(s, cx, cy, sz, sz, col)

# Tag
rounded_rect(s, 0.5, 0.45, 2.4, 0.42, CYAN)
txt(s, "AI PROJECT  2026", 0.55, 0.47, 2.3, 0.38, size=10, bold=True, color=BG)

# Main title
txt(s, "Image Caption", 0.5, 1.1, 8.0, 1.1, size=54, bold=True, color=WHITE)
txt(s, "Generation", 0.5, 2.05, 8.0, 1.0, size=54, bold=True, color=CYAN)

# Subtitle
txt(s, "Diverse automatic captions for any image using\n"
       "BLIP-base · Gemini Flash · Gradio Web UI",
    0.5, 3.2, 7.5, 0.9, size=16, color=LIGHT, italic=True)

# Divider
rect(s, 0.5, 4.25, 4.0, 0.04, TEAL)

# Members label
txt(s, "GROUP MEMBERS", 0.5, 4.45, 3.5, 0.3, size=9, bold=True, color=DIM)

for i, name in enumerate(MEMBERS):
    col_x = 0.5 + (i % 2) * 3.8
    col_y = 4.85 + (i // 2) * 0.52
    rounded_rect(s, col_x, col_y, 3.5, 0.42, BORDER)
    txt(s, f"▸  {name}", col_x + 0.15, col_y + 0.06, 3.3, 0.32, size=12, color=LIGHT)

# ── Slide 2: Problem Statement ────────────────────────────────────────────────
s = prs.slides.add_slide(BLANK)
slide_header(s, "Problem Statement", "What problem are we solving?")

items = [
    (CYAN,   "Manual captioning",      "Writing image descriptions by hand is time-consuming and inconsistent across annotators."),
    (TEAL,   "Single-caption tools",   "Most tools generate only one caption — missing diversity needed for accessibility & retrieval."),
    (PURPLE, "GPU dependency",         "State-of-the-art models like BLIP-2 require GPU hardware, limiting accessibility."),
    (ORANGE, "No evaluation support",  "Existing tools rarely include BLEU/ROUGE/METEOR/CIDEr scoring out of the box."),
    (GREEN,  "Our solution",           "CPU-friendly, ≥5 diverse captions, optional LLM refinement, full export & evaluation support."),
]
for i, (col, label, desc) in enumerate(items):
    y = 1.25 + i * 1.1
    rounded_rect(s, 0.35, y, 12.6, 0.92, PANEL, col, Pt(1.5))
    rect(s, 0.35, y, 0.18, 0.92, col)
    txt(s, label, 0.7,  y + 0.1, 2.8, 0.35, size=13, bold=True, color=col)
    txt(s, desc,  0.7,  y + 0.45, 12.0, 0.42, size=12, color=LIGHT)

# ── Slide 3: System Architecture Diagram ──────────────────────────────────────
s = prs.slides.add_slide(BLANK)
slide_header(s, "System Architecture", "Modular monolith — each module has one responsibility")

# Layer labels on left
layer_labels = ["Interface", "Core", "Support", "Config"]
layer_colors = [CYAN, TEAL, PURPLE, ORANGE]
layer_ys     = [1.25, 2.55, 3.85, 5.2]
for label, col, y in zip(layer_labels, layer_colors, layer_ys):
    rounded_rect(s, 0.2, y, 1.0, 0.72, PANEL, col, Pt(1.5))
    txt(s, label, 0.22, y + 0.18, 0.96, 0.38, size=10, bold=True, color=col, align=PP_ALIGN.CENTER)

# --- Interface layer ---
for x, lbl, col in [(1.5, "gradio_app.py", CYAN), (6.0, "app.py  (CLI)", CYAN)]:
    rounded_rect(s, x, 1.25, 3.5, 0.72, PANEL, col, Pt(1.5))
    txt(s, lbl, x + 0.15, 1.38, 3.2, 0.42, size=13, bold=True, color=col)

# --- Core layer ---
rounded_rect(s, 1.5, 2.55, 3.5, 0.72, PANEL, TEAL, Pt(1.5))
txt(s, "caption_generator.py", 1.65, 2.68, 3.2, 0.42, size=13, bold=True, color=TEAL)

rounded_rect(s, 5.3, 2.55, 4.2, 0.72, PANEL, TEAL, Pt(1.5))
txt(s, "refinement.py", 5.45, 2.68, 3.9, 0.27, size=13, bold=True, color=TEAL)
txt(s, "Gemini Flash", 5.45, 2.95, 3.9, 0.27, size=10, color=DIM)

# --- Support layer ---
for x, lbl, col in [
    (1.5,  "preprocessing.py", PURPLE),
    (5.3,  "utils.py",         PURPLE),
    (9.3,  "sample_images/",   PURPLE),
]:
    w = 3.5 if x < 9 else 3.8
    rounded_rect(s, x, 3.85, w, 0.72, PANEL, col, Pt(1.5))
    txt(s, lbl, x + 0.15, 3.98, w - 0.2, 0.42, size=13, bold=True, color=col)

# --- Config layer ---
rounded_rect(s, 1.5, 5.2, 11.6, 0.72, PANEL, ORANGE, Pt(1.5))
txt(s, "config.py  —  all constants · env-var reads · model paths · generation params",
    1.7, 5.33, 11.2, 0.42, size=13, bold=True, color=ORANGE)

# Vertical arrows (interface → core)
for x in [3.0, 7.5]:
    arrow_down(s, x, 1.99, 0.22, 0.54, CYAN)

# Vertical arrows (core → support)
for x in [3.0, 6.8]:
    arrow_down(s, x, 3.29, 0.22, 0.54, TEAL)

# Vertical arrows (support → config)
for x in [3.0, 6.8, 10.8]:
    arrow_down(s, x, 4.59, 0.22, 0.54, PURPLE)

# CaptionResult label
txt(s, "CaptionResult flows through all layers", 1.5, 6.1, 11.6, 0.3,
    size=10, color=DIM, italic=True, align=PP_ALIGN.CENTER)

# ── Slide 4: How It Works — Pipeline Flowchart ────────────────────────────────
s = prs.slides.add_slide(BLANK)
slide_header(s, "How It Works", "End-to-end pipeline from image to caption")

steps = [
    (CYAN,   "1",  "Input Image",        "JPG / PNG / WEBP\nfile, bytes, or PIL"),
    (TEAL,   "2",  "Preprocessing",      "Resize · RGB convert\nvalidate ≥ 32 px"),
    (PURPLE, "3",  "5 Strategies",       "Beam · Div.Beam\nTop-k · Top-p · Temp"),
    (ORANGE, "4",  "Deduplication",      "Jaccard similarity\nthreshold = 0.85"),
    (GREEN,  "5",  "Ranking",            "Sort by confidence\nscore descending"),
    (CYAN,   "6",  "Refinement",         "Gemini Flash\n(optional)"),
    (TEAL,   "7",  "Output",             "≥5 captions\nExport + Metrics"),
]

box_w = 1.55
box_h = 1.3
gap   = 0.18
start_x = 0.35
y_top = 1.35

for i, (col, num, title, desc) in enumerate(steps):
    x = start_x + i * (box_w + gap)

    # Card
    rounded_rect(s, x, y_top, box_w, box_h, PANEL, col, Pt(2))

    # Number badge
    rounded_rect(s, x + 0.05, y_top + 0.05, 0.38, 0.38, col)
    txt(s, num, x + 0.05, y_top + 0.06, 0.38, 0.32,
        size=14, bold=True, color=BG, align=PP_ALIGN.CENTER)

    # Title
    txt(s, title, x + 0.08, y_top + 0.46, box_w - 0.12, 0.36,
        size=12, bold=True, color=col, align=PP_ALIGN.CENTER)

    # Description
    txt(s, desc, x + 0.08, y_top + 0.83, box_w - 0.1, 0.44,
        size=9, color=LIGHT, align=PP_ALIGN.CENTER)

    # Arrow to next box
    if i < len(steps) - 1:
        arrow_right(s, x + box_w + 0.02, y_top + box_h / 2 - 0.09, gap + 0.02, 0.18, col)

# Retry loop annotation
rect(s, 7.0, 2.9, 6.2, 0.04, ORANGE)
txt(s, "↺  retry loop: if < n unique captions, increase temperature and re-run strategy 3",
    5.8, 3.0, 7.4, 0.32, size=9.5, color=ORANGE, italic=True)

# Bottom note
rounded_rect(s, 0.35, 4.9, 12.6, 0.72, PANEL, DIM, Pt(1))
txt(s, "📌  Model is lazy-loaded on first call and cached in memory — "
       "subsequent calls skip the ~10 s load time.",
    0.6, 5.0, 12.1, 0.52, size=11, color=LIGHT)

# ── Slide 5: BLIP-base Model ──────────────────────────────────────────────────
s = prs.slides.add_slide(BLANK)
slide_header(s, "Model Selection — Why BLIP-base?", "Salesforce/blip-image-captioning-base")

# Comparison table header
cols_x = [0.35, 3.0, 5.2, 7.1, 8.9, 10.5]
col_labels = ["Model", "CPU Speed", "Size", "Quality", "GPU?", "Selected"]
for i, (x, lbl) in enumerate(zip(cols_x, col_labels)):
    w = cols_x[i+1] - x - 0.05 if i < len(cols_x)-1 else 2.5
    rect(s, x, 1.25, w, 0.38, CYAN)
    txt(s, lbl, x + 0.08, 1.28, w - 0.1, 0.32, size=11, bold=True, color=BG)

rows = [
    ("BLIP-base",      "~5–15 s", "990 MB", "★★★★",  "No",  "✅", CYAN),
    ("GIT-base",       "~5–12 s", "760 MB", "★★★☆",  "No",  "—",  DIM),
    ("ViT-GPT2",       "~8–20 s", "1.5 GB", "★★★☆",  "No",  "—",  DIM),
    ("BLIP-2",         "Too slow","8 GB+",  "★★★★★", "Yes", "—",  DIM),
    ("Florence-2",     "Too slow","8 GB+",  "★★★★★", "Yes", "—",  DIM),
]
for r, (model, speed, size, qual, gpu, sel, row_col) in enumerate(rows):
    bg_col = PANEL if r % 2 == 0 else BG
    y = 1.65 + r * 0.6
    rect(s, 0.35, y, 12.65, 0.58, bg_col)
    vals = [model, speed, size, qual, gpu, sel]
    for i, (x, val) in enumerate(zip(cols_x, vals)):
        w = cols_x[i+1] - x - 0.05 if i < len(cols_x)-1 else 2.5
        c = row_col if i == 0 else (GREEN if val == "✅" else LIGHT)
        txt(s, val, x + 0.08, y + 0.12, w, 0.36, size=11, color=c, bold=(i==0))

# Key reasons
txt(s, "Why BLIP-base wins on CPU:", 0.35, 4.73, 5.5, 0.3, size=12, bold=True, color=CYAN)
for x2, note in [
    (0.35, "Best quality/speed ratio on CPU — ~35–55 s for 5 captions"),
    (0.35, "Native HuggingFace support for all 5 decoding strategies"),
    (0.35, "Model cached after first download — no repeated 990 MB pulls"),
]:
    p = s.shapes.add_textbox(Inches(x2), Inches(5.1), Inches(12.6), Inches(0.32))
    tf = p.text_frame
    run = tf.paragraphs[0].add_run()
    run.text = f"▸  {note}"
    run.font.size = Pt(11)
    run.font.color.rgb = LIGHT
    # move y down next iteration – workaround: just stack them
    p.top += int(Inches(0.35) * list([0.35, 0.35, 0.35]).index(x2)) if False else 0

# Re-add properly stacked
for s_shapes in list(s.shapes)[-3:]:
    pass  # already added

# Redo key reasons properly
for s2_shape in [shp for shp in s.shapes if shp.has_text_frame and "▸" in shp.text_frame.text]:
    s.shapes._spTree.remove(s2_shape._element)

for idx, note in enumerate([
    "Best quality / speed ratio on CPU — ~35–55 s for 5 captions",
    "Native HuggingFace Transformers support for all 5 decoding strategies",
    "Model cached after first download — no repeated 990 MB pulls",
]):
    tb = s.shapes.add_textbox(Inches(0.35), Inches(5.12 + idx * 0.38), Inches(12.6), Inches(0.35))
    tf = tb.text_frame
    run = tf.paragraphs[0].add_run()
    run.text = f"▸  {note}"
    run.font.size = Pt(11)
    run.font.color.rgb = LIGHT

# ── Slide 6: Five Decoding Strategies ────────────────────────────────────────
s = prs.slides.add_slide(BLANK)
slide_header(s, "Five Decoding Strategies", "Diversity through multiple generation approaches")

strategies = [
    (CYAN,   "Beam Search",         "num_beams=5\nmax_new_tokens=50",
             "Deterministic. Finds the highest-probability sequence. Highest confidence score. Always runs first."),
    (TEAL,   "Diverse Beam",        "num_beams=6\nnum_return_sequences=6",
             "Returns 6 sequences from multi-beam search. Avoids near-duplicate outputs from standard beam."),
    (PURPLE, "Top-k Sampling",      "top_k=50\ndo_sample=True",
             "Samples from the top 50 tokens at each step. Adds lexical variety with controlled randomness."),
    (ORANGE, "Top-p (Nucleus)",     "top_p=0.9\ndo_sample=True",
             "Dynamic vocabulary cutoff — includes tokens whose cumulative probability ≥ 0.9."),
    (GREEN,  "Temperature",         "temperature=1.3\ndo_sample=True",
             "Scales the probability distribution. Higher T = more diverse. Used in retry loop."),
]

for i, (col, name, params, desc) in enumerate(strategies):
    row = i // 3
    col_n = i % 3
    x = 0.35 + col_n * 4.32
    y = 1.25 + row * 2.8

    if i == 3:  # bottom row — center the two cards
        x = 0.35 + col_n * 4.32
    if i == 4:
        x = 0.35 + 1 * 4.32

    rounded_rect(s, x, y, 4.1, 2.55, PANEL, col, Pt(2))
    rect(s, x, y, 4.1, 0.42, col)
    txt(s, name, x + 0.15, y + 0.06, 3.8, 0.32, size=13, bold=True, color=BG)

    # Params badge
    rounded_rect(s, x + 0.12, y + 0.55, 1.6, 0.72, BG)
    txt(s, params, x + 0.18, y + 0.6, 1.5, 0.65, size=9, color=col, align=PP_ALIGN.CENTER)

    # Description
    txt(s, desc, x + 1.85, y + 0.55, 2.1, 1.0, size=10, color=LIGHT)

    # Score indicator
    score_lbl = "model score" if col in (CYAN, TEAL) else "−5.0 (fixed)"
    score_col  = CYAN if col in (CYAN, TEAL) else DIM
    txt(s, f"Score: {score_lbl}", x + 0.12, y + 1.4, 3.8, 0.28,
        size=9, color=score_col, italic=True)

    # Strategy tag
    tag = "deterministic" if col in (CYAN, TEAL) else "stochastic"
    txt(s, tag, x + 0.12, y + 2.2, 3.8, 0.25, size=9, color=DIM, italic=True)

# retry note
rounded_rect(s, 0.35, 6.95, 12.6, 0.42, PANEL, ORANGE, Pt(1))
txt(s, "♻  Retry loop — if < n unique captions after dedup, "
       "temperature increases by 0.2 and strategy 5 reruns (max 3 attempts)",
    0.55, 7.0, 12.1, 0.32, size=10, color=ORANGE)

# ── Slide 7: Caption Pipeline Deep Dive ──────────────────────────────────────
s = prs.slides.add_slide(BLANK)
slide_header(s, "Caption Pipeline — Deep Dive", "From raw image to ranked unique captions")

stages = [
    (CYAN,   "Load & Validate",
             ["Accept: path / bytes / PIL Image",
              "Reject unsupported extensions",
              "Min size: 32 × 32 px"]),
    (TEAL,   "Preprocess",
             ["Convert RGBA/P → RGB",
              "Resize longest side → 384 px",
              "Preserve aspect ratio (LANCZOS)"]),
    (PURPLE, "Run 5 Strategies",
             ["Collect up to 13 candidates",
              "beam=1, div_beam=6,",
              "topk=topp=temp=1 each"]),
    (ORANGE, "Deduplicate",
             ["Jaccard on word sets",
              "Exact match (case-fold)",
              "Threshold = 0.85"]),
    (GREEN,  "Rank & Slice",
             ["Sort by score descending",
              "Beam > Div Beam > Sampling",
              "Return top n results"]),
]

box_w = 2.3
y_start = 1.28
for i, (col, title, points) in enumerate(stages):
    x = 0.3 + i * (box_w + 0.3)
    rounded_rect(s, x, y_start, box_w, 3.6, PANEL, col, Pt(2))
    rect(s, x, y_start, box_w, 0.42, col)
    txt(s, title, x + 0.12, y_start + 0.06, box_w - 0.2, 0.32,
        size=12, bold=True, color=BG)
    for j, pt in enumerate(points):
        txt(s, f"• {pt}", x + 0.12, y_start + 0.56 + j * 0.52, box_w - 0.2, 0.46,
            size=10, color=LIGHT)

    if i < len(stages) - 1:
        arrow_right(s, x + box_w + 0.02, y_start + 1.7, 0.27, 0.2, col)

# Output section
rounded_rect(s, 0.3, 5.1, 12.7, 1.2, PANEL, GREEN, Pt(2))
rect(s, 0.3, 5.1, 12.7, 0.38, GREEN)
txt(s, "Output — CaptionResult objects", 0.5, 5.13, 12.3, 0.3, size=12, bold=True, color=BG)
output_items = [
    ("text",         "Raw model output string",  LIGHT),
    ("score",        "Log-probability or −5.0",   LIGHT),
    ("strategy",     "beam_search / diverse_beam / topk_sampling …", LIGHT),
    ("refined_text", "Gemini-polished text (optional)",  CYAN),
]
for k, (field, desc, col2) in enumerate(output_items):
    cx = 0.5 + k * 3.15
    txt(s, field,  cx, 5.56, 3.0, 0.28, size=10, bold=True, color=CYAN)
    txt(s, desc,   cx, 5.82, 3.0, 0.36, size=9,  color=col2)

# ── Slide 8: Gemini Flash Refinement ─────────────────────────────────────────
s = prs.slides.add_slide(BLANK)
slide_header(s, "Gemini Flash Refinement", "Optional LLM polish — no retraining required")

# Flow diagram
boxes = [
    (0.4,  2.2, "n captions\n(CaptionResult list)",  PANEL, CYAN),
    (3.2,  2.2, "Build numbered\nprompt string",       PANEL, TEAL),
    (6.0,  2.2, "gemini-2.0-flash\nAPI call",          PANEL, PURPLE),
    (8.8,  2.2, "Parse response\nstrip numbering",     PANEL, ORANGE),
    (11.6, 2.2, "Return captions\n+ refined_text",     PANEL, GREEN),
]
for x, y, label, bg, col in boxes:
    rounded_rect(s, x, y, 2.5, 1.1, bg, col, Pt(2))
    txt(s, label, x + 0.12, y + 0.18, 2.28, 0.78, size=11, color=col, align=PP_ALIGN.CENTER)
    if x < 11.6:
        arrow_right(s, x + 2.52, y + 0.46, 0.26, 0.18, col)

# Prompt example
rounded_rect(s, 0.4, 3.6, 7.0, 2.1, PANEL, TEAL, Pt(1.5))
txt(s, "Prompt Template", 0.6, 3.65, 4.0, 0.3, size=11, bold=True, color=TEAL)
prompt_txt = (
    'You are a caption editor. Improve grammar,\n'
    'naturalness, and fluency. Keep the meaning.\n'
    'Return exactly one improved sentence per caption.\n\n'
    '1. a cat sit on mat\n'
    '2. dog run park fast'
)
txt(s, prompt_txt, 0.6, 4.0, 6.6, 1.6, size=10, color=LIGHT)

# Response example
rounded_rect(s, 7.7, 3.6, 5.3, 2.1, PANEL, GREEN, Pt(1.5))
txt(s, "Gemini Response", 7.9, 3.65, 4.0, 0.3, size=11, bold=True, color=GREEN)
response_txt = (
    '1. A cat sits comfortably on a mat.\n'
    '2. A dog runs energetically through the park.'
)
txt(s, response_txt, 7.9, 4.0, 4.9, 0.9, size=10, color=LIGHT)

# Fallback cases
txt(s, "Graceful fallback — returns original captions unchanged when:", 0.4, 5.9, 12.7, 0.3,
    size=11, bold=True, color=ORANGE)
for i, case in enumerate([
    "GEMINI_API_KEY not set",
    "google-generativeai not installed",
    "Any API / network exception"
]):
    rounded_rect(s, 0.4 + i * 4.3, 6.3, 4.1, 0.56, PANEL, ORANGE, Pt(1))
    txt(s, f"⚠  {case}", 0.6 + i * 4.3, 6.38, 3.9, 0.4, size=10, color=ORANGE)

# ── Slide 9: Evaluation Metrics ───────────────────────────────────────────────
s = prs.slides.add_slide(BLANK)
slide_header(s, "Evaluation Metrics", "BLEU-4 · ROUGE-L · METEOR · CIDEr")

metrics = [
    (CYAN,   "BLEU-4",   "Bilingual Evaluation\nUnderstudy",
             "4-gram precision with brevity penalty.\nMeasures n-gram overlap between hypothesis and reference.",
             "NLTK sentence_bleu\n+ SmoothingFunction.method1"),
    (TEAL,   "ROUGE-L",  "Recall-Oriented Understudy\nfor Gisting Evaluation",
             "Longest Common Subsequence F1.\nBalances precision and recall of word sequences.",
             "rouge-score library\nRougeScorer(['rougeL'])"),
    (PURPLE, "METEOR",   "Metric for Evaluation of\nTranslation with Explicit ORdering",
             "Alignment-based score with stemming\nand synonym matching. More robust than BLEU.",
             "NLTK meteor_score\nRequires wordnet corpus"),
    (GREEN,  "CIDEr",    "Consensus-based Image\nDescription Evaluation",
             "TF-IDF cosine similarity between\nhypothesis and reference vectors.",
             "Custom implementation\n(no heavy pycocoevalcap)"),
]
for i, (col, name, full, desc, impl) in enumerate(metrics):
    x = 0.3 + i * 3.25
    rounded_rect(s, x, 1.25, 3.05, 5.5, PANEL, col, Pt(2))
    rect(s, x, 1.25, 3.05, 0.42, col)
    txt(s, name, x + 0.12, 1.28, 2.85, 0.34, size=14, bold=True, color=BG)
    txt(s, full, x + 0.12, 1.72, 2.85, 0.72, size=9, color=col, italic=True)
    rect(s, x + 0.12, 2.5, 2.82, 0.03, BORDER)
    txt(s, desc, x + 0.12, 2.6, 2.85, 1.0, size=10, color=LIGHT)
    rounded_rect(s, x + 0.12, 3.7, 2.82, 0.86, BG)
    txt(s, "Implementation", x + 0.22, 3.73, 2.6, 0.24, size=8, bold=True, color=DIM)
    txt(s, impl, x + 0.22, 3.97, 2.6, 0.56, size=9, color=col)

# Bottom note
rounded_rect(s, 0.3, 6.95, 12.7, 0.42, PANEL, DIM, Pt(1))
txt(s, "All four metrics are averaged across the n generated captions vs a single reference string. "
       "Scores range from 0.0 (no match) to 1.0 (perfect match).",
    0.5, 7.0, 12.3, 0.32, size=10, color=LIGHT)

# ── Slide 10: Gradio UI ───────────────────────────────────────────────────────
s = prs.slides.add_slide(BLANK)
slide_header(s, "Gradio Web Interface", "python gradio_app.py  →  http://127.0.0.1:7860")

# Layout wireframe
rounded_rect(s, 0.35, 1.25, 12.6, 5.65, PANEL, BORDER, Pt(1))
rect(s, 0.35, 1.25, 12.6, 0.38, BORDER)
txt(s, "  🌐  Image Caption Generator  —  127.0.0.1:7860", 0.5, 1.28, 12.3, 0.3,
    size=10, color=DIM)

# Left column
rounded_rect(s, 0.55, 1.75, 3.8, 4.75, BG, BORDER, Pt(1))
txt(s, "Upload Image", 0.75, 1.82, 3.4, 0.28, size=10, bold=True, color=DIM)
rounded_rect(s, 0.7, 2.15, 3.5, 1.6, PANEL, CYAN, Pt(1))
txt(s, "🖼  Drop image here\nor click to upload\n\nJPG · PNG · WEBP",
    0.75, 2.3, 3.4, 1.3, size=10, color=DIM, align=PP_ALIGN.CENTER)
rounded_rect(s, 0.7, 3.9, 3.5, 0.38, PANEL, TEAL, Pt(1))
txt(s, "☐  Refine with Gemini Flash", 0.85, 3.96, 3.2, 0.28, size=10, color=DIM)
rounded_rect(s, 0.7, 4.4, 3.5, 0.48, CYAN)
txt(s, "Generate Captions", 0.85, 4.5, 3.2, 0.32, size=12, bold=True,
    color=BG, align=PP_ALIGN.CENTER)

# Right column
rounded_rect(s, 4.55, 1.75, 8.2, 4.75, BG, BORDER, Pt(1))
for i in range(5):
    rounded_rect(s, 4.75, 1.85 + i * 0.86, 7.8, 0.72, PANEL, BORDER, Pt(0.5))
    txt(s, f"Caption {i+1}", 4.9, 1.9 + i * 0.86, 1.5, 0.26, size=9, bold=True, color=DIM)
    cap_texts = [
        "a blue and white background with a white frame",
        "there is a blue background with a white border",
        "a blue wall with a white square in the middle",
        "a blue and white checkered background pattern",
        "there is a light blue background with a frame",
    ]
    txt(s, cap_texts[i], 4.9, 2.13 + i * 0.86, 7.4, 0.28, size=10, color=LIGHT)

rounded_rect(s, 4.75, 6.24, 7.8, 0.38, PANEL, GREEN, Pt(1))
txt(s, "📥  Download Results (JSON)", 5.0, 6.29, 7.4, 0.28, size=10, color=GREEN)

# ── Slide 11: CLI Interface ────────────────────────────────────────────────────
s = prs.slides.add_slide(BLANK)
slide_header(s, "Command-Line Interface", "Full-featured argparse CLI — app.py")

commands = [
    ("Basic — 5 captions",          "python app.py image.jpg",                                     CYAN),
    ("Custom count",                 "python app.py image.jpg --count 7",                            TEAL),
    ("Gemini refinement",            "python app.py image.jpg --refine",                             PURPLE),
    ("Export to JSON",               "python app.py image.jpg --export json",                        ORANGE),
    ("Evaluate with reference",      "python app.py image.jpg --evaluate ref.txt",                   GREEN),
    ("All flags combined",           "python app.py image.jpg --count 7 --refine --export csv",      CYAN),
]
for i, (label, cmd, col) in enumerate(commands):
    y = 1.28 + i * 0.95
    rounded_rect(s, 0.35, y, 12.6, 0.82, PANEL, col, Pt(1.5))
    rect(s, 0.35, y, 0.15, 0.82, col)
    txt(s, label, 0.6, y + 0.06, 3.8, 0.28, size=10, bold=True, color=col)
    rounded_rect(s, 4.6, y + 0.1, 8.1, 0.6, BG)
    txt(s, f"$ {cmd}", 4.75, y + 0.16, 7.8, 0.42, size=11, color=GREEN)

# Flags table
rounded_rect(s, 0.35, 7.0, 12.6, 0.36, PANEL, DIM, Pt(0.5))
flags = ["image (positional)", "--count N", "--refine", "--export txt|csv|json", "--evaluate REF"]
for i, flag in enumerate(flags):
    txt(s, flag, 0.5 + i * 2.5, 7.05, 2.4, 0.28, size=9, color=CYAN)

# ── Slide 12: Testing ─────────────────────────────────────────────────────────
s = prs.slides.add_slide(BLANK)
slide_header(s, "Testing — TDD Throughout", "Test-Driven Development · 46 tests · all passing ✅")

test_files = [
    (CYAN,   "test_preprocessing.py", "11 tests",
             ["image loading (path / bytes / PIL)",
              "RGBA → RGB conversion",
              "resize with aspect ratio",
              "too-small image rejection",
              "unsupported format rejection"]),
    (TEAL,   "test_utils.py", "23 tests",
             ["Jaccard similarity (4 cases)",
              "deduplication (5 cases)",
              "ranking (3 cases)",
              "export TXT / CSV / JSON (6 cases)",
              "BLEU / ROUGE / METEOR / CIDEr (5 cases)"]),
    (PURPLE, "test_refinement.py", "6 tests (mocked)",
             ["no API key → no-op",
              "API key → refined_text set",
              "API exception → fallback",
              "original text preserved",
              "response parsing & padding"]),
    (ORANGE, "test_caption_generator.py", "6 integration tests",
             ["returns n captions",
              "captions are non-empty strings",
              "strategy field is valid",
              "captions are unique",
              "from file path",
              "enabled_strategies respected"]),
]
for i, (col, fname, count, points) in enumerate(test_files):
    x = 0.35 + i * 3.25
    rounded_rect(s, x, 1.25, 3.05, 5.8, PANEL, col, Pt(2))
    rect(s, x, 1.25, 3.05, 0.42, col)
    txt(s, fname,  x + 0.1, 1.28, 2.9, 0.28, size=10, bold=True, color=BG)
    rounded_rect(s, x + 1.8, 1.72, 1.1, 0.3, BG)
    txt(s, count,  x + 1.85, 1.74, 1.0, 0.26, size=10, bold=True, color=col, align=PP_ALIGN.CENTER)
    for j, pt in enumerate(points):
        txt(s, f"✓ {pt}", x + 0.1, 2.1 + j * 0.52, 2.9, 0.46, size=9.5, color=LIGHT)

rounded_rect(s, 0.35, 7.12, 12.6, 0.28, GREEN)
txt(s, "  ✅  46 / 46 tests passing  •  pytest  •  unit + integration + mocked external APIs",
    0.5, 7.15, 12.3, 0.22, size=11, bold=True, color=BG)

# ── Slide 13: Results & Performance ───────────────────────────────────────────
s = prs.slides.add_slide(BLANK)
slide_header(s, "Results & Performance", "CPU-only · Intel i7 · no GPU required")

perf_data = [
    ("Model load (cold)",  "10–15 min", "One-time download of 990 MB weights", 0.08, ORANGE),
    ("Model load (warm)",  "8–12 s",    "Subsequent runs read from local cache",   0.5,  TEAL),
    ("Beam search",        "5–8 s",     "1 caption — deterministic",               0.9,  CYAN),
    ("Diverse beam",       "18–25 s",   "6 captions — multi-sequence",             0.65, PURPLE),
    ("Top-k / Top-p / T",  "3–6 s",     "1 caption each — stochastic",             0.85, CYAN),
    ("Full pipeline",      "35–55 s",   "5 unique captions end-to-end",            0.6,  GREEN),
    ("+ Gemini refine",    "+1–3 s",    "Optional API call overhead",              0.95, TEAL),
]
for i, (op, time, note, bar_fill, col) in enumerate(perf_data):
    y = 1.25 + i * 0.84
    rounded_rect(s, 0.35, y, 12.6, 0.72, PANEL, BORDER, Pt(0.5))
    txt(s, op,   0.55, y + 0.12, 2.6, 0.46, size=12, bold=True, color=col)
    rounded_rect(s, 3.2, y + 0.15, 1.5, 0.38, BG)
    txt(s, time, 3.25, y + 0.18, 1.45, 0.3, size=12, bold=True, color=col, align=PP_ALIGN.CENTER)
    # Progress bar background
    rect(s, 5.0, y + 0.22, 6.0, 0.26, BG)
    # Filled portion
    if bar_fill > 0:
        rect(s, 5.0, y + 0.22, 6.0 * bar_fill, 0.26, col)
    txt(s, note, 11.2, y + 0.18, 1.6, 0.3, size=9, color=DIM, italic=True)

# ── Slide 14: Conclusion ──────────────────────────────────────────────────────
s = prs.slides.add_slide(BLANK)
slide_header(s, "Conclusion", "Summary & key takeaways")

points = [
    (CYAN,   "CPU-first design",     "No GPU required — runs on any modern laptop or VM with ~35–55 s per image."),
    (TEAL,   "True diversity",       "5 strategies + Jaccard deduplication guarantee unique, varied captions every time."),
    (PURPLE, "Modular & extensible", "Swap BLIP-base for any HuggingFace model, or replace Gemini with a local LLM."),
    (ORANGE, "Production-ready",     "46 passing tests, full CLI, Gradio UI, TXT/CSV/JSON export, and eval metrics."),
    (GREEN,  "Future work",          "Batch inference · vector-DB image retrieval · HuggingFace Spaces public deploy."),
]
for i, (col, title, desc) in enumerate(points):
    y = 1.28 + i * 1.1
    rounded_rect(s, 0.35, y, 12.6, 0.92, PANEL, col, Pt(2))
    rect(s, 0.35, y, 0.18, 0.92, col)
    txt(s, title, 0.7, y + 0.1, 3.0, 0.34, size=13, bold=True, color=col)
    txt(s, desc,  0.7, y + 0.47, 12.0, 0.38, size=12, color=LIGHT)

# ── Slide 15: Thank You ───────────────────────────────────────────────────────
s = prs.slides.add_slide(BLANK)
set_bg(s, BG)

rect(s, 0, 0, 13.33, 0.07, CYAN)
rect(s, 0, 7.43, 13.33, 0.07, TEAL)

# Decorative shapes
rounded_rect(s, 9.5, 0.5, 3.0, 3.0, PANEL, BORDER, Pt(1))
rounded_rect(s, 10.2, 4.0, 2.5, 2.5, PANEL, BORDER, Pt(1))
rounded_rect(s, 0.2, 4.5, 2.0, 2.0, PANEL, BORDER, Pt(1))
rect(s, 4.5, 0, 0.04, 7.5, PANEL)

txt(s, "Thank You!", 0.5, 1.5, 8.5, 1.4, size=56, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
txt(s, "Questions & Discussion",
    0.5, 3.1, 8.5, 0.6, size=20, color=CYAN, italic=True, align=PP_ALIGN.CENTER)

rect(s, 1.5, 3.9, 5.5, 0.04, TEAL)

txt(s, "GROUP MEMBERS", 1.5, 4.1, 5.5, 0.3, size=9, bold=True, color=DIM, align=PP_ALIGN.CENTER)
for i, name in enumerate(MEMBERS):
    col_x = 1.5 + (i % 2) * 2.9
    col_y = 4.55 + (i // 2) * 0.6
    rounded_rect(s, col_x, col_y, 2.7, 0.46, PANEL, CYAN, Pt(1))
    txt(s, name, col_x + 0.12, col_y + 0.1, 2.5, 0.3, size=12, color=WHITE)

txt(s, "python gradio_app.py  →  http://127.0.0.1:7860",
    0.5, 6.1, 8.5, 0.4, size=13, color=TEAL, italic=True, align=PP_ALIGN.CENTER)

# ── Save ──────────────────────────────────────────────────────────────────────
prs.save("Image_Caption_Generation_Presentation.pptx")
print("Saved: Image_Caption_Generation_Presentation.pptx (15 slides)")
