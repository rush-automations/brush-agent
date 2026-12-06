"""Build a printable 12-slide US-Letter landscape PowerPoint poster deck for CS2680.

Written with strict Theory of Mind: every slide assumes the reader is a smart visitor
walking up to the poster board with ZERO prior context about this project, 3D file
formats, or our development history. Plain English, concrete analogies, zero insider
experiment numbers or process jargon.

Format:
  - 12 slides at 11 x 8.5 inches (US Letter landscape), ready to print 1-to-1 and paste
    into a 3-row x 4-column poster board grid.
  - Swiss editorial minimalism (#0A0A0A ink, #FFFFFF canvas, #9FE870 lime accent).
  - Inter Tight (headlines/prose) + JetBrains Mono (data labels/tags).
  - Strict three-part cadence: Title (3-6 words, no number prefix), Prose (1-2 sentences), Visual.

Usage:
    uv run --with python-pptx --with pillow python scripts/build_poster_pptx.py
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


INK = RGBColor(0x0A, 0x0A, 0x0A)
CANVAS = RGBColor(0xFF, 0xFF, 0xFF)
MUTED = RGBColor(0x6E, 0x6E, 0x6E)
HAIRLINE = RGBColor(0xE6, 0xE6, 0xE6)
LIME = RGBColor(0x9F, 0xE8, 0x70)
LIME_SOFT = RGBColor(0xED, 0xFB, 0xE2)
DARK_FILL = RGBColor(0x14, 0x14, 0x14)
LIGHT_FILL = RGBColor(0xF6, 0xF6, 0xF6)

FONT_SANS = "Inter Tight"
FONT_MONO = "JetBrains Mono"

SLIDE_W = Inches(11.0)
SLIDE_H = Inches(8.5)
MARGIN_X = Inches(0.65)
CONTENT_W = SLIDE_W - 2 * MARGIN_X


def new_blank_slide(prs: Presentation):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = CANVAS
    return slide


def add_hairline(slide, x, y, w, h=Pt(1.0), color=HAIRLINE):
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, y, w, h)
    line.fill.solid()
    line.fill.fore_color.rgb = color
    line.line.fill.background()
    return line


def add_rect(slide, x, y, w, h, fill_color=CANVAS, border_color=INK, border_pt=1.2):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, y, w, h)
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    if border_color is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = border_color
        shape.line.width = Pt(border_pt)
    return shape


def add_text_box(
    slide,
    x,
    y,
    w,
    h,
    text: str,
    *,
    font_name: str = FONT_SANS,
    font_size: float = 14,
    bold: bool = False,
    color: RGBColor = INK,
    align=PP_ALIGN.LEFT,
    valign=MSO_ANCHOR.TOP,
    line_spacing: float = 1.18,
):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line_spacing
    run = p.add_run()
    run.text = text
    run.font.name = font_name
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run.font.color.rgb = color
    return tb


def add_header(slide, title: str, prose: str):
    add_rect(slide, MARGIN_X, Inches(0.55), Inches(0.10), Inches(0.46), fill_color=LIME, border_color=None)
    add_text_box(
        slide,
        MARGIN_X + Inches(0.22),
        Inches(0.48),
        CONTENT_W - Inches(0.22),
        Inches(0.62),
        title,
        font_name=FONT_SANS,
        font_size=27,
        bold=True,
        color=INK,
    )
    add_text_box(
        slide,
        MARGIN_X,
        Inches(1.18),
        CONTENT_W,
        Inches(0.88),
        prose,
        font_name=FONT_SANS,
        font_size=14.0,
        color=MUTED,
        line_spacing=1.24,
    )
    add_hairline(slide, MARGIN_X, Inches(2.08), CONTENT_W, h=Pt(1.0), color=HAIRLINE)


def add_fitted_image(slide, img_path: Path, box_x, box_y, box_w, box_h):
    with Image.open(img_path) as im:
        iw, ih = im.size
    aspect = iw / ih
    box_aspect = box_w / box_h
    if aspect > box_aspect:
        draw_w = box_w
        draw_h = int(box_w / aspect)
    else:
        draw_h = box_h
        draw_w = int(box_h * aspect)
    x = box_x + (box_w - draw_w) // 2
    y = box_y + (box_h - draw_h) // 2
    slide.shapes.add_picture(str(img_path), x, y, width=draw_w, height=draw_h)


def build_slide_title(prs: Presentation):
    slide = new_blank_slide(prs)
    add_rect(slide, Inches(0), Inches(0), SLIDE_W, Inches(0.18), fill_color=LIME, border_color=None)

    add_text_box(
        slide,
        MARGIN_X,
        Inches(0.68),
        CONTENT_W,
        Inches(0.36),
        "COMPSCI 2680 · MODERN AI SYSTEMS · HARVARD SEAS · FALL 2026",
        font_name=FONT_MONO,
        font_size=11.5,
        bold=True,
        color=MUTED,
    )

    add_text_box(
        slide,
        MARGIN_X,
        Inches(1.18),
        CONTENT_W,
        Inches(1.65),
        "Smaller Weights, Leaner Harnesses:\nLocal 3D CAD Agents on One GPU",
        font_name=FONT_SANS,
        font_size=40,
        bold=True,
        color=INK,
        line_spacing=1.08,
    )

    add_text_box(
        slide,
        MARGIN_X,
        Inches(2.96),
        CONTENT_W,
        Inches(0.95),
        "Can a language model edit and rebuild accurate 3D objects right on a consumer gaming GPU, with no cloud APIs and no Blender? We tested five local models on a single 12 GB NVIDIA RTX 4070 SUPER and found that compact 1.58-bit weights and a lean Python harness turn 0/100 timeouts into 91.5/100 reconstructions.",
        font_name=FONT_SANS,
        font_size=15.5,
        color=MUTED,
        line_spacing=1.25,
    )

    add_hairline(slide, MARGIN_X, Inches(4.12), CONTENT_W, h=Pt(1.5), color=INK)

    kpis = [
        ("91.5 / 100", "3D POINT-CLOUD RECONSTRUCTION", "All 6 furniture objects passed\nAverage error: 4.15 cm in 26.6 s", True),
        ("5 MODELS", "ONE 12 GB RTX 4070 SUPER", "Compared 1.58-bit ternary models\nagainst 4-bit Qwen & MiMo locally", False),
        ("15× LEANER", "PROMPT & TOOL OVERHEAD", "Cut 13,000-token coding CLI down\nto an 850-token 3D Python loop", False),
    ]
    gap = Inches(0.28)
    card_w = (CONTENT_W - 2 * gap) / 3
    card_y = Inches(4.48)
    card_h = Inches(2.55)

    for i, (big, label, detail, is_hero) in enumerate(kpis):
        cx = MARGIN_X + i * (card_w + gap)
        add_rect(
            slide,
            cx,
            card_y,
            card_w,
            card_h,
            fill_color=LIME_SOFT if is_hero else CANVAS,
            border_color=INK,
            border_pt=2.0 if is_hero else 1.2,
        )
        add_text_box(slide, cx + Inches(0.22), card_y + Inches(0.22), card_w - Inches(0.44), Inches(0.32), label, font_name=FONT_MONO, font_size=10.0, bold=True, color=MUTED)
        add_text_box(slide, cx + Inches(0.22), card_y + Inches(0.62), card_w - Inches(0.44), Inches(0.85), big, font_name=FONT_SANS, font_size=38, bold=True, color=INK)
        add_text_box(slide, cx + Inches(0.22), card_y + Inches(1.58), card_w - Inches(0.44), Inches(0.80), detail, font_name=FONT_SANS, font_size=12.5, color=INK, line_spacing=1.22)

    add_hairline(slide, MARGIN_X, Inches(7.42), CONTENT_W, h=Pt(1.0), color=HAIRLINE)
    add_text_box(slide, MARGIN_X, Inches(7.58), Inches(5.5), Inches(0.45), "Nathan Shiham Alam", font_name=FONT_SANS, font_size=16, bold=True, color=INK)
    add_text_box(slide, SLIDE_W - MARGIN_X - Inches(4.8), Inches(7.62), Inches(4.8), Inches(0.40), "github.com/rush-automations/brush-agent", font_name=FONT_MONO, font_size=12, color=MUTED, align=PP_ALIGN.RIGHT)


def build_slide_problem_and_small_weights(prs: Presentation):
    slide = new_blank_slide(prs)
    add_header(
        slide,
        "Why 3D Needs Local Small Models",
        "AI agents that click through Blender in the cloud are slow, costly, and fragile for real engineering work. Running compact models directly on a 12 GB workstation GPU keeps geometry private, fast, and free per edit.",
    )

    col_gap = Inches(0.42)
    col_w = (CONTENT_W - col_gap) / 2
    top_y = Inches(2.38)
    box_h = Inches(5.48)

    # Left: The 3D Problem
    lx = MARGIN_X
    add_rect(slide, lx, top_y, col_w, box_h, fill_color=LIGHT_FILL, border_color=INK, border_pt=1.2)
    add_text_box(slide, lx + Inches(0.26), top_y + Inches(0.22), col_w - Inches(0.52), Inches(0.28), "WHY 3D GEOMETRY IS HARD FOR AI AGENTS", font_name=FONT_MONO, font_size=10, bold=True, color=MUTED)
    probs = [
        ("Centimeters Matter", "A 15 cm drift or swapping up-axes (+Y vs. +Z) leaves furniture floating or sideways."),
        ("Messy Real-World Scans", "3D room and object scans arrive as noisy clouds of points, not neat labeled parts."),
        ("Blender Adds Heavy Overhead", "Controlling a full desktop 3D app over MCP is slow and brittle for simple edits."),
        ("Strict File Validity", "One broken triangle index ruins the entire 3D file (.glb) and scores zero."),
    ]
    for i, (h, d) in enumerate(probs):
        py = top_y + Inches(0.64) + i * Inches(1.16)
        add_rect(slide, lx + Inches(0.26), py, col_w - Inches(0.52), Inches(0.98), fill_color=CANVAS, border_color=HAIRLINE, border_pt=1.0)
        add_text_box(slide, lx + Inches(0.42), py + Inches(0.10), col_w - Inches(0.84), Inches(0.30), h, font_name=FONT_SANS, font_size=13.5, bold=True, color=INK)
        add_text_box(slide, lx + Inches(0.42), py + Inches(0.42), col_w - Inches(0.84), Inches(0.48), d, font_name=FONT_SANS, font_size=11.5, color=MUTED)

    # Right: Why Smaller-Weight Local Models Matter
    rx = MARGIN_X + col_w + col_gap
    add_rect(slide, rx, top_y, col_w, box_h, fill_color=LIME_SOFT, border_color=INK, border_pt=2.0)
    add_text_box(slide, rx + Inches(0.26), top_y + Inches(0.22), col_w - Inches(0.52), Inches(0.28), "WHY SMALLER WEIGHTS WIN ON ONE 12 GB GPU", font_name=FONT_MONO, font_size=10, bold=True, color=INK)
    vals = [
        ("Private CAD & Interior Data", "Proprietary parts and client building scans never leave the user's machine."),
        ("Zero Per-Token Cost", "3D modeling takes dozens of rapid tweaks; local inference has zero API bills."),
        ("Faster Than Cloud Round-Trips", "A tuned local model finishes in 12–27 s vs. 47.1 s for our cloud frontier baseline."),
        ("The 12 GB Workbench Rule", "Weights share GPU memory with the model's working scratchpad (KV cache). 1.58-bit weights fit 27B parameters in 8.3 GB—leaving room so long tasks never crash."),
    ]
    for i, (h, d) in enumerate(vals):
        py = top_y + Inches(0.64) + i * Inches(1.16)
        add_rect(slide, rx + Inches(0.26), py, col_w - Inches(0.52), Inches(0.98), fill_color=CANVAS, border_color=INK, border_pt=1.0)
        add_text_box(slide, rx + Inches(0.42), py + Inches(0.08), col_w - Inches(0.84), Inches(0.28), h, font_name=FONT_SANS, font_size=13.2, bold=True, color=INK)
        add_text_box(slide, rx + Inches(0.42), py + Inches(0.38), col_w - Inches(0.84), Inches(0.54), d, font_name=FONT_SANS, font_size=11.2, color=INK, line_spacing=1.15)


def build_slide_harness_analysis(prs: Presentation):
    slide = new_blank_slide(prs)
    add_header(
        slide,
        "How the Agent Harness Works",
        "The same local model can score 0/100 or 91.5/100 depending on the software wrapper around it. Replacing a bloated coding CLI with a lean Python loop that measures the 3D file first unlocks local hardware.",
    )

    gap = Inches(0.28)
    col_w = (CONTENT_W - 2 * gap) / 3
    top_y = Inches(2.40)
    box_h = Inches(5.46)

    cols = [
        (
            "GENERAL CODING CLI",
            "OpenCode (Baseline)",
            LIGHT_FILL,
            1.2,
            [
                ("System Instructions", "~13,000 tokens of generic shell & file-editing rules."),
                ("3D Context on Turn 1", "None — the model has to explore blindly with scripts."),
                ("Serving Controls", "Hidden behind CLI defaults; chat-template & tool errors."),
                ("What Happened (bonsai-2:27b)", "0/6 valid on MeshCoder (59 s) and 0/6 on 3DCodeBench (43 s)."),
            ],
            "0.0 MESHCODER · 0.0 3DCB",
            DARK_FILL,
            CANVAS,
        ),
        (
            "OUR LEAN PYTHON LOOP",
            "Direct 3D File Harness",
            LIME_SOFT,
            2.0,
            [
                ("System Instructions", "~850 tokens (15× shorter), focused purely on 3D code."),
                ("3D Context on Turn 1", "Python pre-measures exact meter bounds & height slices."),
                ("Serving Controls", "Direct local API control over reasoning & temperature."),
                ("Geometry Helpers", "Clean box, cylinder, and point-cloud slicing functions."),
            ],
            "91.5 MESHCODER · 48.8 3DCB",
            LIME,
            INK,
        ),
        (
            "OVER-ENGINEERED LOOP",
            "Adding Fancy Sculpt Tools",
            CANVAS,
            1.2,
            [
                ("System Instructions", "~1,450 tokens adding curved-sculpting rules."),
                ("3D Context on Turn 1", "Same pre-measured bounds and height slices."),
                ("Extra Tools Added", "Complex curved lofts, lathes, and SDF sculpting."),
                ("What Happened (bonsai-2:27b)", "2.9× slower on 3DCB (92 s) & −14.2 pts; 84.8 on MeshCoder."),
            ],
            "84.8 MESHCODER · 34.6 3DCB",
            DARK_FILL,
            CANVAS,
        ),
    ]

    for idx, (tag, title, bg, bpt, rows, footer, f_bg, f_fg) in enumerate(cols):
        cx = MARGIN_X + idx * (col_w + gap)
        add_rect(slide, cx, top_y, col_w, box_h, fill_color=bg, border_color=INK, border_pt=bpt)
        add_text_box(slide, cx + Inches(0.20), top_y + Inches(0.20), col_w - Inches(0.40), Inches(0.28), tag, font_name=FONT_MONO, font_size=10, bold=True, color=MUTED if idx != 1 else INK)
        add_text_box(slide, cx + Inches(0.20), top_y + Inches(0.48), col_w - Inches(0.40), Inches(0.42), title, font_name=FONT_SANS, font_size=18, bold=True, color=INK)
        add_hairline(slide, cx + Inches(0.20), top_y + Inches(0.98), col_w - Inches(0.40), h=Pt(1.0), color=HAIRLINE if idx != 1 else INK)

        for r_i, (rk, rv) in enumerate(rows):
            ry = top_y + Inches(1.14) + r_i * Inches(0.84)
            add_text_box(slide, cx + Inches(0.20), ry, col_w - Inches(0.40), Inches(0.24), rk.upper(), font_name=FONT_MONO, font_size=9.2, bold=True, color=MUTED if idx != 1 else INK)
            add_text_box(slide, cx + Inches(0.20), ry + Inches(0.24), col_w - Inches(0.40), Inches(0.52), rv, font_name=FONT_SANS, font_size=11.8, color=INK, line_spacing=1.18)

        add_rect(slide, cx + Inches(0.20), top_y + Inches(4.62), col_w - Inches(0.40), Inches(0.62), fill_color=f_bg, border_color=INK if f_bg == LIME else None, border_pt=1.4)
        add_text_box(slide, cx + Inches(0.26), top_y + Inches(4.76), col_w - Inches(0.52), Inches(0.36), footer, font_name=FONT_MONO, font_size=10.8, bold=True, color=f_fg, align=PP_ALIGN.CENTER)


def build_slide_standard_evals(prs: Presentation):
    slide = new_blank_slide(prs)
    add_header(
        slide,
        "How We Tested Five Local Models",
        "We evaluated five open-weight models locally on a single RTX 4070 SUPER using two public 3D-code benchmarks spanning six everyday furniture objects: an armchair, coffee table, desk, lamp, sofa, and bookshelf.",
    )

    col_gap = Inches(0.40)
    col_w = (CONTENT_W - col_gap) / 2
    top_y = Inches(2.40)
    card_h = Inches(3.55)

    # Left: MeshCoder
    lx = MARGIN_X
    add_rect(slide, lx, top_y, col_w, card_h, fill_color=LIME_SOFT, border_color=INK, border_pt=2.0)
    add_text_box(slide, lx + Inches(0.24), top_y + Inches(0.20), col_w - Inches(0.48), Inches(0.28), "BENCHMARK · REVERSE-ENGINEERING A SCAN", font_name=FONT_MONO, font_size=10, bold=True, color=INK)
    add_text_box(slide, lx + Inches(0.24), top_y + Inches(0.50), col_w - Inches(0.48), Inches(0.44), "MeshCoder (Dai et al., 2025)", font_name=FONT_SANS, font_size=20.5, bold=True, color=INK)
    add_text_box(
        slide,
        lx + Inches(0.24),
        top_y + Inches(1.02),
        col_w - Inches(0.48),
        Inches(2.35),
        "What the agent sees: 8,193 unlabeled 3D points sampled from the surface of a real piece of furniture—just like a raw LiDAR or phone scan.\n\nWhat it must do: Measure the coordinates and write Python code that rebuilds the clean, structured 3D object in exact meters (scored at 8 cm surface tolerance).",
        font_name=FONT_SANS,
        font_size=12.5,
        color=INK,
        line_spacing=1.24,
    )

    # Right: 3DCodeBench
    rx = MARGIN_X + col_w + col_gap
    add_rect(slide, rx, top_y, col_w, card_h, fill_color=CANVAS, border_color=INK, border_pt=1.2)
    add_text_box(slide, rx + Inches(0.24), top_y + Inches(0.20), col_w - Inches(0.48), Inches(0.28), "BENCHMARK · BUILDING FROM TEXT ALONE", font_name=FONT_MONO, font_size=10, bold=True, color=MUTED)
    add_text_box(slide, rx + Inches(0.24), top_y + Inches(0.50), col_w - Inches(0.48), Inches(0.44), "3DCodeBench (Gao et al., 2025)", font_name=FONT_SANS, font_size=20.5, bold=True, color=INK)
    add_text_box(
        slide,
        rx + Inches(0.24),
        top_y + Inches(1.02),
        col_w - Inches(0.48),
        Inches(2.35),
        "What the agent sees: Zero 3D points—only a plain-English description and construction instructions for the exact same six furniture objects.\n\nWhat it must do: Imagine the shape, proportions, and orientation from scratch and write Python code that matches the hidden ground-truth 3D mesh (10 cm tolerance).",
        font_name=FONT_SANS,
        font_size=12.5,
        color=INK,
        line_spacing=1.24,
    )

    # Bottom bar: Scoring Formula + Hardware Spec
    bot_y = Inches(6.22)
    bot_h = Inches(1.68)
    add_rect(slide, MARGIN_X, bot_y, CONTENT_W, bot_h, fill_color=LIGHT_FILL, border_color=INK, border_pt=1.2)
    add_text_box(slide, MARGIN_X + Inches(0.24), bot_y + Inches(0.18), CONTENT_W - Inches(0.48), Inches(0.28), "HOW EVERY 3D OUTPUT IS SCORED (0 TO 100)", font_name=FONT_MONO, font_size=10, bold=True, color=MUTED)
    add_text_box(
        slide,
        MARGIN_X + Inches(0.24),
        bot_y + Inches(0.52),
        CONTENT_W - Inches(0.48),
        Inches(0.42),
        "Score = Valid 3D File × (60% Surface Match + 25% Bounding-Box Overlap + 15% Color)",
        font_name=FONT_SANS,
        font_size=14.5,
        bold=True,
        color=INK,
    )
    add_text_box(
        slide,
        MARGIN_X + Inches(0.24),
        bot_y + Inches(1.02),
        CONTENT_W - Inches(0.48),
        Inches(0.52),
        "Hardware: Single NVIDIA RTX 4070 SUPER (12 GB VRAM) running Ollama locally. Invalid or empty 3D files automatically score 0. We also measure average surface error (Chamfer distance in meters) and wall-clock time.",
        font_name=FONT_SANS,
        font_size=11.5,
        color=MUTED,
    )


def build_slide_figure(prs: Presentation, title: str, prose: str, img_path: Path):
    slide = new_blank_slide(prs)
    add_header(slide, title, prose)
    add_fitted_image(slide, img_path, MARGIN_X, Inches(2.22), CONTENT_W, Inches(5.85))


def build_slide_harness_mods(prs: Presentation):
    """Explain all five harness modifications tested on bonsai-2:27b for a zero-context reader."""
    slide = new_blank_slide(prs)
    add_header(
        slide,
        "Inside Each Harness Modification",
        "To isolate which tools actually help a local 3D agent, we tested five distinct harness configurations around the exact same bonsai-2:27b model—starting from bare Python and adding one capability at a time.",
    )

    top_y = Inches(2.36)
    row_h = Inches(2.58)
    row_gap = Inches(0.28)
    gap3 = Inches(0.24)
    w3 = (CONTENT_W - 2 * gap3) / 3

    top_cards = [
        (
            "HARNESS · BASELINE",
            "Bare Python (trimesh)",
            LIGHT_FILL,
            1.2,
            "Only standard Python, NumPy, and trimesh—zero custom 3D tools and no pre-computed bounds.\n\nThe model must manually convert glTF +Y-up to +Z-up, color vertices by hand, and parse raw arrays.",
        ),
        (
            "HARNESS · GEOMETRY API",
            "MeshBuilder Only",
            CANVAS,
            1.2,
            "Adds clean +Z-up shape helpers (box, cylinder, sphere) with automatic vertex colors and .glb export—but NO Turn-1 scan inspection.\n\nFastest on text-only 3DCodeBench (48.3/100 in 21 s/task), but fails on raw point clouds (0/3).",
        ),
        (
            "HARNESS · GROUNDING",
            "Lean Native (+inspect)",
            LIME_SOFT,
            2.0,
            "Before Turn 1, pure NumPy slices the input 3D point cloud into horizontal height bands and clusters, giving exact meter JSON plus surgical edit ops (delete_box, transform_box).\n\nUnlocks 91.5/100 on full 6-object MeshCoder.",
        ),
    ]

    for i, (tag, title, bg, bpt, body) in enumerate(top_cards):
        cx = MARGIN_X + i * (w3 + gap3)
        add_rect(slide, cx, top_y, w3, row_h, fill_color=bg, border_color=INK, border_pt=bpt)
        add_text_box(slide, cx + Inches(0.18), top_y + Inches(0.14), w3 - Inches(0.36), Inches(0.22), tag, font_name=FONT_MONO, font_size=8.8, bold=True, color=INK if bg == LIME_SOFT else MUTED)
        add_text_box(slide, cx + Inches(0.18), top_y + Inches(0.38), w3 - Inches(0.36), Inches(0.34), title, font_name=FONT_SANS, font_size=15.0, bold=True, color=INK)
        add_text_box(slide, cx + Inches(0.18), top_y + Inches(0.76), w3 - Inches(0.36), Inches(1.70), body, font_name=FONT_SANS, font_size=10.6, color=INK, line_spacing=1.18)

    bot_y = top_y + row_h + row_gap
    gap2 = Inches(0.32)
    w2 = (CONTENT_W - gap2) / 2

    bot_cards = [
        (
            "HARNESS · CURVED & SCULPT TOOLS",
            "Full + Modifiers",
            CANVAS,
            1.2,
            "Adds expressive curved primitives (rounded_box, lathe, loft, SDF sculpting, soft-deform) and deterministic room-scan cleanup (fastpass) on top of Lean Native.\n\nHits 3/3 valid on both 3-object sweeps (84.8 MeshCoder, 47.8 3DCodeBench), though the larger tool list slows generation and trips up smaller models.",
        ),
        (
            "HARNESS · CLOSED-LOOP VISION",
            "Lean + Vision (PNG Loop)",
            CANVAS,
            1.2,
            "Starts from Lean Native and renders a 256×256 multi-view preview PNG after each Python run so bonsai-2:27b can visually inspect its own mesh and revise it.\n\nRefines curved silhouettes (tapered DeskLamp shade, 73.9 CoffeeTable), but runs 4.2× slower on MeshCoder (574 s) and can over-correct on Turn 2.",
        ),
    ]

    for i, (tag, title, bg, bpt, body) in enumerate(bot_cards):
        cx = MARGIN_X + i * (w2 + gap2)
        add_rect(slide, cx, bot_y, w2, row_h, fill_color=bg, border_color=INK, border_pt=bpt)
        add_text_box(slide, cx + Inches(0.22), bot_y + Inches(0.14), w2 - Inches(0.44), Inches(0.22), tag, font_name=FONT_MONO, font_size=9.0, bold=True, color=MUTED)
        add_text_box(slide, cx + Inches(0.22), bot_y + Inches(0.38), w2 - Inches(0.44), Inches(0.34), title, font_name=FONT_SANS, font_size=15.5, bold=True, color=INK)
        add_text_box(slide, cx + Inches(0.22), bot_y + Inches(0.78), w2 - Inches(0.44), Inches(1.68), body, font_name=FONT_SANS, font_size=11.0, color=INK, line_spacing=1.20)


def build_slide_pareto_and_demo(prs: Presentation, pareto_img: Path):
    slide = new_blank_slide(prs)
    add_header(
        slide,
        "Speed vs. Accuracy and Key Takeaways",
        "Tuning how long the model thinks matters just as much as which model you pick. Turning off hidden reasoning on the 27B model finishes in 19.3 seconds per task—2.4× faster than a frontier cloud API.",
    )

    left_w = Inches(5.85)
    right_w = CONTENT_W - left_w - Inches(0.32)
    top_y = Inches(2.35)
    body_h = Inches(5.55)

    # Left: Pareto Latency Chart
    add_fitted_image(slide, pareto_img, MARGIN_X, top_y, left_w, body_h)

    # Right: Plain-English Takeaways + Live Demo
    rx = MARGIN_X + left_w + Inches(0.32)
    add_rect(slide, rx, top_y, right_w, Inches(3.20), fill_color=CANVAS, border_color=INK, border_pt=1.2)
    add_text_box(slide, rx + Inches(0.20), top_y + Inches(0.18), right_w - Inches(0.40), Inches(0.26), "THREE TAKEAWAYS FOR LOCAL 3D AGENTS", font_name=FONT_MONO, font_size=9.5, bold=True, color=MUTED)
    takeaways = [
        ("Measure First, Prompt Short", "Pre-computing meter bounds in Python lifts accuracy far more than long prompt rules."),
        ("Leave Room for Scratchpad", "1.58-bit weights pack 27B parameters in 8.3 GB, avoiding the 12 GB OOM cliff."),
        ("Match Thinking to Model Size", "Small 9B models need reasoning turned on; 27B is 5.8× faster with it turned off."),
    ]
    for i, (g, d) in enumerate(takeaways):
        gy = top_y + Inches(0.54) + i * Inches(0.84)
        add_rect(slide, rx + Inches(0.20), gy, Inches(0.08), Inches(0.62), fill_color=LIME, border_color=None)
        add_text_box(slide, rx + Inches(0.36), gy - Inches(0.02), right_w - Inches(0.56), Inches(0.24), g, font_name=FONT_SANS, font_size=12.5, bold=True, color=INK)
        add_text_box(slide, rx + Inches(0.36), gy + Inches(0.24), right_w - Inches(0.56), Inches(0.46), d, font_name=FONT_SANS, font_size=11.0, color=MUTED)

    demo_y = top_y + Inches(3.42)
    add_rect(slide, rx, demo_y, right_w, Inches(2.13), fill_color=LIME_SOFT, border_color=INK, border_pt=2.0)
    add_text_box(slide, rx + Inches(0.20), demo_y + Inches(0.18), right_w - Inches(0.40), Inches(0.26), "LIVE TWO-MINUTE DEMO", font_name=FONT_MONO, font_size=9.5, bold=True, color=INK)
    add_text_box(
        slide,
        rx + Inches(0.20),
        demo_y + Inches(0.50),
        right_w - Inches(0.40),
        Inches(1.48),
        "Load a raw 3D scan in our local web viewer, type a plain-English edit, watch bonsai-2:27b generate and verify a clean 3D mesh in ~20 seconds on one GPU, and inspect live accuracy metrics.",
        font_name=FONT_SANS,
        font_size=11.8,
        color=INK,
        line_spacing=1.24,
    )


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    fig_dir = repo_root / "docs" / "figures"
    out_path = repo_root / "docs" / "CS2680_Brush_Agent_Poster.pptx"

    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H

    build_slide_title(prs)
    build_slide_problem_and_small_weights(prs)
    build_slide_harness_analysis(prs)
    build_slide_standard_evals(prs)
    build_slide_figure(
        prs,
        "How Surface Match Scores 3D Shapes",
        "To grade a 3D mesh objectively, we spray 5,000 random dots across both the AI's surface and the true surface. Surface Match (60% of the score) combines Precision (no extra junk) and Recall (no missing parts) within tolerance τ.",
        fig_dir / "fig_scoring_explainer.png",
    )
    build_slide_figure(
        prs,
        "Five Local Models on One GPU",
        "When reconstructing 3D point clouds (left), 1.58-bit bonsai-2:27b leads at 91.5/100 while 4-bit Qwen 14B runs out of GPU memory. Building from text alone (right) is far harder for every local model.",
        fig_dir / "fig_multimodel_standard.png",
    )
    build_slide_figure(
        prs,
        "What the Models Built From Point Clouds",
        "Rendering all five local models from the same camera reveals what numbers hide: bonsai-2:27b preserves clean lamp, shelf, and sofa shapes, while other models blob, float shelves, crash, or emit no valid file.",
        fig_dir / "fig_visual_meshcoder.png",
    )
    build_slide_figure(
        prs,
        "What the Models Built From Text Alone",
        "Without 3D points to measure, spatial mistakes jump out immediately: Qwen 14B built both the coffee table and desk upside-down, while bonsai-2:27b consistently generated right-side-up furniture.",
        fig_dir / "fig_visual_3dcodebench.png",
    )
    build_slide_harness_mods(prs)
    build_slide_figure(
        prs,
        "Same Model, Five Harnesses (Point Clouds)",
        "Holding bonsai-2:27b fixed: bare Python rotates the lamp sideways, removing Turn-1 measurements drops validity to 0/3, Full + Modifiers hits 84.8/100 in 137 s, and Lean + Vision reaches 85.3/100 but runs 4.2× slower (574 s).",
        fig_dir / "fig_harness_visual_meshcoder.png",
    )
    build_slide_figure(
        prs,
        "Same Model, Five Harnesses (Text Only)",
        "Without input geometry, the leanest MeshBuilder Only harness wins both accuracy (48.3/100, 3/3 valid) and speed (21 s/task). Lean + Vision lifts CoffeeTable to 73.9 but over-corrects SimpleDesk on Turn 2.",
        fig_dir / "fig_harness_visual_3dcodebench.png",
    )
    build_slide_figure(
        prs,
        "Why 1.58-Bit Weights Fit Better in 12 GB",
        "On a 12 GB GPU, model weights share memory with the working KV cache. 1.58-bit compression packs 27B parameters into 8.3 GB with room to spare, while 4-bit 14B (9.0 GB) enters the out-of-memory squeeze zone.",
        fig_dir / "fig_vram_pareto.png",
    )
    build_slide_figure(
        prs,
        "What Helped vs. What Backfired",
        "Shortening the prompt (+96.3 pts) and adding point-cloud slicing (+88.2 pts) drove the biggest gains; bloating the tool list, adding low-res previews, and capping reasoning tokens all hurt speed or accuracy.",
        fig_dir / "fig_harness_anatomy.png",
    )
    build_slide_pareto_and_demo(prs, fig_dir / "fig_pareto_latency.png")

    prs.save(out_path)
    print(f"Saved 14-slide zero-context printable US-Letter poster deck to {out_path}")


if __name__ == "__main__":
    main()
