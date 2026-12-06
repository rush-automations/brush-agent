"""Render the Feynman-style CS2680 final project report to a Swiss-editorial PDF using ReportLab.

Reads ``cs2680-blog/content/2026/project/nathanalam/index.md`` and the high-resolution
PNG figures in ``brush-agent/docs/figures/``, and writes a publication-grade PDF report
directly to ``brush/CS2680_Local_3D_CAD_Agents_Report.pdf``.

Usage:
    uv run --with reportlab --with pillow python scripts/build_report_pdf.py
"""

from __future__ import annotations

import html
import re
from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


WORKSPACE = Path(__file__).resolve().parent.parent.parent
MD_PATH = WORKSPACE / "cs2680-blog" / "content" / "2026" / "project" / "nathanalam" / "index.md"
FIG_DIR = WORKSPACE / "brush-agent" / "docs" / "figures"
OUT_PDF = WORKSPACE / "brush" / "CS2680_Local_3D_CAD_Agents_Report.pdf"

INK = colors.HexColor("#0A0A0A")
MUTED = colors.HexColor("#5C5C5C")
HAIRLINE = colors.HexColor("#E2E2E2")
LIGHT_BG = colors.HexColor("#F7F7F7")
LIME = colors.HexColor("#9FE870")
LIME_SOFT = colors.HexColor("#EDFBE2")


def md_inline_to_rl(text: str) -> str:
    """Convert inline markdown (bold, italic, code, links, simple math) to ReportLab XML."""
    s = html.escape(text)
    s = s.replace(r"$\{-1, 0, +1\}$", "<font name='Courier'>{-1, 0, +1}</font>")
    s = s.replace(r"$\tau = 0.08\text{ m}$", "<font name='Courier'>tau = 0.08 m</font>")
    s = s.replace(r"$\tau = 0.10\text{ m}$", "<font name='Courier'>tau = 0.10 m</font>")
    s = s.replace(r"$\ge 70$", "<font name='Courier'>&gt;= 70</font>")
    # Links [label](url) -> underlined label
    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"<u>\1</u>", s)
    # Bold **...**
    s = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)
    # Italic *...*
    s = re.sub(r"\*([^*]+)\*", r"<i>\1</i>", s)
    # Inline code `...`
    s = re.sub(r"`([^`]+)`", r"<font name='Courier' size='8.8'>\1</font>", s)
    return s


def make_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "kicker": ParagraphStyle(
            "kicker",
            parent=base["Normal"],
            fontName="Courier-Bold",
            fontSize=8.0,
            leading=11,
            textColor=MUTED,
            spaceAfter=6,
        ),
        "title": ParagraphStyle(
            "title",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=21,
            leading=25,
            textColor=INK,
            alignment=TA_LEFT,
            spaceAfter=6,
        ),
        "byline": ParagraphStyle(
            "byline",
            parent=base["Normal"],
            fontName="Courier",
            fontSize=8.5,
            leading=12,
            textColor=MUTED,
            spaceAfter=10,
        ),
        "lead": ParagraphStyle(
            "lead",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=10.3,
            leading=14.8,
            textColor=MUTED,
            leftIndent=10,
            spaceAfter=12,
        ),
        "h2": ParagraphStyle(
            "h2",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=13.5,
            leading=17,
            textColor=INK,
            spaceBefore=16,
            spaceAfter=6,
            keepWithNext=True,
        ),
        "h3": ParagraphStyle(
            "h3",
            parent=base["Heading3"],
            fontName="Helvetica-Bold",
            fontSize=11.0,
            leading=14.5,
            textColor=INK,
            spaceBefore=12,
            spaceAfter=4,
            keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "body",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.8,
            leading=14.5,
            textColor=INK,
            spaceAfter=7,
        ),
        "bullet": ParagraphStyle(
            "bullet",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.6,
            leading=12.4,
            textColor=INK,
            leftIndent=12,
            spaceAfter=3,
        ),
        "caption": ParagraphStyle(
            "caption",
            parent=base["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=8.2,
            leading=11.2,
            textColor=MUTED,
            spaceBefore=4,
            spaceAfter=10,
        ),
        "eq": ParagraphStyle(
            "eq",
            parent=base["Normal"],
            fontName="Courier-Bold",
            fontSize=9.0,
            leading=13,
            textColor=INK,
            alignment=TA_CENTER,
        ),
        "th": ParagraphStyle(
            "th",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=7.8,
            leading=10,
            textColor=colors.white,
        ),
        "td": ParagraphStyle(
            "td",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=7.8,
            leading=10.4,
            textColor=INK,
        ),
        "code": ParagraphStyle(
            "code",
            parent=base["Code"],
            fontName="Courier",
            fontSize=7.8,
            leading=10.8,
            textColor=INK,
        ),
    }


def resolve_png(src: str) -> Path:
    stem = Path(src).stem
    cand = FIG_DIR / f"{stem}.png"
    if cand.is_file():
        return cand
    return FIG_DIR / src


def build_image_block(src: str, caption: str, max_w: float, styles: dict[str, ParagraphStyle]):
    p = resolve_png(src)
    with PILImage.open(p) as im:
        iw, ih = im.size
    draw_w = max_w
    draw_h = draw_w * (ih / iw)
    max_h = 4.65 * inch
    if draw_h > max_h:
        draw_h = max_h
        draw_w = draw_h * (iw / ih)

    img = Image(str(p), width=draw_w, height=draw_h)
    frame = Table([[img]], colWidths=[max_w])
    frame.setStyle(
        TableStyle(
            [
                ("BOX", (0, 0), (-1, -1), 0.7, HAIRLINE),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    items = [Spacer(1, 4), frame]
    if caption:
        items.append(Paragraph(html.escape(caption), styles["caption"]))
    else:
        items.append(Spacer(1, 8))
    return KeepTogether(items)


def build_arch_strip(max_w: float, styles: dict[str, ParagraphStyle]):
    cells = [
        Paragraph("<b>INPUT</b><br/>input.glb + prompt", styles["td"]),
        Paragraph("<b>TURN-1 INSPECT</b><br/>Pure-NumPy JSON bounds &amp; slices", styles["td"]),
        Paragraph("<b>LOCAL INFERENCE</b><br/>Lean Native (~850 tok)<br/>Ollama · RTX 4070", styles["td"]),
        Paragraph("<b>CODE-AS-ACTION</b><br/>brush_agent Python<br/>MeshBuilder · slices", styles["td"]),
        Paragraph("<b>VERIFY GATE</b><br/>Binary glTF 2.0 check<br/>-&gt; output.glb", styles["td"]),
    ]
    cw = max_w / 5.0
    tbl = Table([cells], colWidths=[cw] * 5)
    tbl.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.9, INK),
                ("BACKGROUND", (2, 0), (2, 0), LIME_SOFT),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return KeepTogether([Spacer(1, 6), tbl, Spacer(1, 10)])


def on_page(canvas, doc) -> None:
    canvas.saveState()
    w, h = letter
    # Subtle header & page number footer
    canvas.setStrokeColor(HAIRLINE)
    canvas.setLineWidth(0.6)
    canvas.line(0.65 * inch, 0.52 * inch, w - 0.65 * inch, 0.52 * inch)
    canvas.setFont("Courier", 7.8)
    canvas.setFillColor(MUTED)
    canvas.drawString(0.65 * inch, 0.36 * inch, "CS 2680 · Local 3D CAD Agents on a Single RTX 4070 · Nathan Shiham Alam")
    canvas.drawRightString(w - 0.65 * inch, 0.36 * inch, f"Page {doc.page}")
    canvas.restoreState()


def main() -> None:
    md_text = MD_PATH.read_text(encoding="utf-8")
    meta: dict[str, str] = {}
    if md_text.startswith("---"):
        parts = md_text.split("---", 2)
        if len(parts) == 3:
            for line in parts[1].splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    meta[k.strip()] = v.strip().strip('"').strip("'")
            md_text = parts[2].strip()

    styles = make_styles()
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(OUT_PDF),
        pagesize=letter,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.62 * inch,
        bottomMargin=0.72 * inch,
        title=meta.get("title", "CS2680 Final Project Report"),
        author="Nathan Shiham Alam",
    )
    max_w = letter[0] - 1.30 * inch
    story: list = []

    # Top lime accent bar
    bar = Table([[""]], colWidths=[max_w], rowHeights=[6])
    bar.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), LIME)]))
    story.append(bar)
    story.append(Spacer(1, 10))
    story.append(Paragraph("COMPSCI 2680 · MODERN AI SYSTEMS · HARVARD SEAS · FALL 2026", styles["kicker"]))
    story.append(Paragraph(html.escape(meta.get("title", "CS2680 Final Project Report")), styles["title"]))
    story.append(Paragraph("Nathan Shiham Alam  ·  December 5, 2026  ·  github.com/rush-automations/brush-agent", styles["byline"]))

    lead_tbl = Table([[Paragraph(html.escape(meta.get("summary", "")), styles["lead"])]], colWidths=[max_w])
    lead_tbl.setStyle(
        TableStyle(
            [
                ("LINEBEFORE", (0, 0), (0, 0), 3.0, LIME),
                ("LEFTPADDING", (0, 0), (0, 0), 10),
                ("TOPPADDING", (0, 0), (0, 0), 2),
                ("BOTTOMPADDING", (0, 0), (0, 0), 2),
            ]
        )
    )
    story.append(lead_tbl)
    story.append(Spacer(1, 6))
    story.append(HRFlowable(width="100%", thickness=1.2, color=INK, spaceAfter=10))

    lines = md_text.splitlines()
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if not s or s == "---":
            i += 1
            continue

        if s.startswith("{{< collapse"):
            m = re.search(r'summary="([^"]+)"', s)
            story.append(Paragraph(html.escape(m.group(1) if m else "Detailed Breakdown"), styles["h3"]))
            i += 1
            continue
        if s.startswith("{{< /collapse"):
            i += 1
            continue

        if s.startswith("```"):
            lang = s[3:].strip().lower()
            blk: list[str] = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                blk.append(lines[i])
                i += 1
            i += 1
            if lang == "mermaid":
                story.append(build_arch_strip(max_w, styles))
            else:
                code_box = Table([[Preformatted("\n".join(blk), styles["code"])]], colWidths=[max_w])
                code_box.setStyle(
                    TableStyle(
                        [
                            ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
                            ("BOX", (0, 0), (-1, -1), 0.6, HAIRLINE),
                            ("LINEBEFORE", (0, 0), (0, 0), 2.5, INK),
                            ("TOPPADDING", (0, 0), (-1, -1), 6),
                            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                            ("LEFTPADDING", (0, 0), (-1, -1), 8),
                            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                        ]
                    )
                )
                story.append(KeepTogether([Spacer(1, 4), code_box, Spacer(1, 8)]))
            continue

        if s.startswith("$$") and s.endswith("$$"):
            eq_tbl = Table(
                [[Paragraph("Score = 100 x (0.60 * Surface F1_tau + 0.25 * 3D BBox IoU + 0.15 * Color Accuracy)", styles["eq"])]],
                colWidths=[max_w],
            )
            eq_tbl.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, -1), LIME_SOFT),
                        ("BOX", (0, 0), (-1, -1), 0.9, INK),
                        ("TOPPADDING", (0, 0), (-1, -1), 7),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                    ]
                )
            )
            story.append(KeepTogether([Spacer(1, 4), eq_tbl, Spacer(1, 10)]))
            i += 1
            continue

        if s.startswith("## "):
            story.append(Paragraph(md_inline_to_rl(s[3:]), styles["h2"]))
            story.append(HRFlowable(width="100%", thickness=0.6, color=HAIRLINE, spaceAfter=6))
            i += 1
            continue
        if s.startswith("### "):
            story.append(Paragraph(md_inline_to_rl(s[4:]), styles["h3"]))
            i += 1
            continue

        m_img = re.match(r'^!\[([^\]]*)\]\(([^\s")]+)(?:\s+"([^"]*)")?\)$', s)
        if m_img:
            story.append(build_image_block(m_img.group(2), m_img.group(3) or "", max_w, styles))
            i += 1
            continue

        if s.startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("|"):
            tbl_lines: list[str] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            headers = [Paragraph(md_inline_to_rl(c.strip()), styles["th"]) for c in tbl_lines[0].strip("|").split("|")]
            rows = [headers]
            for r in tbl_lines[2:]:
                rows.append([Paragraph(md_inline_to_rl(c.strip()), styles["td"]) for c in r.strip("|").split("|")])
            ncols = len(headers)
            col_w = [max_w / ncols] * ncols
            tbl = Table(rows, colWidths=col_w, repeatRows=1)
            tbl.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), INK),
                        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                        ("LINEBELOW", (0, 0), (-1, -1), 0.5, HAIRLINE),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("TOPPADDING", (0, 0), (-1, -1), 5),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                        ("LEFTPADDING", (0, 0), (-1, -1), 5),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                    ]
                )
            )
            story.append(KeepTogether([Spacer(1, 4), tbl, Spacer(1, 10)]))
            continue

        if s.startswith("- "):
            while i < len(lines) and lines[i].strip().startswith("- "):
                story.append(Paragraph("•  " + md_inline_to_rl(lines[i].strip()[2:]), styles["bullet"]))
                i += 1
            story.append(Spacer(1, 4))
            continue

        para_lines: list[str] = []
        while (
            i < len(lines)
            and lines[i].strip()
            and not lines[i].strip().startswith(("#", "|", "```", "![", "---", "$$", "{{<", "- "))
        ):
            para_lines.append(lines[i].strip())
            i += 1
        story.append(Paragraph(md_inline_to_rl(" ".join(para_lines)), styles["body"]))

    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
    print(f"Rendered PDF report ({OUT_PDF.stat().st_size:,} bytes) -> {OUT_PDF}")


if __name__ == "__main__":
    main()
