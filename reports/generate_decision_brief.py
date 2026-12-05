"""Render decision_brief.md with ReportLab.

Run `python reports/generate_decision_brief.py` in an environment with ReportLab.
The Markdown headings, tables, and links supply the PDF content.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab import rl_config
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase.pdfmetrics import Font, registerFont, registerFontFamily, stringWidth
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

SOURCE = Path(__file__).with_name("decision_brief.md")
REPO = SOURCE.resolve().parents[1]
REPOSITORY = "https://github.com/rihua-tech/permit-processing-analytics"
NAVY = HexColor("#142E49")
TEAL = HexColor("#087D77")
GRAY = HexColor("#8998A5")
INK = HexColor("#253746")
MUTED = HexColor("#425667")
LINE = HexColor("#D6DFE6")
PALE = HexColor("#EEF4F7")
MARGIN, WIDTH, COLUMN = 42, 528, 250
REGULAR, BOLD = "BriefSans", "BriefSans-Bold"
BODY = ParagraphStyle("Brief", fontName=REGULAR, fontSize=10.5, leading=13.5, textColor=INK)


def register_fonts() -> None:
    """Embed installed Arial faces when available, with Helvetica as a fallback."""
    for directory in rl_config.TTFSearchPath:
        regular, bold = (Path(directory) / name for name in ("arial.ttf", "arialbd.ttf"))
        if regular.is_file() and bold.is_file():
            registerFont(TTFont(REGULAR, str(regular)))
            registerFont(TTFont(BOLD, str(bold)))
            break
    else:
        registerFont(Font(REGULAR, "Helvetica", "WinAnsiEncoding"))
        registerFont(Font(BOLD, "Helvetica-Bold", "WinAnsiEncoding"))
    registerFontFamily(REGULAR, normal=REGULAR, bold=BOLD)


def label(pdf, x, y, text, size=10.5, color=INK, *, bold=False, right=False):
    pdf.setFillColor(color)
    pdf.setFont(BOLD if bold else REGULAR, size)
    draw = pdf.drawRightString if right else pdf.drawString
    draw(x, y, text)


def paragraph(pdf, x, top, width, text):
    plain = escape(" ".join(text.replace("`", "").split()))
    markup = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", plain)
    block = Paragraph(markup, BODY)
    _, height = block.wrap(width, letter[1])
    bottom = top - height
    block.drawOn(pdf, x, bottom)
    return bottom


def rule(pdf, x1, y1, x2, y2, color=LINE):
    pdf.setStrokeColor(color)
    pdf.setLineWidth(0.7)
    pdf.line(x1, y1, x2, y2)


def table_rows(table):
    lines = table.splitlines()
    return [[cell.strip() for cell in row.strip("|").split("|")] for row in (lines[0], *lines[2:])]


def draw_chart(pdf, x, heading, rows, ticks):
    label(pdf, x, 554, heading, 9.7, NAVY, bold=True)
    origin, span, axis_y = x + 89, 125, 486
    for tick in ticks:
        tick_x = origin + span * tick / ticks[-1]
        rule(pdf, tick_x, axis_y, tick_x, 544, MUTED if tick == 0 else LINE)
        pdf.setFont(REGULAR, 9)
        pdf.setFillColor(MUTED)
        pdf.drawCentredString(tick_x, axis_y - 12, str(tick))
    rule(pdf, origin, axis_y, origin + span, axis_y, MUTED)
    for index, (model, value) in enumerate(rows):
        center = 534 - 17 * index
        is_model = model == "XGBoost"
        label(pdf, x, center - 3, model, 9.5, bold=is_model)
        pdf.setFillColor(TEAL if is_model else GRAY)
        pdf.rect(origin, center - 5, span * float(value) / ticks[-1], 10, stroke=0, fill=1)
        label(pdf, x + COLUMN, center - 3, value, 9.5, NAVY, bold=True, right=True)


def draw_comparison(pdf, x, section, ticks):
    heading, headline, description, caption, table, takeaway = section.strip().split("\n\n")
    label(pdf, x, 665, heading, 12.5, NAVY, bold=True)
    for index, item in enumerate(headline.split(" · ")):
        figure, context = item.removeprefix("**").split("** ")
        number, unit = figure.split(" ", 1)
        stat_x = x + index * 120
        color = NAVY if context.startswith("actual") else TEAL
        label(pdf, stat_x, 631, number, 26, color, bold=True)
        unit_x = stat_x + stringWidth(number, BOLD, 26) + 5
        label(pdf, unit_x, 632, unit, 10.5, color)
        label(pdf, stat_x, 612, context.capitalize(), 10.5, MUTED)
    if paragraph(pdf, x, 596, COLUMN, description) < 563:
        raise ValueError("The comparison description overlaps its chart")
    draw_chart(pdf, x, caption.removeprefix("### "), table_rows(table)[1:], ticks)
    if paragraph(pdf, x, 461, COLUMN, takeaway) < 411:
        raise ValueError("The comparison takeaway overlaps the permit-type section")


def draw_permit_types(pdf, section, offset):
    heading, table, note = section.strip().split("\n\n")
    label(pdf, MARGIN, 385 + offset, heading, 12.5, NAVY, bold=True)
    x = (MARGIN + 8, 255, 369, 472, MARGIN + WIDTH - 8)
    header_y = 363 + offset
    pdf.setFillColor(PALE)
    pdf.rect(MARGIN, header_y - 6, WIDTH, 20, stroke=0, fill=1)
    for index, row in enumerate(table_rows(table)):
        y = header_y - index * 18
        for column, (position, value) in enumerate(zip(x, row, strict=True)):
            label(
                pdf,
                position,
                y,
                value,
                9.5 if index == 0 else 10.5,
                NAVY if index == 0 else INK,
                bold=index == 0,
                right=column > 0,
            )
        if index:
            rule(pdf, MARGIN, y - 6, MARGIN + WIDTH, y - 6)
    return paragraph(pdf, MARGIN, 291 + offset, WIDTH, note)


def draw_links(pdf, text, y):
    x = MARGIN
    for title, target in re.findall(r"\[([^\]]+)\]\(([^)]+)\)", text):
        if not target.startswith("https://"):
            path, separator, fragment = target.partition("#")
            relative = (SOURCE.parent / path).resolve().relative_to(REPO)
            target = f"{REPOSITORY}/blob/main/{relative.as_posix()}{separator}{fragment}"
        label(pdf, x, y, title, 9.5, TEAL, bold=True)
        width = stringWidth(title, BOLD, 9.5)
        pdf.linkURL(target, (x, y - 2, x + width, y + 10), relative=0)
        x += width + 15


def render(output: Path) -> None:
    register_fonts()
    text = SOURCE.read_text(encoding="utf-8")
    front, regression, forecast, permit_types, takeaways, limitations = text.split("\n## ")
    title, subtitle, brief_date, caveat = front.strip().split("\n\n")
    title = title.removeprefix("# ")
    takeaway_heading, *use_statements = takeaways.strip().split("\n\n")
    heading, *notes, links = limitations.strip().split("\n\n")
    pdf = Canvas(
        str(output), pagesize=letter, pageCompression=1, invariant=1, initialFontName=REGULAR
    )
    pdf.setTitle(title)
    pdf.setSubject(subtitle)
    pdf.setAuthor(title)

    label(pdf, MARGIN, 750, title, 24, NAVY, bold=True)
    label(pdf, MARGIN, 726, subtitle, 12.5, NAVY, bold=True)
    label(pdf, MARGIN, 707, brief_date, 10.5, NAVY, bold=True)
    label(pdf, MARGIN, 690, caveat, 10.5, MUTED)
    rule(pdf, MARGIN, 677, MARGIN + WIDTH, 677, NAVY)

    pdf.saveState()
    body_offset = -4
    pdf.translate(0, body_offset)
    rule(pdf, MARGIN + WIDTH / 2, 669, MARGIN + WIDTH / 2, 411)
    draw_comparison(pdf, MARGIN, regression, (0, 25, 50, 75, 100))
    draw_comparison(pdf, MARGIN + WIDTH - COLUMN, forecast, (0, 5, 10, 15, 20, 25))

    rule(pdf, MARGIN, 410, MARGIN + WIDTH, 410)
    pdf.restoreState()

    top = draw_permit_types(pdf, permit_types, body_offset + 9)
    label(pdf, MARGIN, top - 16, takeaway_heading, 12.5, NAVY, bold=True)
    top -= 22
    for statement in use_statements:
        top = paragraph(pdf, MARGIN, top, WIDTH, statement)
    label(pdf, MARGIN, top - 16, heading, 12.5, NAVY, bold=True)
    top -= 22
    for note in notes:
        top = paragraph(pdf, MARGIN, top, WIDTH, note) - 4
    if top < 47:
        raise ValueError("The disclosures overlap the source links")
    rule(pdf, MARGIN, 47, MARGIN + WIDTH, 47)
    draw_links(pdf, links, 31)
    pdf.showPage()
    pdf.save()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=SOURCE.with_suffix(".pdf"))
    render(parser.parse_args().output)


if __name__ == "__main__":
    main()
