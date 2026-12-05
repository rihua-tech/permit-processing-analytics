"""Render decision_brief.md with ReportLab.

Run `python reports/generate_decision_brief.py` in an environment with ReportLab.
The Markdown headings, tables, and links supply the PDF content.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib.colors import HexColor, white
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
INK = HexColor("#1F2D3A")
MUTED = HexColor("#556676")
LINE = HexColor("#DDE4EA")
TEAL, TEAL_BG = HexColor("#0B7D76"), HexColor("#ECF6F5")
BLUE, BLUE_BG = HexColor("#2B62A3"), HexColor("#EEF3FA")
GRAY = HexColor("#B9C3CD")
AMBER, AMBER_BG = HexColor("#9A5B00"), HexColor("#FDF4E3")
GREEN, GREEN_BG = HexColor("#2E7D4F"), HexColor("#EDF6F0")
RED, RED_BG = HexColor("#B0402E"), HexColor("#FBEFEC")
TABLE_BG = HexColor("#EEF2F6")
PAGE_WIDTH, PAGE_HEIGHT = letter
MARGIN, GAP = 40, 16
WIDTH = PAGE_WIDTH - 2 * MARGIN
COLUMN = (WIDTH - GAP) / 2
REGULAR, MEDIUM, SEMIBOLD = "BriefSans", "BriefSans-Medium", "BriefSans-Semibold"
FIRA_FILES = ("FiraSans-Regular.ttf", "FiraSans-Medium.ttf", "FiraSans-SemiBold.ttf")


def find_fira_fonts() -> tuple[Path, ...] | None:
    """Find a complete, static Fira Sans family in an override or installed font directory."""
    override = os.environ.get("BRIEF_FONT_DIR")
    if override:
        files = tuple(Path(override).expanduser() / name for name in FIRA_FILES)
        if all(path.is_file() for path in files):
            return files
        raise ValueError("BRIEF_FONT_DIR must contain the three Fira Sans TTF files")

    if os.name == "nt":
        local_data = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
        directories = (
            local_data / "Microsoft" / "Windows" / "Fonts",
            Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts",
        )
    else:
        data_home = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
        directories = (
            data_home / "fonts",
            Path.home() / ".fonts",
            Path("/usr/local/share/fonts"),
            Path("/usr/share/fonts"),
        )
    for directory in directories:
        for regular in directory.rglob(FIRA_FILES[0]):
            files = tuple(regular.with_name(name) for name in FIRA_FILES)
            if all(path.is_file() for path in files):
                return files
    return None


def register_fonts() -> None:
    files = find_fira_fonts()
    if files is None:
        print("Fira Sans not found. Using the PDF standard Helvetica fallback.", file=sys.stderr)
        registerFont(Font(REGULAR, "Helvetica", "WinAnsiEncoding"))
        registerFont(Font(MEDIUM, "Helvetica", "WinAnsiEncoding"))
        registerFont(Font(SEMIBOLD, "Helvetica-Bold", "WinAnsiEncoding"))
    else:
        for name, path in zip((REGULAR, MEDIUM, SEMIBOLD), files, strict=True):
            registerFont(TTFont(name, str(path)))
    registerFontFamily(REGULAR, normal=REGULAR, bold=SEMIBOLD)


def label(pdf, x, y, text, size=10, color=INK, *, font=REGULAR, right=False):
    pdf.setFillColor(color)
    pdf.setFont(font, size)
    draw = pdf.drawRightString if right else pdf.drawString
    draw(x, y, text)


def paragraph(pdf, x, top, width, text, size=10, color=INK, *, leading=None, bold_color=None):
    plain = escape(" ".join(text.replace("`", "").split()))
    bold = r"<b>\1</b>"
    if bold_color is not None:
        bold = rf'<font color="{bold_color.hexval()}">{bold}</font>'
    markup = re.sub(r"\*\*(.+?)\*\*", bold, plain)
    style = ParagraphStyle(
        "Brief",
        fontName=REGULAR,
        fontSize=size,
        leading=leading or round(size * 1.34, 1),
        textColor=color,
    )
    block = Paragraph(markup, style)
    _, height = block.wrap(width, PAGE_HEIGHT)
    bottom = top - height
    block.drawOn(pdf, x, bottom)
    return bottom


def rule(pdf, x1, y1, x2, y2, color=LINE):
    pdf.setStrokeColor(color)
    pdf.setLineWidth(0.7)
    pdf.line(x1, y1, x2, y2)


def panel(pdf, x, top, width, height, radius, color):
    pdf.setFillColor(color)
    pdf.roundRect(x, top - height, width, height, radius, stroke=0, fill=1)


def table_rows(table):
    lines = table.splitlines()
    return [[cell.strip() for cell in row.strip("|").split("|")] for row in (lines[0], *lines[2:])]


def draw_header(pdf, title, subtitle, brief_date, caveat):
    pdf.setFillColor(NAVY)
    pdf.rect(0, PAGE_HEIGHT - 78, PAGE_WIDTH, 78, stroke=0, fill=1)
    label(pdf, MARGIN, PAGE_HEIGHT - 33, title, 23, white, font=SEMIBOLD)
    label(pdf, MARGIN, PAGE_HEIGHT - 51, subtitle, 12, white, font=MEDIUM)
    label(pdf, MARGIN, PAGE_HEIGHT - 67, brief_date, 9.5, HexColor("#B8C6D4"))

    top = PAGE_HEIGHT - 88
    panel(pdf, MARGIN, top, WIDTH, 24, 5, AMBER_BG)
    pdf.setFillColor(AMBER)
    pdf.circle(MARGIN + 14, top - 12, 6, stroke=0, fill=1)
    pdf.setFillColor(white)
    pdf.setFont(SEMIBOLD, 9)
    pdf.drawCentredString(MARGIN + 14, top - 15.2, "i")
    label(pdf, MARGIN + 27, top - 15.5, caveat, 10, AMBER, font=MEDIUM)
    return top - 36


def draw_chart(pdf, x, top, width, heading, rows, accent):
    label(pdf, x, top - 10, heading, 9.5, font=SEMIBOLD)
    origin = x + 104
    span = width - 136
    maximum = max(float(value) for _, value in rows)
    y = top - 20
    for model, value in rows:
        y -= 19
        is_model = model == "XGBoost"
        font = SEMIBOLD if is_model else REGULAR
        label(pdf, x, y + 2.5, model, 9.5, INK if is_model else MUTED, font=font)
        length = span * float(value) / maximum
        panel(pdf, origin, y + 12, length, 12, 3, accent if is_model else GRAY)
        label(pdf, origin + length + 5, y + 2.5, value, 9.5, font=font)
    return y - 8


def draw_statistics(pdf, x, top, width, headline, accent):
    statistics = []
    for item in headline.split(" · "):
        figure, context = item.removeprefix("**").split("** ")
        number, unit = figure.split(" ", 1)
        caption = context.capitalize()
        number_width = stringWidth(number, SEMIBOLD, 27)
        stat_width = max(
            number_width + 4 + stringWidth(unit, MEDIUM, 10),
            stringWidth(caption, REGULAR, 9.5),
        )
        color = NAVY if context.startswith("actual") else accent
        statistics.append((number, unit, caption, color, number_width, stat_width))
    first, second = statistics
    first_right = x + first[-1]
    second_x = min(max(x + width / 2, first_right + 18), x + width + 10 - second[-1])
    if second_x < first_right + 6:
        raise ValueError("The comparison figures or captions overlap")
    for stat_x, (number, unit, caption, color, number_width, _) in zip(
        (x, second_x), statistics, strict=True
    ):
        label(pdf, stat_x, top - 56, number, 27, color, font=SEMIBOLD)
        label(pdf, stat_x + number_width + 4, top - 56, unit, 10, color, font=MEDIUM)
        label(pdf, stat_x, top - 71, caption, 9.5, MUTED)


def draw_comparison(pdf, x, top, bottom, section, accent, background):
    heading, headline, description, caption, table, takeaway = section.strip().split("\n\n")
    panel(pdf, x, top, COLUMN, top - bottom, 8, background)
    panel(pdf, x, top, COLUMN, 4, 2, accent)
    inner_x, inner_width = x + 14, COLUMN - 28
    label(pdf, inner_x, top - 24, heading, 12.5, NAVY, font=SEMIBOLD)
    draw_statistics(pdf, inner_x, top, inner_width, headline, accent)
    chart_top = top - 107
    if paragraph(pdf, inner_x, top - 80, inner_width, description, 9.5, MUTED) < chart_top:
        raise ValueError("The comparison description overlaps its chart")
    y = draw_chart(
        pdf,
        inner_x,
        chart_top,
        inner_width,
        caption.removeprefix("### "),
        table_rows(table)[1:],
        accent,
    )
    rule(pdf, inner_x, y, inner_x + inner_width, y)
    if paragraph(pdf, inner_x, y - 6, inner_width, takeaway) < bottom + 7:
        raise ValueError("The comparison takeaway extends beyond its card")


def draw_permit_types(pdf, top, section):
    heading, table, note = section.strip().split("\n\n")
    label(pdf, MARGIN, top, heading, 13, NAVY, font=SEMIBOLD)
    header, *rows = table_rows(table)
    widths = [
        max(fraction * WIDTH, stringWidth(cell, SEMIBOLD, 10) + 6)
        for fraction, cell in zip((0.17, 0.19, 0.20, 0.18), header[1:], strict=True)
    ]
    widths.insert(0, WIDTH - sum(widths))
    table_top = top - 10
    panel(pdf, MARGIN, table_top, WIDTH, 22, 4, TABLE_BG)
    y = table_top - 22
    for index, row in enumerate((header, *rows)):
        x = MARGIN
        for column, (column_width, value) in enumerate(zip(widths, row, strict=True)):
            right = column > 0
            label(
                pdf,
                x + (column_width - 10 if right else 10),
                y + 6,
                value,
                color=NAVY if index == 0 else INK,
                font=SEMIBOLD if index == 0 else REGULAR,
                right=right,
            )
            x += column_width
        if index:
            rule(pdf, MARGIN, y, MARGIN + WIDTH, y)
        y -= 19
    return paragraph(pdf, MARGIN, y + 12, WIDTH, note, 9.5, MUTED)


def draw_takeaways(pdf, top, section):
    heading, *statements = section.strip().split("\n\n")
    label(pdf, MARGIN, top, heading, 13, NAVY, font=SEMIBOLD)
    card_top = top - 10
    card_bottom = card_top - 52
    styles = ((GREEN, GREEN_BG), (RED, RED_BG))
    for index, (statement, (color, background)) in enumerate(zip(statements, styles, strict=True)):
        x = MARGIN + index * (COLUMN + GAP)
        panel(pdf, x, card_top, COLUMN, 52, 6, background)
        cx, cy = x + 16, card_top - 16
        pdf.setFillColor(color)
        pdf.circle(cx, cy, 6.5, stroke=0, fill=1)
        pdf.setStrokeColor(white)
        pdf.setLineWidth(1.5)
        if index == 0:
            pdf.lines([(cx - 3, cy, cx - 0.8, cy - 2.4), (cx - 0.8, cy - 2.4, cx + 3.2, cy + 2.4)])
        else:
            pdf.lines(
                [
                    (cx - 2.6, cy - 2.6, cx + 2.6, cy + 2.6),
                    (cx - 2.6, cy + 2.6, cx + 2.6, cy - 2.6),
                ]
            )
        bottom = paragraph(pdf, x + 30, card_top - 8, COLUMN - 42, statement, bold_color=color)
        if bottom < card_bottom + 3:
            raise ValueError("A business takeaway extends beyond its card")
    return card_bottom


def draw_limitations(pdf, top, heading, notes):
    label(pdf, MARGIN, top, heading, 13, NAVY, font=SEMIBOLD)
    y = top - 10
    for index, note in enumerate(notes):
        y = paragraph(pdf, MARGIN, y, WIDTH, note, 9.5, leading=12.6, bold_color=NAVY) - 5
        if index < len(notes) - 1:
            rule(pdf, MARGIN, y, MARGIN + WIDTH, y)
            y -= 6
    return y


def draw_links(pdf, text, y):
    x = MARGIN
    for title, target in re.findall(r"\[([^\]]+)\]\(([^)]+)\)", text):
        if not target.startswith("https://"):
            path, separator, fragment = target.partition("#")
            relative = (SOURCE.parent / path).resolve().relative_to(REPO)
            target = f"{REPOSITORY}/blob/main/{relative.as_posix()}{separator}{fragment}"
        label(pdf, x, y, title, 9.5, TEAL, font=MEDIUM)
        width = stringWidth(title, MEDIUM, 9.5)
        if x + width > PAGE_WIDTH - MARGIN:
            raise ValueError("The source links extend beyond the footer")
        pdf.linkURL(target, (x, y - 2, x + width, y + 10), relative=0)
        x += width + 22


def render(output: Path) -> None:
    register_fonts()
    text = SOURCE.read_text(encoding="utf-8")
    front, regression, forecast, permit_types, takeaways, limitations = text.split("\n## ")
    title, subtitle, brief_date, caveat = front.strip().split("\n\n")
    title = title.removeprefix("# ")
    heading, *notes, links = limitations.strip().split("\n\n")
    pdf = Canvas(
        str(output), pagesize=letter, pageCompression=1, invariant=1, initialFontName=REGULAR
    )
    pdf.setTitle(title)
    pdf.setSubject(subtitle)
    pdf.setAuthor(title)

    top = draw_header(pdf, title, subtitle, brief_date, caveat)
    card_bottom = top - 246
    draw_comparison(pdf, MARGIN, top, card_bottom, regression, TEAL, TEAL_BG)
    draw_comparison(pdf, MARGIN + COLUMN + GAP, top, card_bottom, forecast, BLUE, BLUE_BG)
    top = draw_permit_types(pdf, card_bottom - 22, permit_types)
    top = draw_takeaways(pdf, top - 20, takeaways)
    footer_rule = 42
    if draw_limitations(pdf, top - 20, heading, notes) < footer_rule + 8:
        raise ValueError("The disclosures overlap the source links")
    rule(pdf, MARGIN, footer_rule, MARGIN + WIDTH, footer_rule)
    draw_links(pdf, links, 26)
    inset = 0.5
    pdf.setStrokeColor(HexColor("#CBD5E1"))
    pdf.setLineWidth(0.6)
    pdf.rect(inset, inset, PAGE_WIDTH - 2 * inset, PAGE_HEIGHT - 2 * inset, stroke=1, fill=0)
    pdf.showPage()
    pdf.save()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=SOURCE.with_suffix(".pdf"))
    render(parser.parse_args().output)


if __name__ == "__main__":
    main()
