from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

INPUT_PATH = Path("d:/NCS/MyPaper/NeSy/doc/manuscript_springer.docx")
OUTPUT_PATH = Path("d:/NCS/MyPaper/NeSy/doc/manuscript_springer_submission.docx")


def set_run_font(run, name="Times New Roman", size=10, bold=None, italic=None):
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if italic is not None:
        run.font.italic = italic


def set_table_header_shading(cell, fill="EDEDED"):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def add_toc_field(paragraph):
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), 'TOC \\o "1-3" \\h \\z \\u')

    run = OxmlElement("w:r")
    text = OxmlElement("w:t")
    text.text = "Right-click and Update Field to build Table of Contents"
    run.append(text)
    fld.append(run)
    paragraph._p.append(fld)


def insert_paragraph_after(paragraph):
    new_p = OxmlElement("w:p")
    paragraph._p.addnext(new_p)
    return paragraph._parent.add_paragraph()


def main():
    doc = Document(str(INPUT_PATH))

    # Page setup: A4 + Springer-like margins
    for section in doc.sections:
        section.page_width = Cm(21.0)
        section.page_height = Cm(29.7)
        section.top_margin = Cm(2.5)
        section.bottom_margin = Cm(2.5)
        section.left_margin = Cm(2.5)
        section.right_margin = Cm(2.5)

    # Base style setup
    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Times New Roman"
    normal_style._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    normal_style.font.size = Pt(10)

    # Harmonize heading styles for TOC
    h1 = doc.styles["Heading 1"]
    h1.font.name = "Times New Roman"
    h1._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    h1.font.size = Pt(13)
    h1.font.bold = True

    h2 = doc.styles["Heading 2"]
    h2.font.name = "Times New Roman"
    h2._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    h2.font.size = Pt(11)
    h2.font.bold = True

    # Format all paragraphs
    for p in doc.paragraphs:
        style_name = p.style.name if p.style else ""

        if style_name in {"Title"}:
            for run in p.runs:
                set_run_font(run, size=16, bold=True)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(12)
            continue

        if style_name in {"Author"}:
            for run in p.runs:
                set_run_font(run, size=10)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(6)
            continue

        if style_name in {"Abstract Title"}:
            for run in p.runs:
                set_run_font(run, size=11, bold=True)
            p.paragraph_format.space_after = Pt(4)
            continue

        if style_name in {"Image Caption", "Table Caption"}:
            for run in p.runs:
                set_run_font(run, size=9, italic=True)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(6)
            continue

        # Body-like styles
        for run in p.runs:
            set_run_font(run, size=10)
        p.paragraph_format.line_spacing = 1.15
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(6)

    # Insert TOC block after abstract paragraph if not already present
    toc_exists = any("TOC" in (p.text or "") for p in doc.paragraphs)
    if not toc_exists:
        anchor_idx = None
        for i, p in enumerate(doc.paragraphs):
            if p.style and p.style.name == "Abstract":
                anchor_idx = i
                break

        if anchor_idx is not None:
            anchor = doc.paragraphs[anchor_idx]
            toc_title = insert_paragraph_after(anchor)
            toc_title.text = "Table of Contents"
            for run in toc_title.runs:
                set_run_font(run, size=12, bold=True)
            toc_title.alignment = WD_ALIGN_PARAGRAPH.LEFT
            toc_title.paragraph_format.space_before = Pt(8)
            toc_title.paragraph_format.space_after = Pt(4)

            toc_field_para = insert_paragraph_after(toc_title)
            add_toc_field(toc_field_para)
            toc_field_para.paragraph_format.space_after = Pt(10)

    # Format all tables in Springer-like visual style
    table_style_candidates = ["Table Grid", "TableGrid", "Normal Table", "Table Normal"]
    for table in doc.tables:
        styled = False
        for candidate in table_style_candidates:
            try:
                table.style = candidate
                styled = True
                break
            except KeyError:
                continue
        if not styled:
            # Keep original style when target styles are unavailable.
            pass
        table.autofit = True

        if len(table.rows) > 0:
            header = table.rows[0]
            for cell in header.cells:
                cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                set_table_header_shading(cell)
                for p in cell.paragraphs:
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    p.paragraph_format.line_spacing = 1.0
                    p.paragraph_format.space_before = Pt(0)
                    p.paragraph_format.space_after = Pt(0)
                    for run in p.runs:
                        set_run_font(run, size=9, bold=True)

        for row in table.rows[1:]:
            for cell in row.cells:
                cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                for p in cell.paragraphs:
                    p.paragraph_format.line_spacing = 1.0
                    p.paragraph_format.space_before = Pt(0)
                    p.paragraph_format.space_after = Pt(0)
                    for run in p.runs:
                        set_run_font(run, size=9)

    doc.save(str(OUTPUT_PATH))
    print(f"saved={OUTPUT_PATH}")


if __name__ == "__main__":
    main()
