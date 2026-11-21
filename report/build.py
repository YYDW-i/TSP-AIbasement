"""Build an editable Chinese course report, then export that DOCX to PDF.

Content schema (all paths resolve from repository root unless --root given):
{title, subtitle, author, chapters:[{title, blocks:[], sections:[{title,blocks:[]}]}],
 references:[str]}. Blocks are paragraph{text}, equation{text,number?},
figure{path,caption,width_cm?}, table{caption,headers,rows,col_widths_cm?}.
Only paragraph blocks contribute to body_han_count. Equations accept Unicode
linear mathematical notation and are stored as native editable Word OMML.

Run with the bundled Python interpreter. PDF export first logs the packaged
DOCX renderer attempt, then uses a new hidden Microsoft Word COM instance.
PDF previews always rasterize that exported PDF, never an independently
recreated document.
"""
import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_NAME = "学号待填写+姓名待填写+实践作业.docx"
RUNTIME = Path(r"C:\Program Files\WindowsApps\OpenAI.CodexPrimaryRuntime.v26-1119-907-0_26.1119.907.0_x64__3k8sg7r9htsxt\dependencies")
DOCUMENT_SKILL = Path(r"C:\Users\dell\.codex\plugins\cache\openai-primary-runtime\documents\26.1119.11507\skills\documents")
HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")


def _block_groups(content):
    for chapter in content.get("chapters", []):
        yield chapter.get("blocks", [])
        for section in chapter.get("sections", []):
            yield section.get("blocks", [])


def count_body_han(content):
    """Count Chinese characters in body paragraph blocks only."""
    return sum(len(HAN.findall(block.get("text", "")))
               for blocks in _block_groups(content) for block in blocks
               if block.get("type") == "paragraph")


def _font(style, east_asia="宋体", size=11, bold=False):
    style.font.name = "Times New Roman"
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.italic = False
    style.font.underline = False
    style.font.color.rgb = RGBColor(0, 0, 0)
    fonts = style.element.get_or_add_rPr().get_or_add_rFonts()
    fonts.set(qn("w:eastAsia"), east_asia)
    fonts.set(qn("w:ascii"), "Times New Roman")
    fonts.set(qn("w:hAnsi"), "Times New Roman")
    for attribute in list(fonts.attrib):
        if attribute.endswith("Theme") or attribute.endswith("cstheme"):
            del fonts.attrib[attribute]
    # The bundled default template includes a blue Title border and italic
    # Subtitle; these conflict with the requested plain academic cover.
    for border in style.element.xpath(".//w:pBdr"):
        border.getparent().remove(border)
    style.paragraph_format.widow_control = True


def _setup(document):
    section = document.sections[0]
    section.page_width, section.page_height = Cm(21), Cm(29.7)
    section.top_margin, section.bottom_margin = Cm(2.3), Cm(2.2)
    section.left_margin = section.right_margin = Cm(2.5)
    section.header_distance = section.footer_distance = Cm(1.0)
    section.different_first_page_header_footer = True
    styles = document.styles
    _font(styles["Normal"])
    body = styles["Normal"].paragraph_format
    body.line_spacing, body.space_after = 1.5, Pt(0)
    body.first_line_indent = Pt(22)
    for name, size in [("Title", 22), ("Subtitle", 14),
                       ("Heading 1", 16), ("Heading 2", 13)]:
        _font(styles[name], "黑体" if name != "Subtitle" else "宋体", size,
              bold=name != "Subtitle")
        fmt = styles[name].paragraph_format
        fmt.first_line_indent = Pt(0)
        fmt.line_spacing = 1.2
        fmt.space_before = Pt(14 if name == "Heading 1" else 9)
        fmt.space_after = Pt(7 if name == "Heading 1" else 5)
        fmt.keep_with_next = True
    _font(styles["Caption"], size=10)
    caption = styles["Caption"].paragraph_format
    caption.first_line_indent = Pt(0)
    caption.line_spacing = 1.15
    caption.space_before, caption.space_after = Pt(3), Pt(7)
    caption.keep_together = True
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer.paragraph_format.first_line_indent = Pt(0)
    run = footer.add_run()
    run.font.size = Pt(9)
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    field_run = OxmlElement("w:r")
    text = OxmlElement("w:t")
    text.text = "1"
    field_run.append(text)
    field.append(field_run)
    run._r.addnext(field)
    # Regenerate fields when opening in Word; the export script also updates.
    update = OxmlElement("w:updateFields")
    update.set(qn("w:val"), "true")
    document.settings.element.append(update)
    document.core_properties.author = "学号待填写 姓名待填写"
    document.core_properties.title = "旅行商问题多范式人工智能实验报告"
    document.core_properties.comments = ""


def _cover(document, content):
    p = document.add_paragraph(content.get("cover_title", content["title"]), "Title")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Cm(4.2)
    p.paragraph_format.space_after = Pt(24)
    if content.get("subtitle"):
        p = document.add_paragraph(content["subtitle"], "Subtitle")
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(60)
    for text in [content.get("author", "学号：待填写 姓名：待填写"),
                 content.get("course", "人工智能基础（2026—2027学年第一学期）"),
                 content.get("date", "2026年11月")]:
        p = document.add_paragraph(text)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Pt(0)
        p.paragraph_format.space_after = Pt(12)
    body_section = document.add_section(WD_SECTION.NEW_PAGE)
    body_section.different_first_page_header_footer = False
    numbering = OxmlElement("w:pgNumType")
    numbering.set(qn("w:start"), "1")
    body_section._sectPr.append(numbering)


def _caption(document, text, above=False):
    p = document.add_paragraph(str(text), "Caption")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = above
    p.paragraph_format.keep_together = True
    return p


def _equation(document, block):
    p = document.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.keep_together = True
    math_para = OxmlElement("m:oMathPara")
    properties = OxmlElement("m:oMathParaPr")
    justification = OxmlElement("m:jc")
    justification.set(qn("m:val"), "center")
    properties.append(justification)
    math_para.append(properties)
    formula = OxmlElement("m:oMath")
    math_run = OxmlElement("m:r")
    run_properties = OxmlElement("w:rPr")
    fonts = OxmlElement("w:rFonts")
    fonts.set(qn("w:ascii"), "Cambria Math")
    fonts.set(qn("w:hAnsi"), "Cambria Math")
    run_properties.append(fonts)
    math_run.append(run_properties)
    text = OxmlElement("m:t")
    text.set(qn("xml:space"), "preserve")
    suffix = "    ("+str(block["number"])+")" if block.get("number") else ""
    text.text = str(block["text"])+suffix
    math_run.append(text)
    formula.append(math_run)
    math_para.append(formula)
    p._p.append(math_para)


def _table(document, block, text_width_cm):
    headers, rows = block.get("headers", []), block.get("rows", [])
    if not headers or any(len(row) != len(headers) for row in rows):
        raise ValueError("table rows must match a nonempty header")
    if block.get("caption"):
        _caption(document, block["caption"], above=True)
    table = document.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    widths = block.get("col_widths_cm")
    if widths is None:
        # Compact numeric columns, more room for descriptive labels.
        weights = [min(26, max(5, max(len(str(row[j]))
                     for row in [headers, *rows]))) for j in range(len(headers))]
        widths = [text_width_cm * w / sum(weights) for w in weights]
    if len(widths) != len(headers) or any(float(w) <= 0 for w in widths):
        raise ValueError("invalid table column widths")
    factor = min(1., text_width_cm/sum(float(w) for w in widths))
    widths = [float(w)*factor for w in widths]
    for column, width in zip(table.columns, widths):
        column.width = Cm(width)
    for i, row_data in enumerate([headers, *rows]):
        row = table.rows[0] if i == 0 else table.add_row()
        properties = row._tr.get_or_add_trPr()
        no_split = OxmlElement("w:cantSplit")
        properties.append(no_split)
        if i == 0:
            repeat = OxmlElement("w:tblHeader")
            properties.append(repeat)
        for j, value in enumerate(row_data):
            cell = row.cells[j]
            cell.width = Cm(widths[j])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            cell.text = str(value)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = Pt(0)
            p.paragraph_format.line_spacing = 1.15
            # 首尾至少保留若干数据行，允许长表自然跨页并重复表头，减少大块空白。
            p.paragraph_format.keep_with_next = i < 3 or len(rows)-3 <= i < len(rows)
            p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(4)
            for run in p.runs:
                run.font.size = Pt(10)
                run.font.bold = i == 0
            if i == 0:
                borders = OxmlElement("w:tcBorders")
                border = OxmlElement("w:bottom")
                border.set(qn("w:val"), "single")
                border.set(qn("w:sz"), "6")
                border.set(qn("w:color"), "000000")
                borders.append(border)
                cell._tc.get_or_add_tcPr().append(borders)
    # User-requested academic three-line tables: no vertical/grid borders.
    borders = OxmlElement("w:tblBorders")
    for edge in ["top", "left", "bottom", "right", "insideH", "insideV"]:
        border = OxmlElement("w:"+edge)
        border.set(qn("w:val"), "single" if edge in ("top", "bottom") else "nil")
        border.set(qn("w:sz"), "8")
        border.set(qn("w:color"), "000000")
        borders.append(border)
    table._tbl.tblPr.append(borders)
    margin = OxmlElement("w:tblCellMar")
    for edge in ["top", "left", "bottom", "right"]:
        item = OxmlElement("w:"+edge)
        item.set(qn("w:w"), "65")
        item.set(qn("w:type"), "dxa")
        margin.append(item)
    table._tbl.tblPr.append(margin)
    p = document.add_paragraph()
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = .35
    p.paragraph_format.first_line_indent = Pt(0)


def build_report(content, output, root=ROOT):
    """Write DOCX from explicit blocks and return a machine-readable manifest."""
    if not content.get("title") or not content.get("chapters"):
        raise ValueError("report needs title and chapters")
    document = Document()
    _setup(document)
    _cover(document, content)
    manifest = dict(body_han_count=count_body_han(content), figures=0, tables=0, equations=0)
    root = Path(root)
    section = document.sections[0]
    text_width_cm = (section.page_width-section.left_margin-section.right_margin)/360000

    def add_blocks(blocks):
        for block in blocks:
            kind = block.get("type")
            if kind == "paragraph":
                p = document.add_paragraph(str(block["text"]))
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            elif kind == "equation":
                _equation(document, block)
                manifest["equations"] += 1
            elif kind == "figure":
                path = root / block["path"]
                if not path.is_file():
                    raise FileNotFoundError(path)
                with Image.open(path) as image:
                    width, height = image.size
                width_cm = min(float(block.get("width_cm", 15.8)), text_width_cm)
                # Preserve aspect ratio and leave space for heading/caption.
                width_cm = min(width_cm, 18.0*width/height)
                if width_cm <= 0:
                    raise ValueError("figure width must be positive")
                p = document.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                fmt = p.paragraph_format
                fmt.first_line_indent, fmt.line_spacing = Pt(0), 1.
                fmt.space_before, fmt.space_after = Pt(6), Pt(0)
                fmt.keep_with_next = fmt.keep_together = True
                p.add_run().add_picture(str(path), width=Cm(width_cm))
                _caption(document, block.get("caption", ""))
                manifest["figures"] += 1
            elif kind == "table":
                _table(document, block, text_width_cm)
                manifest["tables"] += 1
            else:
                raise ValueError("unknown block type: "+str(kind))

    for chapter in content["chapters"]:
        document.add_heading(chapter["title"], level=1)
        add_blocks(chapter.get("blocks", []))
        for subsection in chapter.get("sections", []):
            document.add_heading(subsection["title"], level=2)
            add_blocks(subsection.get("blocks", []))
    if content.get("references"):
        document.add_heading("参考文献", level=1)
        for i, reference in enumerate(content["references"], 1):
            text = str(reference)
            if not re.match(r"^\[\d+\]", text):
                text = f"[{i}] {text}"
            p = document.add_paragraph(text)
            p.paragraph_format.first_line_indent = Pt(-18)
            p.paragraph_format.left_indent = Pt(18)
            p.paragraph_format.line_spacing = 1.2
            p.paragraph_format.space_after = Pt(5)
            for run in p.runs:
                run.font.size = Pt(10)
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    document.save(output)
    manifest["docx"] = str(output)
    return manifest


def attempt_packaged_render(docx, preview_dir):
    """Keep the renderer's actual diagnostic output before Word fallback."""
    preview_dir = Path(preview_dir)
    preview_dir.mkdir(parents=True, exist_ok=True)
    log = preview_dir / "packaged-render.log"
    command = [sys.executable, str(DOCUMENT_SKILL/"render_docx.py"), str(docx),
               "--output_dir", str(preview_dir/"packaged"), "--emit_pdf"]
    try:
        result = subprocess.run(command, capture_output=True, text=True,
                                encoding="utf-8", errors="replace", timeout=45)
        log.write_text(result.stdout+result.stderr, encoding="utf-8")
        return dict(returncode=result.returncode, log=str(log))
    except (subprocess.TimeoutExpired, OSError) as error:
        log.write_text(str(error), encoding="utf-8")
        return dict(returncode=-1, log=str(log))


def export_word_pdf(docx, pdf):
    """Export exactly this DOCX via a separate, hidden Word COM instance."""
    shell = shutil.which("pwsh.exe") or shutil.which("powershell.exe")
    if not shell:
        raise RuntimeError("PowerShell is required for Microsoft Word export")
    command = [shell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
               str(Path(__file__).with_name("export_word.ps1")),
               "-InputDocx", str(Path(docx).resolve()),
               "-OutputPdf", str(Path(pdf).resolve())]
    completed = subprocess.run(command, capture_output=True, text=True,
                               encoding="utf-8", errors="replace", timeout=120)
    if completed.returncode or not Path(pdf).is_file():
        raise RuntimeError("Word PDF export failed: "+completed.stdout+completed.stderr)
    return completed.stdout.strip()


def render_pdf_preview(pdf, output_dir, dpi=150):
    """Rasterize every exported PDF page with Poppler and make a contact sheet."""
    from pypdf import PdfReader
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    binary = RUNTIME/"native"/"poppler"/"Library"/"bin"/"pdftoppm.exe"
    if not binary.is_file():
        found = shutil.which("pdftoppm")
        if not found:
            raise RuntimeError("Poppler pdftoppm unavailable")
        binary = Path(found)
    # Only our own numbered page images are replaced; other files remain.
    for old in output_dir.glob("page-*.png"):
        if re.fullmatch(r"page-\d+\.png", old.name):
            old.unlink()
    completed = subprocess.run([str(binary), "-r", str(int(dpi)), "-png",
                                str(Path(pdf).resolve()), str(output_dir/"page")],
                               capture_output=True, timeout=60)
    if completed.returncode:
        raise RuntimeError(completed.stderr.decode("utf-8", errors="replace"))
    pages = sorted(output_dir.glob("page-*.png"),
                   key=lambda p: int(p.stem.split("-")[-1]))
    reader = PdfReader(pdf)
    if len(pages) != len(reader.pages) or not pages:
        raise RuntimeError("PDF raster page count does not match exported PDF")
    thumb_w, thumb_h, label = 330, 468, 26
    columns = min(3, len(pages))
    rows = math.ceil(len(pages)/columns)
    sheet = Image.new("RGB", (columns*(thumb_w+16)+16,
                              rows*(thumb_h+label+16)+16), "#e5e5e5")
    draw = ImageDraw.Draw(sheet)
    for i, page in enumerate(pages):
        left, top = 16+(i%columns)*(thumb_w+16), 16+(i//columns)*(thumb_h+label+16)
        with Image.open(page) as original:
            thumb = original.convert("RGB")
            thumb.thumbnail((thumb_w, thumb_h))
            sheet.paste(thumb, (left+(thumb_w-thumb.width)//2, top+label))
        draw.text((left, top+4), f"Page {i+1}", fill="black")
    contact = output_dir/"contact-sheet.png"
    sheet.save(contact)
    manifest = dict(pdf=str(Path(pdf).resolve()), pages=len(pages), dpi=dpi,
                    contact_sheet=str(contact), page_images=[str(p) for p in pages])
    (output_dir/"preview.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--content", type=Path, default=ROOT/"report"/"content.json")
    parser.add_argument("--output", type=Path, default=ROOT/"report"/DEFAULT_NAME)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--export-pdf", action="store_true")
    parser.add_argument("--preview-dir", type=Path, default=ROOT/"tmp"/"report-preview")
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args(argv)
    content = json.loads(args.content.read_text(encoding="utf-8-sig"))
    manifest = build_report(content, args.output, args.root)
    if args.export_pdf:
        manifest["packaged_renderer"] = attempt_packaged_render(args.output.resolve(), args.preview_dir)
        pdf = args.output.with_suffix(".pdf").resolve()
        export_word_pdf(args.output, pdf)
        manifest["preview"] = render_pdf_preview(pdf, args.preview_dir)
        manifest["pdf"] = str(pdf)
    serialized = json.dumps(manifest, ensure_ascii=False, indent=2)
    if args.manifest:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(serialized, encoding="utf-8")
    print(serialized)
    return manifest


if __name__ == "__main__":
    main()
