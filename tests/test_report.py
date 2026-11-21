"""Report content boundaries and editable Word layout contracts."""
from pathlib import Path

import pytest


def sample_content():
    return {
        "title": "旅行商问题多范式人工智能实验",
        "subtitle": "人工智能基础课程实践报告",
        "author": "学号：待填写 姓名：待填写",
        "chapters": [{
            "title": "第一章 问题定义",
            "blocks": [{"type": "paragraph", "text": "旅行商 TSP 问题 123"}],
            "sections": [{"title": "1.1 数学模型", "blocks": [
                {"type": "paragraph", "text": "路径长度"},
                {"type": "equation", "text": "L(π) = ∑ᵢ d(πᵢ, πᵢ₊₁)", "number": "1"},
                {"type": "table", "caption": "表1 算法配置", "headers": ["算法", "评价次数"],
                 "rows": [["最近邻", 1], ["遗传算法", 2000]]},
            ]}],
        }],
        "references": ["[1] 算法文献 2026"],
    }


def test_body_count_excludes_headings_captions_tables_and_references():
    from report.build import count_body_han
    assert count_body_han(sample_content()) == 9


def test_builder_produces_editable_a4_chinese_report_with_native_equation(tmp_path):
    from docx import Document
    from docx.oxml.ns import qn
    from report.build import build_report
    target = tmp_path / "课程报告.docx"
    manifest = build_report(sample_content(), target)
    document = Document(target)
    assert manifest["body_han_count"] == 9
    assert manifest["tables"] == 1
    assert manifest["equations"] == 1
    assert manifest["figures"] == 0
    assert document.sections[0].page_width.cm == pytest.approx(21, abs=.01)
    assert document.sections[0].page_height.cm == pytest.approx(29.7, abs=.01)
    normal = document.styles["Normal"]
    assert normal.font.size.pt == 11
    assert normal.paragraph_format.line_spacing == 1.5
    assert normal.element.rPr.rFonts.get(qn("w:eastAsia")) == "宋体"
    for name in ["Title", "Subtitle", "Heading 1", "Heading 2"]:
        assert str(document.styles[name].font.color.rgb) == "000000"
        assert not document.styles[name].element.xpath(".//w:pBdr")
        assert document.styles[name].font.italic is False
    assert len(document.tables) == 1
    xml = document.element.xml
    assert "m:oMath" in xml
    assert "L(π)" in xml
    assert "tblHeader" in xml
    assert "cantSplit" in xml
    assert "评价次数" in xml
    assert "PAGE" in document.sections[0].footer._element.xml
    assert document.sections[0].different_first_page_header_footer


def test_figure_is_sized_to_page_and_kept_with_its_caption(tmp_path):
    from PIL import Image
    from docx import Document
    from report.build import build_report
    figure = tmp_path / "figure.png"
    Image.new("RGB", (900, 450), "white").save(figure)
    content = sample_content()
    content["chapters"][0]["blocks"].append(
        {"type": "figure", "path": "figure.png", "caption": "图1 路径比较", "width_cm": 90})
    out = tmp_path / "illustrated.docx"
    manifest = build_report(content, out, root=tmp_path)
    doc = Document(out)
    assert manifest["figures"] == 1
    assert doc.inline_shapes[0].width.cm <= 16.01
    picture_paragraph = next(p for p in doc.paragraphs if p._p.xpath(".//w:drawing"))
    assert picture_paragraph.paragraph_format.keep_with_next is True
    caption = next(p for p in doc.paragraphs if p.text == "图1 路径比较")
    assert caption.paragraph_format.keep_together is True


def test_content_validation_prevents_silently_omitting_results(tmp_path):
    from report.build import build_report
    content = sample_content()
    content["chapters"][0]["blocks"].append({"type": "typo", "text": "不可丢弃"})
    with pytest.raises(ValueError, match="block"):
        build_report(content, tmp_path / "bad.docx")
    content = sample_content()
    table = content["chapters"][0]["sections"][0]["blocks"][-1]
    table["rows"] = [["缺少一列"]]
    with pytest.raises(ValueError, match="table"):
        build_report(content, tmp_path / "bad-table.docx")


def test_preview_rasterizes_the_exported_pdf_and_creates_contact_sheet(tmp_path):
    from reportlab.pdfgen import canvas
    from report.build import render_pdf_preview
    pdf = tmp_path / "two-pages.pdf"
    c = canvas.Canvas(str(pdf))
    c.drawString(72, 700, "page one")
    c.showPage()
    c.drawString(72, 700, "page two")
    c.save()
    result = render_pdf_preview(pdf, tmp_path / "preview", dpi=90)
    assert result["pages"] == 2
    assert len(list((tmp_path / "preview").glob("page-*.png"))) == 2
    assert Path(result["contact_sheet"]).is_file()
