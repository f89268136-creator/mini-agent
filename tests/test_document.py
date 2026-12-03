"""文档文本提取回归测试：纯文本、PDF、DOCX、XLSX、PPTX 与安全边界。"""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

from mini_agent.utils.document import (
    DocumentExtractionError,
    extract_text,
    extract_text_from_bytes,
    is_ingest_name,
    supported_suffixes,
)


def _build_text_pdf(text: str = "Hello PDF") -> bytes:
    """构造一个最小可解析的 PDF，避免测试依赖 PDF 生成库。"""
    content = f"BT /F1 24 Tf 20 100 Td ({text}) Tj ET".encode("ascii")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length "
        + str(len(content)).encode("ascii")
        + b" >>\nstream\n"
        + content
        + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for index, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{index} 0 obj\n".encode("ascii") + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode("ascii")
    out += b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode("ascii")
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref}\n%%EOF\n"
    ).encode("ascii")
    return bytes(out)


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


class DocumentExtractionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_plain_text_and_suffix_helpers(self) -> None:
        path = self.root / "notes.md"
        path.write_text("# 标题\n\n正文内容", encoding="utf-8")
        self.assertIn("正文内容", extract_text(path))
        self.assertTrue(is_ingest_name("a.pdf"))
        self.assertTrue(is_ingest_name("a.PDF"))
        self.assertFalse(is_ingest_name("a.exe"))
        self.assertIn(".pdf", supported_suffixes())
        self.assertEqual(
            extract_text_from_bytes("memo.txt", "内存里的文本".encode()),
            "内存里的文本",
        )

    def test_binary_content_rejected_for_text_suffix(self) -> None:
        path = self.root / "fake.txt"
        path.write_bytes(b"\x00\x01\x02binary")
        with self.assertRaises(DocumentExtractionError):
            extract_text(path)

    def test_unsupported_suffix_rejected(self) -> None:
        path = self.root / "setup.exe"
        path.write_bytes(b"MZ")
        with self.assertRaises(DocumentExtractionError):
            extract_text(path)

    def test_truncation_marks_text(self) -> None:
        path = self.root / "long.txt"
        path.write_text("abcdef", encoding="utf-8")
        text = extract_text(path, max_chars=3)
        self.assertTrue(text.startswith("abc"))
        self.assertIn("已截断", text)

    def test_pdf_text(self) -> None:
        if not _has_module("pypdf"):
            self.skipTest("pypdf 未安装")
        path = self.root / "report.pdf"
        path.write_bytes(_build_text_pdf("quarter target"))
        text = extract_text(path)
        self.assertIn("quarter target", text)
        self.assertIn("Page 1", text)

    def test_docx_text(self) -> None:
        if not _has_module("docx"):
            self.skipTest("python-docx 未安装")
        from docx import Document

        path = self.root / "brief.docx"
        document = Document()
        document.add_paragraph("季度目标是星火计划。")
        table = document.add_table(rows=1, cols=2)
        table.cell(0, 0).text = "负责人"
        table.cell(0, 1).text = "张三"
        document.save(path)

        text = extract_text(path)
        self.assertIn("季度目标是星火计划。", text)
        self.assertIn("负责人", text)

        from_bytes = extract_text_from_bytes("brief.docx", path.read_bytes())
        self.assertIn("季度目标是星火计划。", from_bytes)

    def test_xlsx_text(self) -> None:
        if not _has_module("openpyxl"):
            self.skipTest("openpyxl 未安装")
        from openpyxl import Workbook

        path = self.root / "plan.xlsx"
        workbook = Workbook()
        sheet = workbook.active
        sheet.title = "季度"
        sheet["A1"] = "目标"
        sheet["B1"] = "星火计划"
        workbook.save(path)

        text = extract_text(path)
        self.assertIn("--- Sheet: 季度 ---", text)
        self.assertIn("目标\t星火计划", text)

    def test_pptx_text(self) -> None:
        if not _has_module("pptx"):
            self.skipTest("python-pptx 未安装")
        from pptx import Presentation
        from pptx.util import Inches

        path = self.root / "deck.pptx"
        presentation = Presentation()
        slide = presentation.slides.add_slide(presentation.slide_layouts[6])
        box = slide.shapes.add_textbox(Inches(1), Inches(1), Inches(4), Inches(1))
        box.text_frame.text = "季度目标是星火计划"
        presentation.save(path)

        text = extract_text(path)
        self.assertIn("--- Slide 1 ---", text)
        self.assertIn("季度目标是星火计划", text)


if __name__ == "__main__":
    unittest.main()
