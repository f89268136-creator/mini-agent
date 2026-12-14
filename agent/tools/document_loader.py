"""Document loading and block-aware chunking for the RAG knowledge base.

The knowledge base historically accepted one text string and split it with a
Markdown-oriented regex.  This module adds a format dispatch layer and keeps
document structure until chunking time:

    document -> blocks (heading/paragraph/table/code) -> chunks

Supported now: text/Markdown, CSV, DOCX, XLSX and text-based PDF.  PDF table
extraction and OCR are deliberately out of scope for this first implementation;
PDF pages are still represented as page-tagged paragraph blocks.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field

from .text_clean import HTML_SUFFIXES, decode_text, normalize_text, strip_html
from pathlib import Path
from typing import Any

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")
_SENTENCE_RE = re.compile(r"(?<=[。！？!?；;])\s*|(?<=\.)\s+")

TEXT_SUFFIXES = frozenset(
    {
        ".txt", ".md", ".markdown", ".rst", ".log",
        ".py", ".js", ".ts", ".java", ".c", ".h", ".cpp",
        ".go", ".rs", ".sql", ".html", ".css",
    }
)
DOCUMENT_SUFFIXES = frozenset(
    set(TEXT_SUFFIXES) | {".csv", ".tsv", ".docx", ".xlsx", ".pdf"}
)


@dataclass(slots=True)
class DocumentBlock:
    kind: str
    text: str = ""
    heading: str = ""
    level: int = 0
    page: int = 0
    sheet: str = ""
    row_start: int = 0
    row_end: int = 0
    table_id: str = ""
    columns: list[str] = field(default_factory=list)
    rows: list[list[str]] = field(default_factory=list)
    start_line: int = 0
    end_line: int = 0


@dataclass(slots=True)
class LoadedDocument:
    source: str
    doc_type: str
    blocks: list[DocumentBlock]


@dataclass(slots=True)
class ChunkDraft:
    text: str
    heading: str = ""
    start_line: int = 0
    end_line: int = 0
    page: int = 0
    sheet: str = ""
    row_start: int = 0
    row_end: int = 0
    table_id: str = ""
    doc_type: str = ""


def _clean(value: Any) -> str:
    if value is None:
        return ""
    return str(value).replace("\r\n", "\n").replace("\r", "\n").strip()


def _cell(value: Any) -> str:
    return _clean(value).replace("|", "\\|").replace("\n", " ")


class TextDocumentLoader:
    def load(self, path: Path) -> LoadedDocument:
        text = decode_text(path.read_bytes())
        if path.suffix.lower() in HTML_SUFFIXES:
            text = strip_html(text)
        text = normalize_text(text)
        blocks: list[DocumentBlock] = []
        lines = text.split("\n")
        buffer: list[str] = []
        start = end = 0
        in_fence = False

        def flush() -> None:
            nonlocal buffer, start, end
            body = "\n".join(buffer).strip()
            if body:
                blocks.append(
                    DocumentBlock(kind="paragraph", text=body, start_line=start, end_line=end)
                )
            buffer = []
            start = end = 0

        for line_no, raw in enumerate(lines, start=1):
            stripped = raw.strip()
            if stripped.startswith("```"):
                in_fence = not in_fence
                if not buffer:
                    start = line_no
                buffer.append(raw.rstrip())
                end = line_no
                continue
            match = None if in_fence else _HEADING_RE.match(stripped)
            if match:
                flush()
                blocks.append(
                    DocumentBlock(
                        kind="heading",
                        text=match.group(2).strip(),
                        level=len(match.group(1)),
                        start_line=line_no,
                        end_line=line_no,
                    )
                )
                continue
            if not in_fence and not stripped:
                flush()
                continue
            if not buffer:
                start = line_no
            buffer.append(raw.rstrip())
            end = line_no
        flush()
        return LoadedDocument(path.as_posix(), "text", blocks)


class CsvDocumentLoader:
    def load(self, path: Path) -> LoadedDocument:
        delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
        with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
            rows = [[_cell(cell) for cell in row] for row in csv.reader(handle, delimiter=delimiter)]
        rows = [row for row in rows if any(cell for cell in row)]
        if not rows:
            return LoadedDocument(path.as_posix(), "csv", [])
        header = rows[0]
        data = rows[1:]
        block = DocumentBlock(
            kind="table",
            table_id="csv",
            columns=header,
            rows=data,
            row_start=2,
            row_end=1 + len(data),
        )
        return LoadedDocument(path.as_posix(), "csv", [block])


class DocxDocumentLoader:
    def load(self, path: Path) -> LoadedDocument:
        try:
            from docx import Document
            from docx.table import Table
            from docx.text.paragraph import Paragraph
            from docx.oxml.ns import qn
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("读取 docx 需要 python-docx") from exc

        doc = Document(path)
        blocks: list[DocumentBlock] = []
        table_index = 0
        body = doc.element.body
        for child in body.iterchildren():
            if child.tag == qn("w:p"):
                paragraph = Paragraph(child, doc)
                text = paragraph.text.strip()
                if not text:
                    continue
                style = (paragraph.style.name or "").lower()
                level = 0
                if style.startswith("heading"):
                    digits = re.search(r"(\d+)", style)
                    level = int(digits.group(1)) if digits else 1
                if level:
                    blocks.append(DocumentBlock(kind="heading", text=text, level=level))
                else:
                    blocks.append(DocumentBlock(kind="paragraph", text=text))
            elif child.tag == qn("w:tbl"):
                table = Table(child, doc)
                rows = [
                    [_cell(cell.text) for cell in row.cells]
                    for row in table.rows
                ]
                rows = [row for row in rows if any(row)]
                if not rows:
                    continue
                table_index += 1
                blocks.append(
                    DocumentBlock(
                        kind="table",
                        table_id=f"table-{table_index}",
                        columns=rows[0],
                        rows=rows[1:],
                        row_start=2,
                        row_end=1 + len(rows[1:]),
                    )
                )
        return LoadedDocument(path.as_posix(), "docx", blocks)


class XlsxDocumentLoader:
    def load(self, path: Path) -> LoadedDocument:
        try:
            from openpyxl import load_workbook
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("读取 xlsx 需要 openpyxl") from exc

        wb = load_workbook(path, read_only=True, data_only=True)
        blocks: list[DocumentBlock] = []
        try:
            for sheet in wb.worksheets:
                raw_rows = [
                    [_cell(value) for value in row]
                    for row in sheet.iter_rows(values_only=True)
                ]
                rows = [row for row in raw_rows if any(cell for cell in row)]
                if not rows:
                    continue
                blocks.append(DocumentBlock(kind="heading", text=sheet.title, level=1))
                header = rows[0]
                blocks.append(
                    DocumentBlock(
                        kind="table",
                        sheet=sheet.title,
                        table_id=sheet.title,
                        columns=header,
                        rows=rows[1:],
                        row_start=2,
                        row_end=1 + len(rows[1:]),
                    )
                )
        finally:
            wb.close()
        return LoadedDocument(path.as_posix(), "xlsx", blocks)


class PdfDocumentLoader:
    """Text-based PDF: preserve page number; no OCR/table extraction yet."""

    def load(self, path: Path) -> LoadedDocument:
        try:
            from pypdf import PdfReader
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("读取 pdf 需要 pypdf") from exc

        reader = PdfReader(str(path))
        blocks: list[DocumentBlock] = []
        for page_no, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if not text:
                continue
            paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
            for paragraph in paragraphs:
                blocks.append(
                    DocumentBlock(kind="paragraph", text=paragraph, page=page_no)
                )
        return LoadedDocument(path.as_posix(), "pdf", blocks)


def load_document(path: str | Path) -> LoadedDocument:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in TEXT_SUFFIXES:
        return TextDocumentLoader().load(path)
    if suffix in {".csv", ".tsv"}:
        return CsvDocumentLoader().load(path)
    if suffix == ".docx":
        return DocxDocumentLoader().load(path)
    if suffix == ".xlsx":
        return XlsxDocumentLoader().load(path)
    if suffix == ".pdf":
        return PdfDocumentLoader().load(path)
    raise ValueError(
        f"不支持的文档格式 {suffix or '(无后缀)'}；支持 {', '.join(sorted(DOCUMENT_SUFFIXES))}"
    )


def is_supported_document(path: str | Path) -> bool:
    return Path(path).suffix.lower() in DOCUMENT_SUFFIXES


def _format_table(block: DocumentBlock) -> str:
    columns = block.columns or []
    if not columns:
        return block.text
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in block.rows:
        padded = (row + [""] * len(columns))[: len(columns)]
        lines.append("| " + " | ".join(padded) + " |")
    return "\n".join(lines)


def _split_text(text: str, limit: int, overlap: int) -> list[str]:
    if len(text) <= limit:
        return [text] if text.strip() else []
    pieces: list[str] = []
    current = ""
    for part in _SENTENCE_RE.split(text):
        part = part.strip()
        if not part:
            continue
        while len(part) > limit:
            cut = part.rfind("\n", 0, limit)
            if cut < limit // 3:
                cut = limit
            piece = part[:cut].strip()
            if piece:
                if current:
                    pieces.append(current)
                    current = ""
                pieces.append(piece)
            part = part[cut:].strip()
        candidate = f"{current} {part}".strip() if current else part
        if current and len(candidate) > limit:
            pieces.append(current)
            current = part
        else:
            current = candidate
    if current:
        pieces.append(current)
    if overlap > 0 and len(pieces) > 1:
        result = [pieces[0]]
        for piece in pieces[1:]:
            tail = result[-1][-overlap:]
            result.append((tail + "\n" + piece).strip())
        return result
    return pieces


def _table_chunks(block: DocumentBlock, chunk_size: int) -> list[ChunkDraft]:
    columns = block.columns or []
    header = _format_table(DocumentBlock(kind="table", columns=columns, rows=[]))
    chunks: list[ChunkDraft] = []
    current_rows: list[list[str]] = []
    current_text = header
    start = block.row_start or 1
    for index, row in enumerate(block.rows, start=start):
        row_text = _format_table(DocumentBlock(kind="table", columns=columns, rows=[row]))
        row_text = "\n".join(row_text.splitlines()[2:])
        candidate = f"{current_text}\n{row_text}".strip()
        if current_rows and len(candidate) > chunk_size:
            data = current_rows
            chunks.append(
                ChunkDraft(
                    text=current_text,
                    heading=block.heading,
                    page=block.page,
                    sheet=block.sheet,
                    row_start=start,
                    row_end=start + len(data) - 1,
                    table_id=block.table_id,
                    doc_type="table",
                )
            )
            current_rows = [row]
            current_text = f"{header}\n{row_text}".strip()
            start = index
        else:
            current_rows.append(row)
            current_text = candidate
    if current_rows:
        chunks.append(
            ChunkDraft(
                text=current_text,
                heading=block.heading,
                page=block.page,
                sheet=block.sheet,
                row_start=start,
                row_end=start + len(current_rows) - 1,
                table_id=block.table_id,
                doc_type="table",
            )
        )
    return chunks


def chunk_document(document: LoadedDocument, chunk_size: int, overlap: int) -> list[ChunkDraft]:
    """Block-aware packing: headings update section path, tables repeat headers."""
    chunks: list[ChunkDraft] = []
    section_stack: list[tuple[int, str]] = []
    buffer: list[str] = []
    buffer_start = buffer_end = 0
    buffer_page = 0
    buffer_sheet = ""

    def current_heading() -> str:
        return " > ".join(text for _level, text in section_stack)

    def flush() -> None:
        nonlocal buffer, buffer_start, buffer_end, buffer_page, buffer_sheet
        text = "\n\n".join(buffer).strip()
        if text:
            for piece in _split_text(text, chunk_size, overlap):
                chunks.append(
                    ChunkDraft(
                        text=piece,
                        heading=current_heading(),
                        start_line=buffer_start,
                        end_line=buffer_end,
                        page=buffer_page,
                        sheet=buffer_sheet,
                        doc_type=document.doc_type,
                    )
                )
        buffer = []
        buffer_start = buffer_end = 0
        buffer_page = 0
        buffer_sheet = ""

    for block in document.blocks:
        if block.kind == "heading":
            flush()
            while section_stack and section_stack[-1][0] >= block.level:
                section_stack.pop()
            section_stack.append((block.level or 1, block.text))
            continue
        if block.kind == "table":
            flush()
            for chunk in _table_chunks(block, chunk_size):
                chunk.heading = current_heading() or chunk.heading
                chunk.doc_type = document.doc_type
                chunks.append(chunk)
            continue
        if block.page and buffer and block.page != buffer_page:
            flush()
        if not buffer:
            buffer_start = block.start_line
            buffer_page = block.page
            buffer_sheet = block.sheet
        buffer.append(block.text)
        buffer_end = block.end_line or buffer_end
        if len("\n\n".join(buffer)) >= chunk_size:
            flush()
    flush()
    return chunks