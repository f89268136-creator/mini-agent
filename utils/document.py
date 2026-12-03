"""文档文本提取：把 PDF / DOCX / XLSX / PPTX 与纯文本统一成可摄入的字符串。

实现参考 nanobot 的 ``utils/document.py``，但只保留知识库摄入需要的同步全文
提取（nanobot 的附件预览与增量行流不在本模块范围内）。解析器在调用时才导入，
没装对应依赖时抛出带安装提示的 :class:`DocumentExtractionError`，不影响其他类型。

安全边界沿用 nanobot 的选择：单文件大小、OOXML 压缩炸弹、PDF 单页内容流、
DOCX 表格规模都有上限，避免一次上传把进程内存或 CPU 拖死。
"""

from __future__ import annotations

import io
from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO
from zipfile import BadZipFile, ZipFile

_MAX_FILE_BYTES = 50 * 1024 * 1024
_MAX_TEXT_CHARS = 2_000_000
_MAX_OFFICE_ARCHIVE_MEMBERS = 10_000
_MAX_OFFICE_UNCOMPRESSED_BYTES = 256 * 1024 * 1024
_MAX_OFFICE_MEMBER_BYTES = 128 * 1024 * 1024
_MAX_DOCX_TABLE_CELLS = 100_000
_MAX_PDF_CONTENT_STREAM_BYTES = 32 * 1024 * 1024
_MAX_PDF_PAGES = 500

#: 直接按 UTF-8 解码的纯文本扩展名（代码文件也按文本处理）。
TEXT_SUFFIXES = frozenset(
    {
        ".txt",
        ".md",
        ".markdown",
        ".rst",
        ".log",
        ".csv",
        ".json",
        ".yaml",
        ".yml",
        ".toml",
        ".ini",
        ".cfg",
        ".xml",
        ".html",
        ".htm",
        ".py",
        ".js",
        ".ts",
        ".java",
        ".c",
        ".h",
        ".cpp",
        ".go",
        ".rs",
        ".sql",
        ".css",
    }
)

#: 需要解析器才能取出文字的二进制文档扩展名。
DOCUMENT_SUFFIXES = frozenset({".pdf", ".docx", ".xlsx", ".pptx"})

#: 知识库 / 上传接口支持的扩展名全集。
INGEST_SUFFIXES = TEXT_SUFFIXES | DOCUMENT_SUFFIXES

#: 每个文档解析器只接收“打开一个二进制流”的工厂，路径与内存字节共用同一套代码。
_StreamOpener = Callable[[], BinaryIO]


class DocumentExtractionError(Exception):
    """文档无法解析或超出安全边界；消息可直接展示给用户。"""


class _Collector:
    """按行累积文本并在 ``limit`` 字符处截断，避免超长文档撑爆上下文。"""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self._parts: list[str] = []
        self._length = 0
        self.truncated = False

    def add(self, text: str) -> bool:
        if not text:
            return True
        remaining = self.limit - self._length
        if len(text) > remaining:
            if remaining > 0:
                self._parts.append(text[:remaining])
                self._length += remaining
            self.truncated = True
            return False
        self._parts.append(text)
        self._length += len(text)
        return True

    def render(self) -> str:
        text = "\n".join(self._parts).strip()
        if self.truncated:
            text = f"{text}\n…（已截断到 {self.limit} 字符）"
        return text


def is_ingest_name(name: str) -> bool:
    """文件名（或路径）的扩展名是否在可摄入范围内。"""
    return Path(name).suffix.lower() in INGEST_SUFFIXES


def supported_suffixes() -> str:
    """逗号分隔的可摄入扩展名，用于错误提示与前端文案。"""
    return ", ".join(sorted(INGEST_SUFFIXES))


def extract_text(path: str | Path, *, max_chars: int = _MAX_TEXT_CHARS) -> str:
    """从本地文件提取文本；不支持的类型或解析失败时抛出异常。"""
    full = Path(path)
    if not full.exists():
        raise DocumentExtractionError(f"文件不存在: {full}")
    if not full.is_file():
        raise DocumentExtractionError(f"不是文件: {full}")
    try:
        size = full.stat().st_size
    except OSError as exc:
        raise DocumentExtractionError(f"无法读取文件信息: {exc}") from exc
    if size > _MAX_FILE_BYTES:
        raise DocumentExtractionError(
            f"文件超过 {_MAX_FILE_BYTES // (1024 * 1024)} MB 上限"
        )
    return _extract(full.suffix.lower(), lambda: full.open("rb"), max_chars)


def extract_text_from_bytes(
    name: str, data: bytes, *, max_chars: int = _MAX_TEXT_CHARS
) -> str:
    """从上传的文件名与字节提取文本；文件名决定解析器。"""
    if len(data) > _MAX_FILE_BYTES:
        raise DocumentExtractionError(
            f"文件超过 {_MAX_FILE_BYTES // (1024 * 1024)} MB 上限"
        )
    return _extract(Path(name).suffix.lower(), lambda: io.BytesIO(data), max_chars)


def _extract(suffix: str, opener: _StreamOpener, max_chars: int) -> str:
    if suffix in DOCUMENT_SUFFIXES:
        return _DOCUMENT_EXTRACTORS[suffix](opener, max_chars)
    if suffix in TEXT_SUFFIXES:
        return _extract_plain_text(opener, max_chars)
    raise DocumentExtractionError(
        f"不支持的文件类型 {suffix or '(无扩展名)'}；支持 {supported_suffixes()}"
    )


def _extract_plain_text(opener: _StreamOpener, max_chars: int) -> str:
    with opener() as stream:
        data = stream.read(_MAX_FILE_BYTES + 1)
    if b"\x00" in data[:4096]:
        raise DocumentExtractionError("文件看起来是二进制内容，无法作为文本解析")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = data.decode("utf-8", errors="replace")
    if len(text) > max_chars:
        return text[:max_chars] + f"\n…（已截断到 {max_chars} 字符）"
    return text


def _extract_pdf(opener: _StreamOpener, max_chars: int) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - 依赖缺失时的兜底
        raise DocumentExtractionError(
            "缺少 pypdf，请安装：pip install pypdf"
        ) from exc
    collector = _Collector(max_chars)
    with opener() as stream:
        try:
            reader = PdfReader(stream, strict=False)
            pages = len(reader.pages)
        except Exception as exc:
            raise DocumentExtractionError(f"PDF 打不开: {exc}") from exc
        for index in range(min(pages, _MAX_PDF_PAGES)):
            try:
                page = reader.pages[index]
                contents = page.get_contents()
                if contents is not None:
                    stream_size = len(contents.get_data())
                    if stream_size > _MAX_PDF_CONTENT_STREAM_BYTES:
                        raise DocumentExtractionError(
                            f"第 {index + 1} 页内容流超过 "
                            f"{_MAX_PDF_CONTENT_STREAM_BYTES // (1024 * 1024)} MB 上限"
                        )
                text = (page.extract_text() or "").strip()
            except DocumentExtractionError:
                raise
            except Exception as exc:
                raise DocumentExtractionError(f"PDF 解析失败: {exc}") from exc
            if not text:
                continue
            if not collector.add(f"--- Page {index + 1} ---"):
                break
            for line in text.splitlines():
                if not collector.add(line):
                    break
            if collector.truncated:
                break
    text = collector.render()
    if pages > _MAX_PDF_PAGES:
        text = f"{text}\n…（仅解析了前 {_MAX_PDF_PAGES} 页）"
    return text


def _extract_docx(opener: _StreamOpener, max_chars: int) -> str:
    try:
        from docx import Document as DocxDocument
        from docx.table import Table
        from docx.text.paragraph import Paragraph
    except ImportError as exc:  # pragma: no cover - 依赖缺失时的兜底
        raise DocumentExtractionError(
            "缺少 python-docx，请安装：pip install python-docx"
        ) from exc
    _check_office_archive(opener)
    collector = _Collector(max_chars)
    with opener() as stream:
        try:
            document = DocxDocument(stream)
        except Exception as exc:
            raise DocumentExtractionError(f"DOCX 打不开: {exc}") from exc
        cells = 0
        for block in document.iter_inner_content():
            if isinstance(block, Paragraph):
                text = block.text.strip()
                if text and not collector.add(text):
                    break
                continue
            if not isinstance(block, Table):
                continue
            for row in block.rows:
                parts: list[str] = []
                for cell in row.cells:
                    cells += 1
                    if cells > _MAX_DOCX_TABLE_CELLS:
                        raise DocumentExtractionError(
                            f"DOCX 表格单元格超过 {_MAX_DOCX_TABLE_CELLS} 个"
                        )
                    text = " ".join(cell.text.split())
                    if text:
                        parts.append(text)
                if parts and not collector.add("\t".join(parts)):
                    break
            if collector.truncated:
                break
    return collector.render()


def _extract_xlsx(opener: _StreamOpener, max_chars: int) -> str:
    try:
        from openpyxl import load_workbook
    except ImportError as exc:  # pragma: no cover - 依赖缺失时的兜底
        raise DocumentExtractionError(
            "缺少 openpyxl，请安装：pip install openpyxl"
        ) from exc
    _check_office_archive(opener)
    collector = _Collector(max_chars)
    with opener() as stream:
        try:
            workbook = load_workbook(stream, read_only=True, data_only=True)
        except Exception as exc:
            raise DocumentExtractionError(f"XLSX 打不开: {exc}") from exc
        try:
            for sheet_name in workbook.sheetnames:
                if not collector.add(f"--- Sheet: {sheet_name} ---"):
                    break
                worksheet = workbook[sheet_name]
                for row in worksheet.iter_rows(values_only=True):
                    cells = ["" if cell is None else str(cell) for cell in row]
                    line = "\t".join(cells).rstrip()
                    if not line.strip():
                        continue
                    if not collector.add(line):
                        break
                if collector.truncated:
                    break
        finally:
            workbook.close()
    return collector.render()


def _extract_pptx(opener: _StreamOpener, max_chars: int) -> str:
    try:
        from pptx import Presentation
    except ImportError as exc:  # pragma: no cover - 依赖缺失时的兜底
        raise DocumentExtractionError(
            "缺少 python-pptx，请安装：pip install python-pptx"
        ) from exc
    _check_office_archive(opener)
    collector = _Collector(max_chars)
    with opener() as stream:
        try:
            presentation = Presentation(stream)
        except Exception as exc:
            raise DocumentExtractionError(f"PPTX 打不开: {exc}") from exc
        for number, slide in enumerate(presentation.slides, 1):
            lines: list[str] = []
            for shape in slide.shapes:
                _collect_pptx_shape_text(shape, lines)
            if not lines:
                continue
            if not collector.add(f"--- Slide {number} ---"):
                break
            for line in lines:
                if not collector.add(line):
                    break
            if collector.truncated:
                break
    return collector.render()


def _collect_pptx_shape_text(shape: object, out: list[str]) -> None:
    """收集形状文字；组合形状要递归，表格按行拼接单元格。"""
    sub_shapes = getattr(shape, "shapes", None)
    if sub_shapes is not None:
        for sub in sub_shapes:
            _collect_pptx_shape_text(sub, out)
        return
    if getattr(shape, "has_table", False):
        table = getattr(shape, "table", None)
        if table is not None:
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells]
                line = "\t".join(cell for cell in cells if cell)
                if line:
                    out.append(line)
        return
    text = getattr(shape, "text", "")
    if isinstance(text, str) and text.strip():
        out.extend(line for line in text.splitlines() if line.strip())


def _check_office_archive(opener: _StreamOpener) -> None:
    """解析 XML 之前先拒绝超大或加密的 OOXML 容器。"""
    try:
        with opener() as stream, ZipFile(stream) as archive:
            members = archive.infolist()
    except (BadZipFile, OSError) as exc:
        raise DocumentExtractionError(f"不是有效的 Office 文档: {exc}") from exc
    if len(members) > _MAX_OFFICE_ARCHIVE_MEMBERS:
        raise DocumentExtractionError(
            f"Office 文档内部文件过多（{len(members)} 个）"
        )
    total_size = 0
    for member in members:
        if member.flag_bits & 0x1:
            raise DocumentExtractionError("不支持加密的 Office 文档")
        if member.file_size > _MAX_OFFICE_MEMBER_BYTES:
            raise DocumentExtractionError("Office 文档内部存在超大文件")
        total_size += member.file_size
        if total_size > _MAX_OFFICE_UNCOMPRESSED_BYTES:
            limit_mb = _MAX_OFFICE_UNCOMPRESSED_BYTES // (1024 * 1024)
            raise DocumentExtractionError(
                f"Office 文档解压后超过 {limit_mb} MB 安全上限"
            )


_DOCUMENT_EXTRACTORS: dict[str, Callable[[_StreamOpener, int], str]] = {
    ".pdf": _extract_pdf,
    ".docx": _extract_docx,
    ".xlsx": _extract_xlsx,
    ".pptx": _extract_pptx,
}
