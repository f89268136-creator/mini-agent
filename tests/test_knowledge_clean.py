"""RAG 清洗管线单测：解码、HTML 去标签、归一化、垃圾过滤与库内去重。"""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path

from mini_agent.agent.tools.knowledge import KnowledgeBase
from mini_agent.agent.tools.text_clean import (
    decode_text as _decode_text,
    is_meaningful as _is_meaningful,
    normalize_text as _normalize_text,
    strip_html as _strip_html,
)
from mini_agent.providers.embeddings import HashingEmbedder


class CleaningTests(unittest.TestCase):
    def test_gbk_text_is_decoded(self) -> None:
        raw = "系统日志默认保留三十天，审计日志保留一百八十天。".encode("gbk")
        self.assertIn("审计日志", _decode_text(raw))

    def test_binary_content_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _decode_text(b"\x00\x01\x02binary")

    def test_html_scripts_and_tags_removed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "page.html"
            path.write_text(
                "<html><head><style>.a{color:red}</style></head>"
                "<body><script>alert('x')</script><p>正文内容在这里</p></body></html>",
                encoding="utf-8",
            )
            text = _normalize_text(_strip_html(_decode_text(path.read_bytes())))
            self.assertIn("正文内容在这里", text)
            self.assertNotIn("alert", text)
            self.assertNotIn("color:red", text)
            self.assertNotIn("<p>", text)

    def test_document_loader_applies_cleaning(self) -> None:
        from mini_agent.agent.tools.document_loader import load_document

        with tempfile.TemporaryDirectory() as directory:
            gbk = Path(directory) / "notes.md"
            gbk.write_bytes("部署窗口固定在每周三晚上。".encode("gbk"))
            loaded = load_document(gbk)
            self.assertIn("每周三晚上", "\n".join(b.text for b in loaded.blocks))

            page = Path(directory) / "page.html"
            page.write_text(
                "<html><body><script>alert(1)</script><p>正文在这里</p></body></html>",
                encoding="utf-8",
            )
            loaded_page = load_document(page)
            text = "\n".join(b.text for b in loaded_page.blocks)
            self.assertIn("正文在这里", text)
            self.assertNotIn("alert", text)

    def test_normalization_unifies_unicode_and_spaces(self) -> None:
        text = _normalize_text("ＡＢＣ\u200b　１２３\r\n\r\n\r\n第二行")
        self.assertIn("ABC", text)
        self.assertIn("123", text)
        self.assertNotIn("\u200b", text)
        self.assertNotIn("\r", text)

    def test_meaningful_filter(self) -> None:
        self.assertFalse(_is_meaningful("!!!@@@###"))
        self.assertFalse(_is_meaningful("短"))
        self.assertTrue(_is_meaningful("这是一段有效的中文正文内容"))


class IngestDedupeTests(unittest.TestCase):
    def _kb(self) -> KnowledgeBase:
        return KnowledgeBase(HashingEmbedder(64), chunk_size=80, overlap=10)

    def test_duplicate_ingest_is_skipped_without_replace(self) -> None:
        kb = self._kb()
        text = "系统日志默认保留三十天，审计日志默认保留一百八十天。"
        first = asyncio.run(kb.ingest(text, source="docs/a.md"))
        self.assertGreater(first, 0)
        second = asyncio.run(kb.ingest(text, source="docs/a.md"))
        self.assertEqual(second, 0)
        self.assertEqual(len(kb), first)

    def test_replace_source_reingests(self) -> None:
        kb = self._kb()
        text = "部署窗口固定在每周三晚上，回滚需要保留上一个镜像。"
        first = asyncio.run(kb.ingest(text, source="docs/a.md"))
        again = asyncio.run(kb.ingest(text, source="docs/a.md", replace_source=True))
        self.assertEqual(again, first)
        self.assertEqual(len(kb), first)

    def test_meaningless_text_is_not_ingested(self) -> None:
        kb = self._kb()
        self.assertEqual(asyncio.run(kb.ingest("!!!@@@###$$$", source="x")), 0)

    def test_chunks_carry_lang_and_content_type(self) -> None:
        from mini_agent.agent.tools.knowledge import _INDEX_VERSION

        self.assertEqual(_INDEX_VERSION, 3)
        kb = self._kb()
        asyncio.run(
            kb.ingest(
                "# 部署手册\n\n部署窗口固定在每周三晚上，回滚需要保留上一个镜像。",
                source="docs/ops.md",
            )
        )
        chunk = kb._chunks[0]
        self.assertEqual(chunk.lang, "zh")
        self.assertEqual(chunk.content_type, "markdown")

    def test_table_chunk_is_tagged(self) -> None:
        kb = self._kb()
        asyncio.run(
            kb.ingest(
                "| 服务 | 端口 |\n| --- | --- |\n| api | 8000 |\n| web | 3000 |",
                source="docs/table.md",
            )
        )
        types = {chunk.content_type for chunk in kb._chunks}
        self.assertIn("table", types)


if __name__ == "__main__":
    unittest.main()