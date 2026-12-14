"""文本清洗纯函数：编码探测、HTML 提正文、归一化、语种/类型标注与垃圾过滤。

供知识库入库与文档加载共用；全部无状态、可单测、无框架依赖。
"""

from __future__ import annotations

import html
import re
import unicodedata

HTML_SUFFIXES = {".html", ".htm"}
_INVISIBLE_CHARS = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff"), None)
_LATIN_RE = re.compile(r"[A-Za-z]")
_MEANINGFUL_RE = re.compile(r"[A-Za-z0-9\u3400-\u4dbf\u4e00-\u9fff]")


def normalize_text(text: str) -> str:
    """统一 Unicode 形式与空白：全角转半角、去掉零宽字符、压缩空行。"""
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_INVISIBLE_CHARS)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "".join(char for char in text if char in "\n\t" or ord(char) >= 32)
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def decode_text(data: bytes) -> str:
    """解码文本：UTF-8 优先；失败时用 chardet/GB18030/Big5 兜底，避免静默乱码。"""
    if b"\x00" in data[:4096]:
        raise ValueError("文件看起来是二进制内容，无法作为文本解析")
    for encoding in ("utf-8", "utf-8-sig"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    detected: str | None = None
    try:
        import chardet  # 延迟导入：没有该依赖时继续走内置候选

        guess = chardet.detect(data[:65536]) or {}
        encoding = str(guess.get("encoding") or "").strip().lower()
        confidence = float(guess.get("confidence") or 0.0)
        if encoding and confidence >= 0.6:
            detected = encoding
    except Exception:
        detected = None
    candidates = [detected] if detected else []
    candidates.extend(["gb18030", "big5", "latin-1"])
    for encoding in candidates:
        if not encoding:
            continue
        try:
            return data.decode(encoding)
        except (UnicodeDecodeError, LookupError):
            continue
    return data.decode("utf-8", errors="replace")


def strip_html(text: str) -> str:
    """HTML 去标签/脚本，只保留正文；lxml 不可用时退化为正则清洗。"""
    try:
        from lxml import html as lxml_html

        document = lxml_html.fromstring(text)
        for bad in document.xpath("//script|//style|//noscript"):
            bad.drop_tree()
        return document.text_content()
    except Exception:
        cleaned = re.sub(
            r"(?is)<(script|style|noscript)\b[^>]*>.*?</\1>", " ", text
        )
        cleaned = re.sub(r"(?s)<!--.*?-->", " ", cleaned)
        cleaned = re.sub(r"(?s)<[^>]+>", " ", cleaned)
        return html.unescape(cleaned)


def is_meaningful(text: str) -> bool:
    """过滤纯符号/过短片段：至少 8 字符，且字母数字/汉字占比不低于 1/5。"""
    stripped = text.strip()
    if len(stripped) < 8:
        return False
    alnum = len(_MEANINGFUL_RE.findall(stripped))
    return alnum >= 4 and alnum >= len(stripped) // 5


def detect_lang(text: str) -> str:
    """粗粒度语种：汉字达到拉丁字母的 20% 即视为中文，其余按英文/未知。"""
    cjk = len(re.findall(r"[\u3400-\u4dbf\u4e00-\u9fff]", text))
    latin = len(_LATIN_RE.findall(text))
    if cjk and cjk >= max(1, latin // 5):
        return "zh"
    if latin:
        return "en"
    return "unknown"


def detect_content_type(text: str, heading: str, table_id: str) -> str:
    if table_id or text.count("|") >= 4:
        return "table"
    if heading:
        return "markdown"
    if "```" in text or text.startswith("    "):
        return "code"
    return "text"