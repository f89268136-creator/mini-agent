"""Computer use：截图 + 鼠标/键盘操作（逐次审批 + 每回合动作预算）。

截图保存到工作区 ``.mini_agent_computeruse/``，工具返回以 ``__SCREENSHOT__:``
开头的标记；runner 会据此在下一轮追加一条带图片的用户消息，让视觉模型看到
屏幕。动作依赖 pyautogui（未安装时调用会返回可读错误，不影响其它工具）。
"""

from __future__ import annotations

import io
import logging
import threading
import time
from typing import Protocol

from ..request import current_request_context
from .policy import workspace_root
from .registry import register_tool

logger = logging.getLogger(__name__)

SCREENSHOT_MARKER = "__SCREENSHOT__:"
SCREENSHOT_DIR = ".mini_agent_computeruse"
MAX_ACTIONS_PER_TURN = 30

_ENABLED = False
_EMERGENCY_STOPPED = False
_HOTKEY: object | None = None
_BACKEND: "ComputerBackend | None" = None
_ACTION_COUNTS: dict[str, int] = {}
_BUDGET_LOCK = threading.Lock()


class ComputerBackend(Protocol):
    def screen_size(self) -> tuple[int, int]: ...
    def screenshot_png(self) -> bytes: ...
    def click(self, x: int, y: int, *, double: bool = False) -> None: ...
    def type_text(self, text: str) -> None: ...
    def press_key(self, key: str) -> None: ...
    def scroll(self, amount: int) -> None: ...
    def drag(self, x1: int, y1: int, x2: int, y2: int) -> None: ...


class PILBackend:
    """默认后端：PIL 截图 + pyautogui 动作（惰性导入）。"""

    def screen_size(self) -> tuple[int, int]:
        from PIL import ImageGrab

        return ImageGrab.grab().size

    def screenshot_png(self) -> bytes:
        from PIL import ImageGrab

        buffer = io.BytesIO()
        ImageGrab.grab().save(buffer, format="PNG")
        return buffer.getvalue()

    @staticmethod
    def _gui():
        try:
            import pyautogui
        except ImportError as exc:
            raise ValueError(
                "computer use 动作需要 pyautogui：pip install pyautogui"
            ) from exc
        pyautogui.FAILSAFE = True
        return pyautogui

    def click(self, x: int, y: int, *, double: bool = False) -> None:
        gui = self._gui()
        if double:
            gui.doubleClick(x, y)
        else:
            gui.click(x, y)

    def type_text(self, text: str) -> None:
        if not text.isascii():
            raise ValueError(
                "pyautogui 只能键入 ASCII；中文需要先复制到剪贴板再粘贴"
            )
        self._gui().write(text, interval=0.02)

    def press_key(self, key: str) -> None:
        self._gui().press(key)

    def scroll(self, amount: int) -> None:
        self._gui().scroll(amount)

    def drag(self, x1: int, y1: int, x2: int, y2: int) -> None:
        gui = self._gui()
        gui.moveTo(x1, y1)
        gui.dragTo(x2, y2, duration=0.3)


def configure_computer_use(
    enabled: bool, backend: ComputerBackend | None = None
) -> None:
    """由 MiniBot 装配：只有 vision 开启时才把 computer use 工具暴露给模型。"""
    global _ENABLED, _BACKEND, _EMERGENCY_STOPPED, _HOTKEY
    _ENABLED = bool(enabled)
    _BACKEND = backend
    if _ENABLED:
        _EMERGENCY_STOPPED = False
        _start_emergency_hotkey()
    else:
        _stop_emergency_hotkey()


def emergency_stop(reason: str = "hotkey") -> None:
    """急停：立刻拒绝后续 computer use 动作，直到重新装配/人工恢复。"""
    global _EMERGENCY_STOPPED
    if not _EMERGENCY_STOPPED:
        logger.warning("computer use 已急停（%s），后续动作全部拒绝", reason)
    _EMERGENCY_STOPPED = True


def _check_emergency_stop() -> None:
    if _EMERGENCY_STOPPED:
        raise ValueError(
            "computer use 已急停（Ctrl+Shift+Esc）。请人工检查桌面后重新启用再继续。"
        )


def _start_emergency_hotkey() -> None:
    """注册 Ctrl+Shift+Esc 全局急停；pynput 缺失时静默跳过。"""
    global _HOTKEY
    if _HOTKEY is not None:
        return
    try:
        from pynput import keyboard

        listener = keyboard.GlobalHotKeys(
            {"<ctrl>+<shift>+<esc>": lambda: emergency_stop("Ctrl+Shift+Esc")}
        )
        listener.daemon = True
        listener.start()
        _HOTKEY = listener
    except Exception as exc:  # noqa: BLE001 - 热键不可用不影响工具本身
        logger.info("未启用 computer use 急停热键：%s", exc)


def _stop_emergency_hotkey() -> None:
    global _HOTKEY
    listener = _HOTKEY
    _HOTKEY = None
    if listener is not None:
        try:
            listener.stop()
        except Exception:
            logger.debug("关闭急停热键失败", exc_info=True)


def _backend() -> ComputerBackend:
    if not _ENABLED:
        raise ValueError("computer use 未启用")
    return _BACKEND if _BACKEND is not None else PILBackend()


def _session_key() -> str:
    context = current_request_context()
    return getattr(context, "session_key", "") or "default"


def reset_action_budget(session_key: str) -> None:
    with _BUDGET_LOCK:
        _ACTION_COUNTS.pop(session_key or "default", None)


def _consume_action() -> None:
    _check_emergency_stop()
    key = _session_key()
    with _BUDGET_LOCK:
        used = _ACTION_COUNTS.get(key, 0)
        if used >= MAX_ACTIONS_PER_TURN:
            raise ValueError(
                f"本回合 computer use 动作已达上限 {MAX_ACTIONS_PER_TURN}，"
                "请停下汇报进度后再继续"
            )
        _ACTION_COUNTS[key] = used + 1


def _point(x: int, y: int) -> tuple[int, int]:
    width, height = _backend().screen_size()
    if not (0 <= x < width and 0 <= y < height):
        raise ValueError(
            f"坐标越界：({x},{y}) 不在屏幕 {width}x{height} 范围内"
        )
    return int(x), int(y)


def _available() -> bool:
    return _ENABLED


@register_tool(
    requires_approval=True, side_effect_kind="input", available=_available
)
def computer_screenshot() -> str:
    """截取当前屏幕并交给视觉模型查看；返回截图路径与屏幕尺寸。"""
    _consume_action()
    data = _backend().screenshot_png()
    directory = workspace_root() / SCREENSHOT_DIR
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{int(time.time() * 1000)}.png"
    path.write_bytes(data)
    width, height = _backend().screen_size()
    return f"{SCREENSHOT_MARKER}{path}\n屏幕尺寸 {width}x{height}"


@register_tool(
    requires_approval=True, side_effect_kind="input", available=_available
)
def computer_click(x: int, y: int, double: bool = False) -> str:
    """在屏幕坐标 (x, y) 处左键单击；double=true 为双击。"""
    _consume_action()
    px, py = _point(x, y)
    _backend().click(px, py, double=double)
    return f"已在 ({px},{py}) {'双击' if double else '单击'}"


@register_tool(
    requires_approval=True, side_effect_kind="input", available=_available
)
def computer_type(text: str) -> str:
    """向当前焦点输入文本（仅 ASCII；中文请配合剪贴板）。"""
    if len(text) > 2_000:
        raise ValueError("单次输入不能超过 2000 字符")
    _consume_action()
    _backend().type_text(text)
    return f"已输入 {len(text)} 个字符"


@register_tool(
    requires_approval=True, side_effect_kind="input", available=_available
)
def computer_press_key(key: str) -> str:
    """按一次键或快捷键（pyautogui 语法，如 enter、ctrl+s）。"""
    if not key.strip() or len(key) > 40:
        raise ValueError("key 不合法")
    _consume_action()
    _backend().press_key(key.strip())
    return f"已按键 {key.strip()}"


@register_tool(
    requires_approval=True, side_effect_kind="input", available=_available
)
def computer_scroll(amount: int) -> str:
    """滚动滚轮；正数向上、负数向下。"""
    if not -20 <= amount <= 20:
        raise ValueError("amount 必须在 -20..20 之间")
    _consume_action()
    _backend().scroll(amount)
    return f"已滚动 {amount}"


@register_tool(
    requires_approval=True, side_effect_kind="input", available=_available
)
def computer_drag(x1: int, y1: int, x2: int, y2: int) -> str:
    """从 (x1,y1) 拖拽到 (x2,y2)。"""
    _consume_action()
    sx, sy = _point(x1, y1)
    ex, ey = _point(x2, y2)
    _backend().drag(sx, sy, ex, ey)
    return f"已从 ({sx},{sy}) 拖到 ({ex},{ey})"