"""Windows 无损剪贴板自动上屏与 Unicode 模拟键入注入器。

默认采用无损剪贴板策略：
1. 备份当前剪贴板纯文本内容；
2. 将听写结果写入系统剪贴板（CF_UNICODETEXT）；
3. 释放可能仍按住的修饰键后，通过 SendInput 发送 Ctrl+V 瞬时上屏（完美兼容中文与各类 Electron / Web / 终端窗口）；
4. 延迟指定毫秒（默认 700 ms）在后台自动还原用户原有剪贴板文本，不破坏工作流。
"""

from __future__ import annotations

import ctypes
import threading
import time
from ctypes import wintypes

# Win32 剪贴板与输入常量
CF_UNICODETEXT = 13
GMEM_MOVEABLE = 0x0002
INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_UNICODE = 0x0004

VK_CONTROL = 0x11
VK_SHIFT = 0x10
VK_RSHIFT = 0xA1
VK_MENU = 0x12
VK_V = 0x56

# 明确声明 kernel32 / user32 64 位指针类型，防止 64 位 Python 下句柄被截断
_user32 = ctypes.WinDLL("user32", use_last_error=True)
_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

_user32.OpenClipboard.argtypes = [wintypes.HWND]
_user32.OpenClipboard.restype = wintypes.BOOL
_user32.CloseClipboard.argtypes = []
_user32.CloseClipboard.restype = wintypes.BOOL
_user32.EmptyClipboard.argtypes = []
_user32.EmptyClipboard.restype = wintypes.BOOL
_user32.IsClipboardFormatAvailable.argtypes = [wintypes.UINT]
_user32.IsClipboardFormatAvailable.restype = wintypes.BOOL
_user32.GetClipboardData.argtypes = [wintypes.UINT]
_user32.GetClipboardData.restype = wintypes.HANDLE
_user32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
_user32.SetClipboardData.restype = wintypes.HANDLE

_kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
_kernel32.GlobalAlloc.restype = wintypes.HGLOBAL
_kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
_kernel32.GlobalLock.restype = ctypes.c_void_p
_kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
_kernel32.GlobalUnlock.restype = wintypes.BOOL
_kernel32.GlobalFree.argtypes = [wintypes.HGLOBAL]
_kernel32.GlobalFree.restype = wintypes.HGLOBAL


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [("ki", _KEYBDINPUT), ("mi", _MOUSEINPUT), ("hi", _HARDWAREINPUT)]


class _INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("union", _INPUT_UNION)]


_user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(_INPUT), ctypes.c_int]
_user32.SendInput.restype = wintypes.UINT


def _open_clipboard_retry(retries: int = 8, delay: float = 0.015) -> bool:
    for _ in range(retries):
        if _user32.OpenClipboard(None):
            return True
        time.sleep(delay)
    return False


def get_clipboard_text() -> str | None:
    """安全读取当前系统剪贴板的纯文本（非文本内容返回 None）。"""
    if not _open_clipboard_retry():
        return None
    try:
        if not _user32.IsClipboardFormatAvailable(CF_UNICODETEXT):
            return None
        handle = _user32.GetClipboardData(CF_UNICODETEXT)
        if not handle:
            return None
        ptr = _kernel32.GlobalLock(handle)
        if not ptr:
            return None
        try:
            return ctypes.wstring_at(ptr)
        finally:
            _kernel32.GlobalUnlock(handle)
    finally:
        _user32.CloseClipboard()


def set_clipboard_text(text: str) -> bool:
    """将 UTF-16 文本写入系统剪贴板。"""
    if not _open_clipboard_retry():
        return False
    try:
        _user32.EmptyClipboard()
        encoded = text.encode("utf-16-le") + b"\x00\x00"
        h_mem = _kernel32.GlobalAlloc(GMEM_MOVEABLE, len(encoded))
        if not h_mem:
            return False
        ptr = _kernel32.GlobalLock(h_mem)
        if not ptr:
            _kernel32.GlobalFree(h_mem)
            return False
        try:
            ctypes.memmove(ptr, encoded, len(encoded))
        finally:
            _kernel32.GlobalUnlock(h_mem)
        if not _user32.SetClipboardData(CF_UNICODETEXT, h_mem):
            _kernel32.GlobalFree(h_mem)
            return False
        return True
    finally:
        _user32.CloseClipboard()


def _send_vk(vk: int, key_up: bool = False) -> None:
    flags = KEYEVENTF_KEYUP if key_up else 0
    inp = _INPUT(
        type=INPUT_KEYBOARD,
        union=_INPUT_UNION(ki=_KEYBDINPUT(wVk=vk, wScan=0, dwFlags=flags, time=0, dwExtraInfo=None)),
    )
    _user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))


def _send_ctrl_v() -> None:
    """释放残留 Shift/Alt 修饰键并发送标准 Ctrl+V 组合键。"""
    # 防止按住右 Shift 刚松开时残留状态触发 Ctrl+Shift+V
    _send_vk(VK_RSHIFT, key_up=True)
    _send_vk(VK_SHIFT, key_up=True)
    _send_vk(VK_MENU, key_up=True)
    time.sleep(0.015)

    inputs = (_INPUT * 4)(
        _INPUT(type=INPUT_KEYBOARD, union=_INPUT_UNION(ki=_KEYBDINPUT(wVk=VK_CONTROL, wScan=0, dwFlags=0, time=0, dwExtraInfo=None))),
        _INPUT(type=INPUT_KEYBOARD, union=_INPUT_UNION(ki=_KEYBDINPUT(wVk=VK_V, wScan=0, dwFlags=0, time=0, dwExtraInfo=None))),
        _INPUT(type=INPUT_KEYBOARD, union=_INPUT_UNION(ki=_KEYBDINPUT(wVk=VK_V, wScan=0, dwFlags=KEYEVENTF_KEYUP, time=0, dwExtraInfo=None))),
        _INPUT(type=INPUT_KEYBOARD, union=_INPUT_UNION(ki=_KEYBDINPUT(wVk=VK_CONTROL, wScan=0, dwFlags=KEYEVENTF_KEYUP, time=0, dwExtraInfo=None))),
    )
    _user32.SendInput(4, inputs, ctypes.sizeof(_INPUT))


def _send_unicode_typing(text: str) -> None:
    """通过 Win32 KEYEVENTF_UNICODE 逐字发送文本，兼容禁用剪贴板的特殊输入框。"""
    for ch in text:
        for code_unit in ch.encode("utf-16-le"):
            pass
        raw = ch.encode("utf-16-le")
        for i in range(0, len(raw), 2):
            scan = int.from_bytes(raw[i : i + 2], "little")
            pair = (_INPUT * 2)(
                _INPUT(type=INPUT_KEYBOARD, union=_INPUT_UNION(ki=_KEYBDINPUT(wVk=0, wScan=scan, dwFlags=KEYEVENTF_UNICODE, time=0, dwExtraInfo=None))),
                _INPUT(type=INPUT_KEYBOARD, union=_INPUT_UNION(ki=_KEYBDINPUT(wVk=0, wScan=scan, dwFlags=KEYEVENTF_UNICODE | KEYEVENTF_KEYUP, time=0, dwExtraInfo=None))),
            )
            _user32.SendInput(2, pair, ctypes.sizeof(_INPUT))


class TextInjector:
    """负责将转写文本无损注入当前焦点应用，并防止多次快速上屏时剪贴板恢复互相覆盖。"""

    def __init__(self) -> None:
        self._seq = 0
        self._lock = threading.Lock()

    def inject(
        self,
        text: str,
        method: str = "clipboard",
        restore_clipboard: bool = True,
        restore_delay_ms: int = 700,
    ) -> bool:
        if not text:
            return False

        if method == "typing":
            _send_unicode_typing(text)
            return True

        with self._lock:
            self._seq += 1
            current_seq = self._seq
            previous_clip = get_clipboard_text() if restore_clipboard else None
            ok = set_clipboard_text(text)

        if not ok:
            # 剪贴板暂时被其他进程锁定时自动回退 Unicode 逐字键入，绝不丢话
            _send_unicode_typing(text)
            return True

        time.sleep(0.025)
        _send_ctrl_v()

        if restore_clipboard and previous_clip is not None:
            def _restore_later() -> None:
                time.sleep(max(0.15, restore_delay_ms / 1000.0))
                with self._lock:
                    # 仅当期间未发生新的注入且当前剪贴板仍是本次写入文本时才还原
                    if self._seq == current_seq and get_clipboard_text() == text:
                        set_clipboard_text(previous_clip)

            threading.Thread(target=_restore_later, daemon=True).start()

        return True
