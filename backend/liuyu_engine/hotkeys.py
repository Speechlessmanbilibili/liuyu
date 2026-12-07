"""Windows 原生低级全局键盘钩子（WH_KEYBOARD_LL）。

相比传统 RegisterHotKey 无法单独监听修饰键（如单独按住右 Shift 说话）的局限，
本模块通过专用消息循环线程安装 WH_KEYBOARD_LL 钩子：
1. 原生支持单独修饰键按住说话（如 right_shift、right_ctrl、right_alt）与功能键（F8、F9 等）；
2. 支持组合键点按切换录音（如 ctrl+alt+space）与救场快捷键（重贴上次润色、重贴未润色原文）；
3. 录音过程中按 Esc 可随时取消当前录音；
4. 所有按键事件均不拦截正常系统分发，仅对组合触发热键在必要时避免重复抖动。
"""

from __future__ import annotations

import ctypes
import logging
import threading
from ctypes import wintypes
from typing import Callable

logger = logging.getLogger("liuyu.hotkeys")

WH_KEYBOARD_LL = 13
WM_KEYDOWN = 0x0100
WM_KEYUP = 0x0101
WM_SYSKEYDOWN = 0x0104
WM_SYSKEYUP = 0x0105
WM_QUIT = 0x0012
LLKHF_INJECTED = 0x00000010

# 常用键名到 Windows 虚拟键码映射
KEY_NAME_TO_VK: dict[str, int] = {
    "right_shift": 0xA1,
    "rshift": 0xA1,
    "left_shift": 0xA0,
    "lshift": 0xA0,
    "right_ctrl": 0xA3,
    "rctrl": 0xA3,
    "left_ctrl": 0xA2,
    "lctrl": 0xA2,
    "right_alt": 0xA5,
    "ralt": 0xA5,
    "left_alt": 0xA4,
    "lalt": 0xA4,
    "caps_lock": 0x14,
    "space": 0x20,
    "esc": 0x1B,
    "tab": 0x09,
    "f1": 0x70,
    "f2": 0x71,
    "f3": 0x72,
    "f4": 0x73,
    "f5": 0x74,
    "f6": 0x75,
    "f7": 0x76,
    "f8": 0x77,
    "f9": 0x78,
    "f10": 0x79,
    "f11": 0x7A,
    "f12": 0x7B,
}

# 字母与数字键动态补全
for _ch in "abcdefghijklmnopqrstuvwxyz":
    KEY_NAME_TO_VK[_ch] = ord(_ch.upper())
for _d in "0123456789":
    KEY_NAME_TO_VK[_d] = ord(_d)

_MODIFIER_ALIASES: dict[str, set[int]] = {
    "ctrl": {0xA2, 0xA3, 0x11},
    "control": {0xA2, 0xA3, 0x11},
    "alt": {0xA4, 0xA5, 0x12},
    "shift": {0xA0, 0xA1, 0x10},
    "win": {0x5B, 0x5C},
}


class _KBDLLHOOKSTRUCT(ctypes.Structure):
    _fields_ = [
        ("vkCode", wintypes.DWORD),
        ("scanCode", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_void_p),
    ]


_HOOKPROC = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM)

_user32 = ctypes.WinDLL("user32", use_last_error=True)
_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

_user32.SetWindowsHookExW.argtypes = [ctypes.c_int, _HOOKPROC, wintypes.HINSTANCE, wintypes.DWORD]
_user32.SetWindowsHookExW.restype = wintypes.HHOOK
_user32.CallNextHookEx.argtypes = [wintypes.HHOOK, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM]
_user32.CallNextHookEx.restype = ctypes.c_ssize_t
_user32.UnhookWindowsHookEx.argtypes = [wintypes.HHOOK]
_user32.UnhookWindowsHookEx.restype = wintypes.BOOL
_user32.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
_user32.GetMessageW.restype = wintypes.BOOL
_user32.PostThreadMessageW.argtypes = [wintypes.DWORD, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
_user32.PostThreadMessageW.restype = wintypes.BOOL
_kernel32.GetCurrentThreadId.argtypes = []
_kernel32.GetCurrentThreadId.restype = wintypes.DWORD


def parse_shortcut(spec: str) -> tuple[set[str], int | None]:
    """将快捷键字符串（如 right_shift 或 ctrl+alt+v）解析为（修饰键集合，主键虚拟键码）。"""
    clean = spec.strip().lower().replace(" ", "_")
    if not clean:
        return set(), None

    parts = [p.strip() for p in clean.split("+") if p.strip()]
    if len(parts) == 1:
        vk = KEY_NAME_TO_VK.get(parts[0])
        return set(), vk

    mods: set[str] = set()
    main_vk: int | None = None
    for idx, p in enumerate(parts):
        if idx < len(parts) - 1 and p in _MODIFIER_ALIASES:
            mods.add("ctrl" if p == "control" else p)
        else:
            main_vk = KEY_NAME_TO_VK.get(p)
    return mods, main_vk


class GlobalHotkeyManager:
    """后台线程维护的 Windows 全局快捷键监听器。"""

    def __init__(
        self,
        on_ptt_down: Callable[[], None],
        on_ptt_up: Callable[[], None],
        on_toggle: Callable[[], None],
        on_cancel: Callable[[], None],
        on_paste_last: Callable[[], None],
        on_paste_last_raw: Callable[[], None],
    ) -> None:
        self._on_ptt_down = on_ptt_down
        self._on_ptt_up = on_ptt_up
        self._on_toggle = on_toggle
        self._on_cancel = on_cancel
        self._on_paste_last = on_paste_last
        self._on_paste_last_raw = on_paste_last_raw

        self._lock = threading.Lock()
        self._recording_mode = "push_to_talk"
        self._ptt_spec: tuple[set[str], int | None] = (set(), KEY_NAME_TO_VK["right_shift"])
        self._toggle_spec: tuple[set[str], int | None] = ({"ctrl", "alt"}, KEY_NAME_TO_VK["space"])
        self._paste_last_spec: tuple[set[str], int | None] = ({"ctrl", "alt"}, KEY_NAME_TO_VK["v"])
        self._paste_raw_spec: tuple[set[str], int | None] = ({"ctrl", "alt", "shift"}, KEY_NAME_TO_VK["v"])

        self._pressed_vks: set[int] = set()
        self._ptt_active = False
        self._thread: threading.Thread | None = None
        self._thread_id: int = 0
        self._hook_handle: Any = None
        self._hook_proc_ref: Any = None

    def configure(
        self,
        recording_mode: str,
        push_to_talk_key: str,
        toggle_key: str,
        paste_last_key: str,
        paste_last_raw_key: str,
    ) -> None:
        """热更新快捷键绑定。"""
        with self._lock:
            self._recording_mode = recording_mode
            self._ptt_spec = parse_shortcut(push_to_talk_key)
            self._toggle_spec = parse_shortcut(toggle_key)
            self._paste_last_spec = parse_shortcut(paste_last_key)
            self._paste_raw_spec = parse_shortcut(paste_last_raw_key)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._run_loop, name="liuyu-hotkey-hook", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        tid = self._thread_id
        if tid:
            _user32.PostThreadMessageW(tid, WM_QUIT, 0, 0)
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None

    def _mods_match(self, required_mods: set[str], trigger_vk: int) -> bool:
        """严格校验修饰键状态，防止 ctrl+alt+shift+v 同时误触发 ctrl+alt+v。"""
        active_mods: set[str] = set()
        for mod_name, vks in _MODIFIER_ALIASES.items():
            if mod_name == "control":
                continue
            if any((vk in self._pressed_vks and vk != trigger_vk) for vk in vks):
                active_mods.add(mod_name)
        return active_mods == required_mods

    def _dispatch_async(self, fn: Callable[[], None]) -> None:
        threading.Thread(target=fn, daemon=True).start()

    def _handle_key_event(self, wparam: int, kb: _KBDLLHOOKSTRUCT) -> None:
        # 忽略由程序自身 SendInput 注入的模拟按键（如 Ctrl+V）
        if kb.flags & LLKHF_INJECTED:
            return

        vk = int(kb.vkCode)
        is_down = wparam in (WM_KEYDOWN, WM_SYSKEYDOWN)
        is_up = wparam in (WM_KEYUP, WM_SYSKEYUP)

        with self._lock:
            mode = self._recording_mode
            ptt_mods, ptt_vk = self._ptt_spec
            tog_mods, tog_vk = self._toggle_spec
            pl_mods, pl_vk = self._paste_last_spec
            pr_mods, pr_vk = self._paste_raw_spec

        if is_down:
            was_down = vk in self._pressed_vks
            self._pressed_vks.add(vk)

            # Esc 取消录音
            if vk == KEY_NAME_TO_VK["esc"] and not was_down:
                self._ptt_active = False
                self._dispatch_async(self._on_cancel)
                return

            # 按住说话触发
            if mode == "push_to_talk" and ptt_vk is not None and vk == ptt_vk:
                if not self._ptt_active and self._mods_match(ptt_mods, vk):
                    self._ptt_active = True
                    self._dispatch_async(self._on_ptt_down)
                return

            # 若按住单修饰键（如右 Shift）期间又按了其他普通键（比如打大写字母），自动判定为正常打字并取消误触
            if self._ptt_active and ptt_vk in (0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5) and vk != ptt_vk:
                self._ptt_active = False
                self._dispatch_async(self._on_cancel)
                return

            if not was_down:
                if tog_vk is not None and vk == tog_vk and self._mods_match(tog_mods, vk):
                    self._dispatch_async(self._on_toggle)
                    return
                if pr_vk is not None and vk == pr_vk and self._mods_match(pr_mods, vk):
                    self._dispatch_async(self._on_paste_last_raw)
                    return
                if pl_vk is not None and vk == pl_vk and self._mods_match(pl_mods, vk):
                    self._dispatch_async(self._on_paste_last)
                    return

        elif is_up:
            self._pressed_vks.discard(vk)
            if self._ptt_active and ptt_vk is not None and vk == ptt_vk:
                self._ptt_active = False
                self._dispatch_async(self._on_ptt_up)

    def _run_loop(self) -> None:
        self._thread_id = int(_kernel32.GetCurrentThreadId())

        def _low_level_proc(n_code: int, wparam: int, lparam: int) -> int:
            if n_code >= 0 and lparam:
                try:
                    kb = ctypes.cast(lparam, ctypes.POINTER(_KBDLLHOOKSTRUCT)).contents
                    self._handle_key_event(int(wparam), kb)
                except Exception as exc:
                    logger.debug("热键回调处理异常: %s", exc)
            return int(_user32.CallNextHookEx(self._hook_handle, n_code, wparam, lparam))

        self._hook_proc_ref = _HOOKPROC(_low_level_proc)
        self._hook_handle = _user32.SetWindowsHookExW(WH_KEYBOARD_LL, self._hook_proc_ref, None, 0)
        if not self._hook_handle:
            logger.error("安装 Windows 全局键盘钩子失败 err=%s", ctypes.get_last_error())
            return

        logger.info("Windows 全局键盘钩子已就绪")
        msg = wintypes.MSG()
        while _user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            pass

        if self._hook_handle:
            _user32.UnhookWindowsHookEx(self._hook_handle)
            self._hook_handle = None
