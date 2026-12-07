"""Windows 浮窗底层真实桌面区域轻量采样器（64 位句柄安全版）。

当 Tauri 悬浮窗启用 WDA_EXCLUDEFROMCAPTURE（截屏穿透浮窗自身）后，本模块通过 Win32 GDI BitBlt
在约 1~2 毫秒内截取浮窗正下方一小块真实桌面画面（默认 420x124），同时计算该区域感知亮度，
输出轻量 JPEG Data URL 供前端 WebGL 物理液态玻璃着色器执行真实 Snell 折射与明暗自适应。
"""

from __future__ import annotations

import base64
import ctypes
import io
import sys
from ctypes import wintypes
from typing import Any

import numpy as np

DEFAULT_OVERLAY_W = 420
DEFAULT_OVERLAY_H = 124
DEFAULT_BOTTOM_MARGIN = 56


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class _BITMAPINFO(ctypes.Structure):
    _fields_ = [
        ("bmiHeader", _BITMAPINFOHEADER),
        ("bmiColors", wintypes.DWORD * 3),
    ]


# 严格声明 64 位 Windows 句柄参数与返回类型，防止句柄高位被默认 c_int 截断
if sys.platform == "win32":
    _user32 = ctypes.WinDLL("user32", use_last_error=True)
    _gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)

    _user32.GetSystemMetrics.argtypes = [ctypes.c_int]
    _user32.GetSystemMetrics.restype = ctypes.c_int
    _user32.GetDC.argtypes = [wintypes.HWND]
    _user32.GetDC.restype = wintypes.HDC
    _user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
    _user32.ReleaseDC.restype = ctypes.c_int

    _gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
    _gdi32.CreateCompatibleDC.restype = wintypes.HDC
    _gdi32.DeleteDC.argtypes = [wintypes.HDC]
    _gdi32.DeleteDC.restype = wintypes.BOOL
    _gdi32.CreateCompatibleBitmap.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]
    _gdi32.CreateCompatibleBitmap.restype = wintypes.HBITMAP
    _gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
    _gdi32.SelectObject.restype = wintypes.HGDIOBJ
    _gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    _gdi32.DeleteObject.restype = wintypes.BOOL
    _gdi32.BitBlt.argtypes = [
        wintypes.HDC,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.HDC,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.DWORD,
    ]
    _gdi32.BitBlt.restype = wintypes.BOOL
    _gdi32.GetDIBits.argtypes = [
        wintypes.HDC,
        wintypes.HBITMAP,
        wintypes.UINT,
        wintypes.UINT,
        ctypes.c_void_p,
        ctypes.POINTER(_BITMAPINFO),
        wintypes.UINT,
    ]
    _gdi32.GetDIBits.restype = ctypes.c_int


def capture_overlay_backdrop(
    width: int = DEFAULT_OVERLAY_W,
    height: int = DEFAULT_OVERLAY_H,
    bottom_margin: int = DEFAULT_BOTTOM_MARGIN,
) -> dict[str, Any] | None:
    """截取主显示器底部居中悬浮窗正下方的真实桌面区域并计算平均相对亮度。"""
    if sys.platform != "win32":
        return None

    try:
        screen_w = int(_user32.GetSystemMetrics(0))
        screen_h = int(_user32.GetSystemMetrics(1))
        if screen_w <= 0 or screen_h <= 0:
            return None

        try:
            dpi = int(_user32.GetDpiForSystem())
            scale = max(1.0, dpi / 96.0)
        except Exception:
            scale = 1.0

        cap_w = min(screen_w, max(160, int(width * scale)))
        cap_h = min(screen_h, max(64, int(height * scale)))
        x = max(0, (screen_w - cap_w) // 2)
        y = max(0, screen_h - cap_h - int(bottom_margin * scale))

        hdc_screen = _user32.GetDC(None)
        if not hdc_screen:
            return None

        hdc_mem = _gdi32.CreateCompatibleDC(hdc_screen)
        hbm = _gdi32.CreateCompatibleBitmap(hdc_screen, cap_w, cap_h)
        old_obj = _gdi32.SelectObject(hdc_mem, hbm)

        try:
            # SRCCOPY | CAPTUREBLT (0x40CC0020)：包含分层窗口但自动跳过设置了 WDA_EXCLUDEFROMCAPTURE 的浮窗
            _gdi32.BitBlt(hdc_mem, 0, 0, cap_w, cap_h, hdc_screen, x, y, 0x00CC0020)

            bmi = _BITMAPINFO()
            bmi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
            bmi.bmiHeader.biWidth = cap_w
            bmi.bmiHeader.biHeight = -cap_h
            bmi.bmiHeader.biPlanes = 1
            bmi.bmiHeader.biBitCount = 32
            bmi.bmiHeader.biCompression = 0

            buf = (ctypes.c_ubyte * (cap_w * cap_h * 4))()
            lines = _gdi32.GetDIBits(hdc_mem, hbm, 0, cap_h, ctypes.byref(buf), ctypes.byref(bmi), 0)
            if lines <= 0:
                return None

            bgra = np.frombuffer(buf, dtype=np.uint8).reshape((cap_h, cap_w, 4))
            rgb = bgra[:, :, [2, 1, 0]]

            # 若受限于非交互会话或安全桌面导致采出全黑无效画面，返回空让浮窗回退无纹理清透态
            if int(rgb.max()) == 0:
                return None

            cy0, cy1 = cap_h // 4, (cap_h * 3) // 4
            cx0, cx1 = cap_w // 6, (cap_w * 5) // 6
            center_patch = rgb[cy0:cy1, cx0:cx1].astype(np.float32) / 255.0
            luma = float(
                np.mean(
                    0.2126 * center_patch[:, :, 0]
                    + 0.7152 * center_patch[:, :, 1]
                    + 0.0722 * center_patch[:, :, 2]
                )
            )

            data_url = ""
            try:
                from PIL import Image  # type: ignore

                im = Image.fromarray(rgb, mode="RGB")
                if cap_w > 520:
                    im = im.resize((520, int(cap_h * 520 / cap_w)), Image.BILINEAR)
                out = io.BytesIO()
                im.save(out, format="JPEG", quality=84)
                b64 = base64.b64encode(out.getvalue()).decode("ascii")
                data_url = f"data:image/jpeg;base64,{b64}"
            except Exception:
                data_url = ""

            return {
                "data_url": data_url,
                "luma": round(luma, 3),
                "is_light": luma >= 0.56,
                "width": cap_w,
                "height": cap_h,
            }
        finally:
            _gdi32.SelectObject(hdc_mem, old_obj)
            _gdi32.DeleteObject(hbm)
            _gdi32.DeleteDC(hdc_mem)
            _user32.ReleaseDC(None, hdc_screen)
    except Exception:
        return None
