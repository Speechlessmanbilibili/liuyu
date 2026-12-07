"""Windows 前台窗口上下文感知路由器（情景模式自动切换）。

通过 Win32 API 获取当前获得输入焦点的进程名与窗口标题，
并结合站点关键词与映射表自动匹配“代码与技术”“即时聊天”“邮件与正式文档”或自定义模板，
整个过程纯本地零网络依赖、耗时不足 2 毫秒。
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import Any

import psutil

from .config import LiuyuConfig, ProfileConfig

# 常见浏览器进程名集合，用于识别网页应用场景
_BROWSER_PROCESSES: frozenset[str] = frozenset(
    {
        "chrome.exe",
        "msedge.exe",
        "firefox.exe",
        "brave.exe",
        "arc.exe",
        "ego.exe",
        "ego-lite.exe",
        "vivaldi.exe",
        "opera.exe",
    }
)

# 浏览器标题关键词到域名的轻量离线推断映射（免去重型 UIA 跨进程阻塞）
_TITLE_SITE_HINTS: tuple[tuple[str, str], ...] = (
    ("github", "github.com"),
    ("gitlab", "gitlab.com"),
    ("gmail", "mail.google.com"),
    ("qq邮箱", "mail.qq.com"),
    ("outlook", "outlook.office.com"),
)


@dataclass
class ForegroundContext:
    """当前焦点应用上下文信息。"""

    process_name: str
    window_title: str
    is_browser: bool
    matched_site: str
    profile_id: str
    profile_name: str
    route_reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "process_name": self.process_name,
            "window_title": self.window_title,
            "is_browser": self.is_browser,
            "matched_site": self.matched_site,
            "profile_id": self.profile_id,
            "profile_name": self.profile_name,
            "route_reason": self.route_reason,
        }


def get_foreground_app_info() -> tuple[str, str]:
    """获取当前 Windows 前台焦点窗口的进程名（小写）与窗口标题。"""
    try:
        user32 = ctypes.windll.user32
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return "", ""

        # 读取窗口标题
        length = user32.GetWindowTextLengthW(hwnd)
        title = ""
        if length > 0:
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            title = buf.value.strip()

        # 读取进程 PID 与名称
        pid = ctypes.c_ulong(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        proc_name = ""
        if pid.value:
            try:
                proc_name = psutil.Process(pid.value).name().lower()
            except Exception:
                proc_name = ""

        return proc_name, title
    except Exception:
        return "", ""


def resolve_context_profile(config: LiuyuConfig) -> tuple[ProfileConfig, ForegroundContext]:
    """根据当前前台窗口与用户映射规则，自动决定本次听写使用的情景模板。"""
    proc_name, title = get_foreground_app_info()
    is_browser = proc_name in _BROWSER_PROCESSES
    matched_site = ""
    chosen_id = config.default_profile_id
    reason = "default"

    if config.auto_switch_profile:
        # 1. 若在浏览器中，优先根据标题或域名规则匹配网页应用情景
        if is_browser and title:
            title_low = title.lower()
            for domain, prof_id in config.site_profile_map.items():
                if domain.lower() in title_low:
                    matched_site = domain
                    chosen_id = prof_id
                    reason = f"site:{domain}"
                    break
            if not matched_site:
                for kw, domain in _TITLE_SITE_HINTS:
                    if kw in title_low and domain in config.site_profile_map:
                        matched_site = domain
                        chosen_id = config.site_profile_map[domain]
                        reason = f"site_hint:{domain}"
                        break

        # 2. 按桌面进程名匹配情景模式
        if reason == "default" and proc_name:
            app_map_low = {k.lower(): v for k, v in config.app_profile_map.items()}
            if proc_name in app_map_low:
                chosen_id = app_map_low[proc_name]
                reason = f"app:{proc_name}"

    profile = config.get_profile(chosen_id)
    ctx = ForegroundContext(
        process_name=proc_name,
        window_title=title[:80],
        is_browser=is_browser,
        matched_site=matched_site,
        profile_id=profile.id,
        profile_name=profile.name,
        route_reason=reason,
    )
    return profile, ctx
