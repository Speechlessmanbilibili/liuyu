"""流语配置模型与本地 TOML 持久化管理。

用户配置文件与模型缓存默认存放于 %LOCALAPPDATA%/Liuyu 目录，
确保项目代码仓库内不留存任何个人 API Key 或私密配置，且支持完全离线启动。
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Literal

import tomli_w
from pydantic import BaseModel, Field

from .prompts import BUILTIN_PROFILES


def get_app_data_dir() -> Path:
    """获取流语本地应用数据根目录（Windows 下默认在 %LOCALAPPDATA%/Liuyu）。"""
    env_override = os.environ.get("LIUYU_DATA_DIR", "").strip()
    if env_override:
        root = Path(env_override)
    else:
        local_app = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".local" / "share")
        root = Path(local_app) / "Liuyu"
    root.mkdir(parents=True, exist_ok=True)
    return root


def get_models_root_dir() -> Path:
    """获取默认模型权重缓存目录。"""
    path = get_app_data_dir() / "models"
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_config_path() -> Path:
    """获取主配置文件路径。"""
    return get_app_data_dir() / "config.toml"


class ProfileConfig(BaseModel):
    """单个情景模式配置。"""

    id: str
    name: str
    description: str = ""
    prompt: str


def _default_profiles() -> list[ProfileConfig]:
    return [
        ProfileConfig(
            id=p.id,
            name=p.name,
            description=p.description,
            prompt=p.prompt,
        )
        for p in BUILTIN_PROFILES
    ]


class LiuyuConfig(BaseModel):
    """流语全局配置模型。"""

    # —— 快捷键与录音控制 ——
    recording_mode: Literal["push_to_talk", "toggle"] = "push_to_talk"
    push_to_talk_key: str = "right_shift"
    toggle_key: str = "ctrl+alt+space"
    paste_last_key: str = "ctrl+alt+v"
    paste_last_raw_key: str = "ctrl+alt+shift+v"
    audio_input_device: str = ""
    # 抢跑预缓冲毫秒数：保持轻量环形录音，按下快捷键瞬间将开口前片段拼入，避免吞掉第一字
    pre_roll_ms: int = Field(default=240, ge=0, le=800)
    audio_feedback: bool = True
    audio_feedback_volume: float = Field(default=0.65, ge=0.0, le=1.0)
    duck_system_volume: bool = False
    duck_volume_ratio: float = Field(default=0.2, ge=0.0, le=1.0)
    max_toggle_seconds: int = Field(default=600, ge=30, le=3600)

    # —— 离线语音识别（默认显卡加速，可回退 CPU） ——
    asr_engine: Literal["qwen3_onnx", "faster_whisper", "parakeet_onnx"] = "qwen3_onnx"
    compute_device: Literal["cuda", "auto", "cpu"] = "cuda"
    whisper_model_size: Literal["large-v3-turbo", "medium", "small", "large-v3"] = "large-v3-turbo"
    # 支持自定义本地模型路径（留空则自动扫描 %LOCALAPPDATA%/Liuyu/models 等常见位置）
    qwen_model_dir: str = ""
    parakeet_model_dir: str = ""
    # 语言策略：默认 auto 不强锁纯中文，防止将口述英文如 three 归化为“三”
    language_mode: Literal["auto", "zh", "en"] = "auto"
    # 离线智能阿拉伯数字规范器（断网同样生效）
    enable_local_number_norm: bool = True
    # 国内直连模型镜像源（下载大体积权重时优先直连，节省代理流量）
    model_mirror_url: str = "https://hf-mirror.com"
    hotwords: list[str] = Field(
        default_factory=lambda: [
            "three",
            "Tauri",
            "React",
            "TypeScript",
            "Python",
            "FastAPI",
            "GitHub",
            "CUDA",
            "ONNX",
            "API",
        ]
    )
    word_replacements: dict[str, str] = Field(default_factory=dict)

    # —— 大语言模型润色（默认云端接口 + 本地双轨 + 断网无感离线降级） ——
    llm_enabled: bool = True
    llm_provider: Literal[
        "openai_compatible",
        "deepseek",
        "gemini",
        "anthropic",
        "ollama",
        "local_llama",
    ] = "openai_compatible"
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_api_key: str = ""
    llm_model: str = "deepseek-chat"
    local_llm_endpoint: str = "http://127.0.0.1:11434/v1"
    local_llm_model: str = "gemma3:4b"
    # 断网或云端不可用时的降级策略：优先尝试本地大模型或直接输出本地规整结果
    offline_fallback_mode: Literal["local_llm_then_raw", "raw_only"] = "local_llm_then_raw"
    llm_timeout_seconds: float = Field(default=6.0, ge=1.0, le=30.0)
    # 按中文字数 + 英文词数精确计算，低于此值跳过大模型直接秒出
    min_units_for_llm: int = Field(default=4, ge=0, le=50)
    chunk_units_limit: int = Field(default=260, ge=80, le=1200)
    enable_output_guard: bool = True
    anti_domestication_strict: bool = True

    # —— 情景模式自动路由 ——
    auto_switch_profile: bool = True
    default_profile_id: str = "general"
    app_profile_map: dict[str, str] = Field(
        default_factory=lambda: {
            "code.exe": "code",
            "cursor.exe": "code",
            "antigravity.exe": "code",
            "devenv.exe": "code",
            "windowsterminal.exe": "code",
            "powershell.exe": "code",
            "pwsh.exe": "code",
            "wechat.exe": "chat",
            "weixin.exe": "chat",
            "qq.exe": "chat",
            "slack.exe": "chat",
            "discord.exe": "chat",
            "feishu.exe": "chat",
            "outlook.exe": "email",
            "foxmail.exe": "email",
            "thunderbird.exe": "email",
        }
    )
    site_profile_map: dict[str, str] = Field(
        default_factory=lambda: {
            "github.com": "code",
            "gitlab.com": "code",
            "mail.google.com": "email",
            "mail.qq.com": "email",
            "outlook.office.com": "email",
            "outlook.live.com": "email",
        }
    )
    profiles: list[ProfileConfig] = Field(default_factory=_default_profiles)

    # —— 上屏与液态玻璃浮窗 ——
    input_method: Literal["clipboard", "typing"] = "clipboard"
    restore_clipboard: bool = True
    clipboard_restore_delay_ms: int = Field(default=700, ge=100, le=3000)
    show_overlay: bool = True

    def get_profile(self, profile_id: str) -> ProfileConfig:
        """按 ID 查找情景模板，未命中时回退到默认或首个模板。"""
        for p in self.profiles:
            if p.id == profile_id:
                return p
        for p in self.profiles:
            if p.id == self.default_profile_id:
                return p
        return self.profiles[0] if self.profiles else _default_profiles()[0]


class ConfigManager:
    """线程安全的 TOML 配置读写器。"""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or get_config_path()
        self.config: LiuyuConfig = self.load()

    def load(self) -> LiuyuConfig:
        """从磁盘加载配置；若文件不存在或损坏则生成默认配置。"""
        if not self.path.exists():
            cfg = LiuyuConfig()
            self.save(cfg)
            return cfg
        try:
            with self.path.open("rb") as f:
                raw = tomllib.load(f)
            return LiuyuConfig.model_validate(raw)
        except Exception:
            cfg = LiuyuConfig()
            return cfg

    def save(self, cfg: LiuyuConfig | None = None) -> LiuyuConfig:
        """将当前配置持久化为 UTF-8 TOML 文件。"""
        if cfg is not None:
            self.config = cfg
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.config.model_dump(mode="json")
        with self.path.open("wb") as f:
            tomli_w.dump(payload, f)
        return self.config

    def update(self, patch: dict) -> LiuyuConfig:
        """局部合并更新配置并持久化。"""
        merged = self.config.model_dump(mode="python")
        merged.update(patch)
        updated = LiuyuConfig.model_validate(merged)
        return self.save(updated)
