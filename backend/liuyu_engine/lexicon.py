"""精选词库订阅拉取、智能筛选、本地离线缓存与高速大小写纠偏引擎。

采用“精选过滤 + 两级词库”策略（避免把语音模型早已熟知的基础词一股脑灌入）：
1. 内置精挑细选的离线高价值科技/AI/开发专有名词表（断网立即可用）；
2. 支持按需从雾凇拼音 iDvel/rime-ice 或任意自定义 GitHub Raw 链接拉取词库，
   并在入库时自动筛除模型先验已掌握的普通英文词，只保留驼峰、混合大小写、
   带符号版本号或易被听错/拆词的高价值专有名词；
3. 拉取一次即本地缓存，断网时以毫秒级正则边界匹配完成离线专有名词大小写校对。
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from .config import get_app_data_dir

# 内置持续维护的 GitHub 词库订阅源
DEFAULT_LEXICON_SOURCES: list[dict[str, str]] = [
    {
        "id": "rime_ice_en_ext",
        "name": "雾凇拼音 · 英文科技与品牌扩展词库（自动精选高价值词）",
        "repo": "iDvel/rime-ice",
        "url": "https://raw.githubusercontent.com/iDvel/rime-ice/main/en_dicts/en_ext.dict.yaml",
        "format": "rime_yaml",
    },
    {
        "id": "rime_ice_cn_en",
        "name": "雾凇拼音 · 中英混写高频词库（自动精选）",
        "repo": "iDvel/rime-ice",
        "url": "https://raw.githubusercontent.com/iDvel/rime-ice/main/en_dicts/cn_en.txt",
        "format": "tab_first_col",
    },
]

# 语音识别模型先验已经很稳的基础词（过滤掉，避免冗余占位）
_COMMON_KNOWN_WORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "with", "this", "that", "from", "have", "are", "you",
        "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
        "apple", "google", "windows", "linux", "android", "python", "java", "office",
        "word", "excel", "email", "internet", "computer", "video", "audio", "music",
        "hello", "world", "test", "demo", "code", "data", "file", "open", "close",
        "start", "stop", "save", "copy", "paste", "ok", "yes", "no",
    }
)

# 内置离线精选高价值专有名词（模型易写错大小写或容易在中文语境下被拆分/归化）
CURATED_OFFLINE_TECH_TERMS: tuple[str, ...] = (
    "DeepSeek", "ChatGPT", "OpenAI", "Claude", "Anthropic", "Gemini", "Antigravity",
    "GitHub", "GitLab", "TypeScript", "JavaScript", "FastAPI", "WebSocket", "WebView2",
    "Tauri", "PyTorch", "TensorFlow", "HuggingFace", "ModelScope", "Ollama", "vLLM",
    "ONNX", "CUDA", "cuDNN", "DirectML", "Vulkan", "TensorRT", "Blackwell",
    "Whisper", "Qwen", "Qwen3", "Parakeet", "SenseVoice", "FunASR", "Silero",
    "llama.cpp", "sherpa-onnx", "faster-whisper", "CTranslate2",
    "Next.js", "Nuxt", "Vue", "React", "Vite", "Tailwind", "Electron", "Rust", "Cargo",
    "Node.js", "pnpm", "PostgreSQL", "MySQL", "SQLite", "Redis", "MongoDB",
    "Docker", "Kubernetes", "GraphQL", "gRPC", "RESTful", "OAuth", "JWT",
    "PowerShell", "WSL", "FFmpeg", "OpenCV", "NumPy", "Pydantic", "Uvicorn",
    "iPhone", "iPad", "macOS", "iOS", "Xcode", "AirPods", "MacBook", "ThinkPad", "ThinkPlus",
    "Bilibili", "WeChat", "Feishu", "Notion", "Obsidian", "Raycast", "Cursor", "Codex",
    "Markdown", "LaTeX", "KaTeX", "Mermaid", "YAML", "TOML", "JSON", "JSONL", "UTF-8",
    "MCP", "RAG", "LoRA", "GGUF", "FP16", "BF16", "INT8", "VRAM", "GPU", "CPU", "API", "SDK", "CLI",
)


@dataclass
class LexiconSyncResult:
    """单次词库拉取同步结果。"""

    source_id: str
    ok: bool
    raw_count: int = 0
    selected_count: int = 0
    error: str = ""


def _is_high_value_term(token: str) -> bool:
    """判断词条是否属于模型易错的高价值专有名词（过滤普通基础英文词）。

    入选条件（满足其一即可）：
    1. 驼峰或内部混合大小写（如 GitHub、TypeScript、FastAPI、macOS、iPhone）；
    2. 含技术连接符或版本号符号（如 Next.js、llama.cpp、C++、C#、GPT-5）；
    3. 全大写 2~6 位高信息量缩写（如 CUDA、ONNX、JSON、YAML、VRAM、SQL）；
    4. 中英混写高频词（如 B站、A股、C语言、3D打印）。
    """
    low = token.lower()
    if low in _COMMON_KNOWN_WORDS:
        return False

    # 中英混写词：既含英文字母又含汉字
    has_ascii_alpha = any("a" <= c.lower() <= "z" for c in token)
    has_cjk = any("\u4e00" <= c <= "\u9fff" for c in token)
    if has_ascii_alpha and has_cjk and len(token) <= 16:
        return True

    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9.+#-]{1,32}", token):
        return False

    # 含内部大写字母（驼峰/特殊品牌写法，如 iPhone、macOS、DeepSeek、PyTorch）
    has_inner_upper = any(c.isupper() for c in token[1:])
    has_lower = any(c.islower() for c in token)
    if has_inner_upper and has_lower:
        return True

    # 含点号、加号、井号或连字符的技术词（如 Node.js、C++、GPT-4o）
    if any(sym in token for sym in (".", "+", "#", "-")):
        return True

    # 纯大写技术缩写（2~6 个字符，且不在常见词中）
    if token.isupper() and 2 <= len(token) <= 6 and token.isalpha():
        return True

    return False


def parse_remote_lexicon_text(raw_text: str, fmt: str = "auto", selective: bool = True) -> tuple[list[str], int]:
    """解析 Rime .dict.yaml、Tab 分隔或每行一词文本，并按需精选高价值词条。"""
    lines = raw_text.splitlines()
    selected: list[str] = []
    seen: set[str] = set()
    raw_total = 0

    in_yaml_header = fmt == "rime_yaml" or (fmt == "auto" and "---" in raw_text[:300])
    passed_header = not in_yaml_header

    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if not passed_header:
            if line == "...":
                passed_header = True
            continue

        token = line.split("\t", 1)[0].strip()
        if not token or len(token) > 36:
            continue
        if len(token) == 1 and token.isascii():
            continue

        raw_total += 1
        if selective and not _is_high_value_term(token):
            continue
        if token not in seen:
            seen.add(token)
            selected.append(token)

    return selected, raw_total


class LexiconManager:
    """本地离线精选词库缓存与毫秒级专有名词大小写规范器。"""

    def __init__(self, cache_path: Path | None = None) -> None:
        self.cache_path = cache_path or (get_app_data_dir() / "lexicon_cache.json")
        self._case_map: dict[str, str] = {}
        self._meta: dict[str, Any] = {"sources": {}, "total_case_terms": 0}
        self._regex = re.compile(r"(?<![A-Za-z0-9_])([A-Za-z][A-Za-z0-9.+#-]{1,32})(?![A-Za-z0-9_])")
        self.load_cache()

    def load_cache(self) -> None:
        """纯离线启动加载：始终包含内置精选科技词，并合并本地已同步的远程精选词。"""
        remote_terms: list[str] = []
        if self.cache_path.exists():
            try:
                data = json.loads(self.cache_path.read_text(encoding="utf-8"))
                self._meta = data.get("meta", {"sources": {}, "total_case_terms": 0})
                remote_terms = data.get("terms", [])
            except Exception:
                remote_terms = []
        self._rebuild_index(list(CURATED_OFFLINE_TECH_TERMS) + remote_terms)

    def _rebuild_index(self, terms: list[str]) -> None:
        case_map: dict[str, str] = {}
        for t in terms:
            if re.fullmatch(r"[A-Za-z][A-Za-z0-9.+#-]{1,32}", t) and any(c.isupper() for c in t):
                low = t.lower()
                if low in _COMMON_KNOWN_WORDS:
                    continue
                if low not in case_map:
                    case_map[low] = t

        self._case_map = case_map
        self._meta["total_case_terms"] = len(case_map)
        self._meta["curated_builtin_count"] = len(CURATED_OFFLINE_TECH_TERMS)

    def get_status(self) -> dict[str, Any]:
        """返回本地精选词库状态与内置可订阅源。"""
        return {
            "cache_path": str(self.cache_path),
            "total_case_terms": len(self._case_map),
            "curated_builtin_count": len(CURATED_OFFLINE_TECH_TERMS),
            "synced_sources": self._meta.get("sources", {}),
            "default_sources": DEFAULT_LEXICON_SOURCES,
        }

    async def sync_sources(self, sources: list[dict[str, str]] | None = None) -> list[LexiconSyncResult]:
        """从 GitHub 拉取词库，经高价值精选过滤后缓存到本地供离线使用。"""
        target_sources = sources or DEFAULT_LEXICON_SOURCES
        results: list[LexiconSyncResult] = []
        existing_terms_by_src: dict[str, list[str]] = {}

        if self.cache_path.exists():
            try:
                old = json.loads(self.cache_path.read_text(encoding="utf-8"))
                existing_terms_by_src = old.get("by_source", {})
            except Exception:
                existing_terms_by_src = {}

        async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
            for src in target_sources:
                src_id = src.get("id") or src.get("url", "custom")
                url = src["url"]
                fmt = src.get("format", "auto")
                # 用户自定义单源默认不做严苛过滤，内置大词库默认启用高价值精选
                selective = src.get("selective", "true") != "false"
                try:
                    resp = await client.get(url)
                    resp.raise_for_status()
                    parsed, raw_count = parse_remote_lexicon_text(resp.text, fmt=fmt, selective=selective)
                    existing_terms_by_src[src_id] = parsed
                    self._meta.setdefault("sources", {})[src_id] = {
                        "name": src.get("name", src_id),
                        "url": url,
                        "raw_count": raw_count,
                        "selected_count": len(parsed),
                        "updated_at": int(time.time()),
                    }
                    results.append(
                        LexiconSyncResult(
                            source_id=src_id,
                            ok=True,
                            raw_count=raw_count,
                            selected_count=len(parsed),
                        )
                    )
                except Exception as exc:
                    results.append(LexiconSyncResult(source_id=src_id, ok=False, error=str(exc)))

        merged_remote: list[str] = []
        seen: set[str] = set()
        for items in existing_terms_by_src.values():
            for item in items:
                if item not in seen:
                    seen.add(item)
                    merged_remote.append(item)

        self._rebuild_index(list(CURATED_OFFLINE_TECH_TERMS) + merged_remote)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "meta": self._meta,
            "by_source": existing_terms_by_src,
            "terms": merged_remote,
        }
        self.cache_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return results

    def apply_offline_polish(
        self,
        text: str,
        user_hotwords: list[str] | None = None,
        word_replacements: dict[str, str] | None = None,
    ) -> str:
        """离线毫秒级词表规整：先执行用户自定义精确替换，再校对高价值专有名词大小写。"""
        if not text:
            return text

        out = text
        if word_replacements:
            for src_word, dst_word in sorted(word_replacements.items(), key=lambda kv: len(kv[0]), reverse=True):
                if src_word and src_word in out:
                    out = out.replace(src_word, dst_word)

        effective_map = dict(self._case_map)
        if user_hotwords:
            for hw in user_hotwords:
                clean = hw.strip()
                if re.fullmatch(r"[A-Za-z][A-Za-z0-9.+#-]{1,32}", clean):
                    effective_map[clean.lower()] = clean

        if not effective_map:
            return out

        def _fix_case(match: re.Match[str]) -> str:
            token = match.group(1)
            target = effective_map.get(token.lower())
            if target is None or token == target:
                return token
            if token.islower() or token.isupper():
                return target
            return token

        return self._regex.sub(_fix_case, out)
