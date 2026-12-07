"""大语言模型智能润色器（默认云端接口 + 本地大模型双轨 + 断网无感离线兜底）。

核心保障：
1. 默认走云端大语言模型（OpenAI 兼容 / DeepSeek / Gemini / Anthropic），同时支持切换本地 Ollama / llama-server；
2. 保证无网络连接或未填密钥时依然丝滑可用：若云端不可达或超时，按配置自动回退本地大模型，
   本地未启动时毫秒级无感输出经本地克制数字规范与精选词库处理后的原文，绝不阻塞、绝不丢字；
3. 按中英精确词元计数做短句阈值判断与超长分段清理，修复中文整段被误判为 1 词的问题；
4. 配备防提示词注入输出护栏，拦截大模型将口述内容误作指令回答或异常暴增的情况。
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from typing import Any

import httpx

from .config import LiuyuConfig, ProfileConfig
from .lexicon import LexiconManager
from .number_normalizer import count_text_units, normalize_chinese_numbers
from .prompts import build_polisher_messages

logger = logging.getLogger("liuyu.llm")

# 常见的模型越权回答前缀特征，触发输出护栏时自动回退离线规整原文
_GUARD_REFUSAL_OR_REPLY_PREFIXES: tuple[str, ...] = (
    "好的，",
    "当然可以",
    "以下是为您",
    "作为人工智能",
    "作为一个AI",
    "抱歉，我无法",
    "Sure, here",
    "Here is the",
    "I'm sorry, I cannot",
)


@dataclass
class PolishResult:
    """一次文本后处理与大语言模型润色的完整结果。"""

    final_text: str
    raw_text: str
    offline_text: str
    used_llm: bool
    mode: str  # "cloud_llm" | "local_llm" | "offline_fallback" | "skipped_short" | "llm_disabled"
    provider_label: str
    elapsed_ms: int
    fallback_reason: str = ""


def split_text_for_chunking(text: str, max_units: int) -> list[str]:
    """按中英精确词元数在自然句末标点处拆分超长听写文本，防止单次润色超时或漏字。"""
    if count_text_units(text) <= max_units:
        return [text]

    sentences = re.split(r"(?<=[。！？!?；;\n])", text)
    chunks: list[str] = []
    buf: list[str] = []
    buf_units = 0

    for sent in sentences:
        if not sent:
            continue
        u = count_text_units(sent)
        if buf and buf_units + u > max_units:
            chunks.append("".join(buf).strip())
            buf = [sent]
            buf_units = u
        else:
            buf.append(sent)
            buf_units += u

    if buf:
        chunks.append("".join(buf).strip())

    return [c for c in chunks if c]


def _clean_llm_wrapper(text: str) -> str:
    """剥离大模型偶发带出的边界标签或多余首尾引号。"""
    out = text.strip()
    out = re.sub(r"^<TRANSCRIPT>\s*", "", out, flags=re.IGNORECASE)
    out = re.sub(r"\s*</TRANSCRIPT>$", "", out, flags=re.IGNORECASE)
    # 若模型误用整段成对引号或代码块包裹，剥离外层
    if out.startswith("```") and out.endswith("```"):
        lines = out.splitlines()
        if len(lines) >= 3:
            out = "\n".join(lines[1:-1]).strip()
    return out.strip()


def _passes_output_guard(source_text: str, candidate: str) -> tuple[bool, str]:
    """输出安全护栏：防止模型把听写问题当任务回答而暴增，或异常吞字清空。"""
    if not candidate or not candidate.strip():
        return False, "empty_output"

    src_units = max(1, count_text_units(source_text))
    dst_units = count_text_units(candidate)

    # 文本理应是压缩或等长清理，暴增超过阈值说明模型很可能在回答或续写
    if src_units >= 6 and dst_units > max(src_units * 2.1, src_units + 35):
        return False, f"output_bloated({src_units}->{dst_units})"

    # 过度截断保护（排除口语重复极多的短句）
    if src_units >= 15 and dst_units < max(3, int(src_units * 0.25)):
        return False, f"output_truncated({src_units}->{dst_units})"

    for prefix in _GUARD_REFUSAL_OR_REPLY_PREFIXES:
        if candidate.startswith(prefix) and not source_text.startswith(prefix):
            return False, f"assistant_reply_detected({prefix})"

    return True, ""


class LLMPolisher:
    """双轨大语言模型润色器，内置离线零卡顿兜底管线。"""

    def __init__(self, lexicon: LexiconManager) -> None:
        self._lexicon = lexicon

    def apply_offline_pipeline(self, raw_text: str, config: LiuyuConfig) -> str:
        """100% 离线毫秒级后处理：克制型数字规范 + 精选词库大小写与词条替换。"""
        out = raw_text.strip()
        if not out:
            return ""
        if config.enable_local_number_norm:
            out = normalize_chinese_numbers(out)
        out = self._lexicon.apply_offline_polish(
            out,
            user_hotwords=config.hotwords,
            word_replacements=config.word_replacements,
        )
        return out.strip()

    async def polish(
        self,
        raw_text: str,
        config: LiuyuConfig,
        profile: ProfileConfig,
    ) -> PolishResult:
        """执行完整清理流程：离线规整 -> 条件触发云端或本地大模型 -> 异常无感降级。"""
        t0 = time.perf_counter()
        offline_text = self.apply_offline_pipeline(raw_text, config)
        if not offline_text:
            return PolishResult(
                final_text="",
                raw_text=raw_text,
                offline_text="",
                used_llm=False,
                mode="skipped_short",
                provider_label="offline",
                elapsed_ms=0,
            )

        if not config.llm_enabled:
            return PolishResult(
                final_text=offline_text,
                raw_text=raw_text,
                offline_text=offline_text,
                used_llm=False,
                mode="llm_disabled",
                provider_label="离线直出",
                elapsed_ms=int((time.perf_counter() - t0) * 1000),
            )

        units = count_text_units(offline_text)
        if units < config.min_units_for_llm:
            return PolishResult(
                final_text=offline_text,
                raw_text=raw_text,
                offline_text=offline_text,
                used_llm=False,
                mode="skipped_short",
                provider_label="短句直出",
                elapsed_ms=int((time.perf_counter() - t0) * 1000),
                fallback_reason=f"short_input({units}<{config.min_units_for_llm})",
            )

        is_local_primary = config.llm_provider in ("ollama", "local_llama")
        primary_error = ""

        # 1. 尝试主选大模型（默认云端 API；未填云端密钥时直接跳过网络等待，做到零延迟离线！）
        can_call_primary = is_local_primary or bool(config.llm_api_key.strip())
        if can_call_primary:
            try:
                polished = await self._run_chunked_llm(
                    offline_text,
                    config=config,
                    profile=profile,
                    force_local=is_local_primary,
                )
                return PolishResult(
                    final_text=polished,
                    raw_text=raw_text,
                    offline_text=offline_text,
                    used_llm=True,
                    mode="local_llm" if is_local_primary else "cloud_llm",
                    provider_label=(
                        f"本地模型 · {config.local_llm_model}"
                        if is_local_primary
                        else f"云端模型 · {config.llm_model}"
                    ),
                    elapsed_ms=int((time.perf_counter() - t0) * 1000),
                )
            except Exception as exc:
                primary_error = str(exc)
                logger.warning("主大语言模型润色不可用，准备离线降级: %s", primary_error)
        else:
            primary_error = "未配置云端 API Key"

        # 2. 断网或云端异常时的离线二级兜底：若用户允许且主选为云端，快速探测本地大模型
        if not is_local_primary and config.offline_fallback_mode == "local_llm_then_raw":
            try:
                polished = await self._run_chunked_llm(
                    offline_text,
                    config=config,
                    profile=profile,
                    force_local=True,
                    timeout_override=min(2.8, config.llm_timeout_seconds),
                )
                return PolishResult(
                    final_text=polished,
                    raw_text=raw_text,
                    offline_text=offline_text,
                    used_llm=True,
                    mode="local_llm",
                    provider_label=f"离线本地模型 · {config.local_llm_model}",
                    elapsed_ms=int((time.perf_counter() - t0) * 1000),
                    fallback_reason=f"cloud_unavailable({primary_error})",
                )
            except Exception as local_exc:
                primary_error = f"{primary_error}; 本地模型未就绪({local_exc})"

        # 3. 最终兜底：立刻输出离线规整结果，保证任何断网场景下听写都畅通无阻
        return PolishResult(
            final_text=offline_text,
            raw_text=raw_text,
            offline_text=offline_text,
            used_llm=False,
            mode="offline_fallback",
            provider_label="离线直出",
            elapsed_ms=int((time.perf_counter() - t0) * 1000),
            fallback_reason=primary_error,
        )

    async def _run_chunked_llm(
        self,
        text: str,
        config: LiuyuConfig,
        profile: ProfileConfig,
        force_local: bool,
        timeout_override: float | None = None,
    ) -> str:
        chunks = split_text_for_chunking(text, config.chunk_units_limit)
        timeout_sec = timeout_override or config.llm_timeout_seconds
        out_chunks: list[str] = []

        for chunk in chunks:
            messages = build_polisher_messages(
                raw_text=chunk,
                system_prompt=profile.prompt,
                hotwords=config.hotwords,
                anti_domestication_strict=config.anti_domestication_strict,
            )
            if force_local:
                raw_reply = await self._call_openai_compatible(
                    base_url=config.local_llm_endpoint,
                    api_key="local-no-key",
                    model=config.local_llm_model,
                    messages=messages,
                    timeout_sec=timeout_sec,
                    is_local=True,
                )
            elif config.llm_provider == "gemini":
                raw_reply = await self._call_gemini(
                    api_key=config.llm_api_key,
                    model=config.llm_model,
                    messages=messages,
                    timeout_sec=timeout_sec,
                )
            elif config.llm_provider == "anthropic":
                raw_reply = await self._call_anthropic(
                    api_key=config.llm_api_key,
                    model=config.llm_model,
                    messages=messages,
                    timeout_sec=timeout_sec,
                )
            else:
                base_url = (
                    "https://api.deepseek.com/v1"
                    if config.llm_provider == "deepseek" and not config.llm_base_url.strip()
                    else config.llm_base_url
                )
                raw_reply = await self._call_openai_compatible(
                    base_url=base_url,
                    api_key=config.llm_api_key,
                    model=config.llm_model,
                    messages=messages,
                    timeout_sec=timeout_sec,
                    is_local=False,
                )

            cleaned = _clean_llm_wrapper(raw_reply)
            if config.enable_output_guard:
                ok, reason = _passes_output_guard(chunk, cleaned)
                if not ok:
                    logger.warning("输出护栏拦截异常润色结果 reason=%s，该段保留离线规整原文", reason)
                    cleaned = chunk
            # 二次经过离线词表保护大小写（确保模型不会把用户热词改坏）
            cleaned = self._lexicon.apply_offline_polish(
                cleaned,
                user_hotwords=config.hotwords,
                word_replacements=config.word_replacements,
            )
            out_chunks.append(cleaned)

        return "\n".join(out_chunks).strip()

    @staticmethod
    async def _call_openai_compatible(
        base_url: str,
        api_key: str,
        model: str,
        messages: list[dict[str, str]],
        timeout_sec: float,
        is_local: bool,
    ) -> str:
        url = base_url.rstrip("/")
        if not url.endswith("/chat/completions"):
            if not url.endswith("/v1"):
                url = url + "/v1"
            url = url + "/chat/completions"

        headers = {"Content-Type": "application/json"}
        if api_key and not is_local:
            headers["Authorization"] = f"Bearer {api_key.strip()}"

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": 0.1,
            "stream": False,
        }
        # 本地回路禁用代理，防止被系统代理劫持导致 localhost 连不通
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_sec, connect=1.5 if is_local else min(3.5, timeout_sec)),
            trust_env=not is_local,
        ) as client:
            resp = await client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
            return str(data["choices"][0]["message"]["content"])

    @staticmethod
    async def _call_gemini(
        api_key: str,
        model: str,
        messages: list[dict[str, str]],
        timeout_sec: float,
    ) -> str:
        system_text = messages[0]["content"]
        user_text = messages[1]["content"]
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        payload = {
            "system_instruction": {"parts": [{"text": system_text}]},
            "contents": [{"role": "user", "parts": [{"text": user_text}]}],
            "generationConfig": {"temperature": 0.1},
        }
        async with httpx.AsyncClient(timeout=timeout_sec) as client:
            resp = await client.post(url, params={"key": api_key.strip()}, json=payload)
            resp.raise_for_status()
            data = resp.json()
            parts = data["candidates"][0]["content"]["parts"]
            return "".join(str(p.get("text", "")) for p in parts)

    @staticmethod
    async def _call_anthropic(
        api_key: str,
        model: str,
        messages: list[dict[str, str]],
        timeout_sec: float,
    ) -> str:
        system_text = messages[0]["content"]
        user_text = messages[1]["content"]
        url = "https://api.anthropic.com/v1/messages"
        headers = {
            "x-api-key": api_key.strip(),
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        payload = {
            "model": model,
            "max_tokens": 1024,
            "temperature": 0.1,
            "system": system_text,
            "messages": [{"role": "user", "content": user_text}],
        }
        async with httpx.AsyncClient(timeout=timeout_sec) as client:
            resp = await client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
            blocks = data.get("content", [])
            return "".join(str(b.get("text", "")) for b in blocks if b.get("type") == "text")

    async def test_connection(self, config: LiuyuConfig, test_local: bool = False) -> dict[str, Any]:
        """供设置界面测试云端或本地大语言模型连通性与防归化效果。"""
        sample = "我们把版本升级到三点二，然后测试一下 three 个 API 接口和 github 连接。"
        test_cfg = config.model_copy(
            update={
                "llm_enabled": True,
                "min_units_for_llm": 1,
                "llm_provider": "ollama" if test_local else config.llm_provider,
            }
        )
        profile = test_cfg.get_profile("code")
        res = await self.polish(sample, test_cfg, profile)
        return {
            "ok": res.used_llm,
            "mode": res.mode,
            "provider_label": res.provider_label,
            "elapsed_ms": res.elapsed_ms,
            "sample_input": sample,
            "sample_output": res.final_text,
            "error": res.fallback_reason,
        }
