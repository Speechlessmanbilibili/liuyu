"""流语后端核心逻辑单元测试：覆盖克制型数字规范、中英计词、精选词库、离线兜底与安全护栏。"""

from __future__ import annotations

import numpy as np
import pytest

from liuyu_engine.config import LiuyuConfig
from liuyu_engine.hotkeys import KEY_NAME_TO_VK, parse_shortcut
from liuyu_engine.lexicon import LexiconManager, parse_remote_lexicon_text
from liuyu_engine.llm_polisher import LLMPolisher, _passes_output_guard, split_text_for_chunking
from liuyu_engine.number_normalizer import count_text_units, normalize_chinese_numbers
from liuyu_engine.stt_engine import split_audio_at_silence


def test_number_normalizer_restrained_mode() -> None:
    """验证克制型数字规范：必转 x.x、多段版本号、百分比、年份与西文单位数值，不误伤日常汉语量词。"""
    # 必转：小数与多段版本号
    assert normalize_chinese_numbers("圆周率大约是三点一四") == "圆周率大约是3.14"
    assert normalize_chinese_numbers("我们升级到版本二点三点一") == "我们升级到版本2.3.1"
    assert normalize_chinese_numbers("速度提升了一点五倍") == "速度提升了1.5倍"
    assert normalize_chinese_numbers("这是v三点零版本") == "这是v3.0版本"

    # 必转：百分比、四位年份与西文单位
    assert normalize_chinese_numbers("好评率达到百分之九十五点五") == "好评率达到95.5%"
    assert normalize_chinese_numbers("二零二六年发布了新架构") == "2026年发布了新架构"
    assert normalize_chinese_numbers("显存十六GB，刷新率六十Hz") == "显存16 GB，刷新率60 Hz"

    # 保留自然中文：普通日常量词、口语时刻、序数与成语绝不硬改
    assert normalize_chinese_numbers("我有三个方案，十五分钟后开会") == "我有三个方案，十五分钟后开会"
    assert normalize_chinese_numbers("明早八点半进行第二步测试") == "明早八点半进行第二步测试"
    assert normalize_chinese_numbers("星期三大家一心一意，三言两语说清楚") == "星期三大家一心一意，三言两语说清楚"
    assert normalize_chinese_numbers("请再等一点点时间") == "请再等一点点时间"


def test_cjk_latin_unit_counting() -> None:
    """验证中英混合计词器不会把纯中文长句误算为 1 词。"""
    assert count_text_units("这是一段中文测试文本") == 10
    assert count_text_units("升级到 v2.3.1 使用 FastAPI") == 7
    assert count_text_units("three") == 1


def test_selective_lexicon_filtering_and_offline_polish(tmp_path) -> None:
    """验证精选词库自动过滤普通基础英文词，仅保留高价值专有名词并完成离线大小写纠偏。"""
    sample_rime = """\
---
name: en_ext
version: "2026-12"
...
# 注释行
apple\tapple
hello\thello
three\tthree
GitHub\tgithub
FastAPI\tfastapi
DeepSeek\tdeepseek
TypeScript\ttypescript
Next.js\tnextjs
CUDA\tcuda
B站\tbzhan
"""
    selected, raw_count = parse_remote_lexicon_text(sample_rime, fmt="rime_yaml", selective=True)
    assert raw_count == 10
    assert "apple" not in selected
    assert "hello" not in selected
    assert "three" not in selected
    assert "GitHub" in selected
    assert "FastAPI" in selected
    assert "DeepSeek" in selected
    assert "Next.js" in selected
    assert "CUDA" in selected
    assert "B站" in selected

    mgr = LexiconManager(cache_path=tmp_path / "lex.json")
    out = mgr.apply_offline_polish(
        "我们在 github 上用 fastapi 和 deepseek 跑 cuda 推理，参数是 three。",
        user_hotwords=["three", "Tauri"],
    )
    assert "GitHub" in out
    assert "FastAPI" in out
    assert "DeepSeek" in out
    assert "CUDA" in out
    assert "three" in out


@pytest.mark.asyncio
async def test_offline_fallback_without_network_or_api_key(tmp_path) -> None:
    """验证断网且未配置任何 API Key 与本地大模型时，仍可毫秒级无感输出离线规整结果。"""
    mgr = LexiconManager(cache_path=tmp_path / "lex.json")
    polisher = LLMPolisher(mgr)
    cfg = LiuyuConfig(
        llm_enabled=True,
        llm_provider="openai_compatible",
        llm_api_key="",
        offline_fallback_mode="raw_only",
        min_units_for_llm=4,
    )
    profile = cfg.get_profile("code")

    res = await polisher.polish(
        "把 github 上的 fastapi 项目升级到版本二点三，保留 three 和十六GB显存配置。",
        cfg,
        profile,
    )
    assert res.used_llm is False
    assert res.mode == "offline_fallback"
    assert "GitHub" in res.final_text
    assert "FastAPI" in res.final_text
    assert "2.3" in res.final_text
    assert "three" in res.final_text
    assert "16 GB" in res.final_text


def test_output_guard_blocks_prompt_injection_and_bloat() -> None:
    """验证防提示词注入输出护栏拦截越权回答或异常暴增输出。"""
    ok, _ = _passes_output_guard("帮我看看这段代码怎么优化", "帮我看看这段代码怎么优化。")
    assert ok is True

    ok_reply, reason = _passes_output_guard(
        "帮我看看这段代码怎么优化",
        "好的，以下是为您整理的五条代码优化建议：第一条是使用缓存……",
    )
    assert ok_reply is False
    assert "assistant_reply" in reason or "bloated" in reason


def test_chunk_splitting_and_shortcuts_and_silence_split() -> None:
    """验证长中文分段、快捷键解析与长音频静音切分。"""
    long_text = "这是第一句测试内容。" * 40
    chunks = split_text_for_chunking(long_text, max_units=100)
    assert len(chunks) >= 3
    assert "".join(chunks) == long_text

    mods, vk = parse_shortcut("right_shift")
    assert mods == set() and vk == KEY_NAME_TO_VK["right_shift"]

    mods2, vk2 = parse_shortcut("ctrl+alt+shift+v")
    assert mods2 == {"ctrl", "alt", "shift"} and vk2 == KEY_NAME_TO_VK["v"]

    # 30 秒音频中段制造静音谷，验证在静音附近切分为 2 段
    audio = np.ones(16000 * 30, dtype=np.float32) * 0.2
    audio[16000 * 19 : 16000 * 21] = 0.0
    segs = split_audio_at_silence(audio, sample_rate=16000, max_chunk_sec=24.0)
    assert len(segs) == 2
    assert sum(len(s) for s in segs) == len(audio)
