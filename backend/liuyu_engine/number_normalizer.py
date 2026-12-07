"""离线中文语境克制型数字规范器与中英混合精确计词器。

遵循自然中文阅读习惯，默认采用“克制模式”：
1. 必转阿拉伯数字：小数与多段版本号（x.x、x.x.x，如“三点一四”->“3.14”、“版本二点三点一”->“版本2.3.1”）、
   百分比（如“百分之九十五点五”->“95.5%”）、四位逐位年份（如“二零二六年”->“2026年”）以及
   紧跟西文单位符号的数值（如“六十 Hz”->“60 Hz”、“十六 GB”->“16 GB”）；
2. 保留自然汉字写法：常规中文量词（如“三个”“十五分钟”“八点半”“第二步”）、成语、星期与口语虚指默认不做强行改写；
3. 提供精确的中英混合词元计数，修复按空格分词导致中文整段被误判为 1 词的问题。
"""

from __future__ import annotations

import re

# 严格保护不转换的固定词组与常见虚指表达
_PROTECTED_PHRASES: tuple[str, ...] = (
    "一点点",
    "一点儿",
    "三点水",
    "一点半",
    "两点半",
    "三点半",
    "四点半",
    "五点半",
    "六点半",
    "七点半",
    "八点半",
    "九点半",
    "十点半",
    "十一点半",
    "十二点半",
    "百分之百",
    "百分百",
    "一心一意",
    "三言两语",
    "七上八下",
    "八九不离十",
    "十全十美",
    "星期一",
    "星期二",
    "星期三",
    "星期四",
    "星期五",
    "星期六",
    "星期日",
    "星期天",
)

_CN_DIGIT_MAP: dict[str, int] = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}

_CN_UNIT_MAP: dict[str, int] = {
    "十": 10,
    "百": 100,
    "千": 1000,
    "万": 10000,
    "亿": 100000000,
}

_CN_NUM_CHARS = "零〇一二两三四五六七八九十百千万亿"
_CN_PURE_DIGITS = "零〇一二三四五六七八九"

# 仅对紧跟规范西文单位符号的数值做转换（英文单位前按规范保留一个半角空格）
_LATIN_UNITS = (
    "GB|MB|KB|TB|PB|GHz|MHz|kHz|Hz|FPS|fps|ms|us|ns|dB|px|rem|em|mm|cm|km|kg|mAh|Wh|W|V|A"
)

_RE_CJK_CHAR = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_RE_LATIN_WORD = re.compile(r"[A-Za-z0-9]+(?:[._'/-][A-Za-z0-9]+)*")


def count_text_units(text: str) -> int:
    """精确计算中英混合文本的语义词元数量。

    每个汉字计为 1 个词元，每个连续英文单词或数字串计为 1 个词元。
    """
    if not text:
        return 0
    return len(_RE_CJK_CHAR.findall(text)) + len(_RE_LATIN_WORD.findall(text))


def chinese_to_int(cn: str) -> int | None:
    """将中文整数（如“十五”“两百五十”“二零二六”）解析为整数。"""
    if not cn:
        return None

    # 纯逐位数字（例如“二零二六”“零五”）
    if all(ch in _CN_PURE_DIGITS for ch in cn):
        return int("".join(str(_CN_DIGIT_MAP[ch]) for ch in cn))

    total = 0
    section = 0
    number = 0
    last_unit = 1
    seen_any = False

    for ch in cn:
        if ch in _CN_DIGIT_MAP:
            number = _CN_DIGIT_MAP[ch]
            seen_any = True
        elif ch in _CN_UNIT_MAP:
            unit = _CN_UNIT_MAP[ch]
            seen_any = True
            if unit >= 10000:
                section = (section + number) * unit
                total += section
                section = 0
                number = 0
                last_unit = unit
            else:
                if number == 0 and unit == 10 and section == 0 and total == 0:
                    number = 1
                section += number * unit
                number = 0
                last_unit = unit
        else:
            return None

    if not seen_any:
        return None

    # 处理省略末位单位的口语写法（如“三百五”= 350）
    if number > 0 and last_unit >= 100 and "零" not in cn[-2:] and "〇" not in cn[-2:]:
        number = number * (last_unit // 10)

    return total + section + number


def _parse_dotted_cn_number(cn: str) -> str | None:
    """将含一个或多个“点”的中文小数或版本号（如“三点一四”“二点三点一”）转为 x.x 格式。"""
    segments = cn.split("点")
    if len(segments) < 2:
        return None

    head = chinese_to_int(segments[0])
    if head is None:
        return None

    out_parts = [str(head)]
    for seg in segments[1:]:
        if not seg:
            return None
        # 小数位或版本次号支持逐位数字（如“一四”->“14”）或标准短整数（如“十二”->“12”）
        if all(ch in _CN_PURE_DIGITS for ch in seg):
            out_parts.append("".join(str(_CN_DIGIT_MAP[ch]) for ch in seg))
        else:
            val = chinese_to_int(seg)
            if val is None:
                return None
            out_parts.append(str(val))

    return ".".join(out_parts)


def normalize_chinese_numbers(text: str) -> str:
    """克制型数字规范器：重点把 x.x 小数与版本号、百分比、年份及西文单位数值规范为阿拉伯数字。"""
    if not text or not text.strip():
        return text

    placeholders: dict[str, str] = {}
    working = text
    for idx, phrase in enumerate(sorted(_PROTECTED_PHRASES, key=len, reverse=True)):
        if phrase in working:
            token = f"\uE000P{idx}\uE001"
            placeholders[token] = phrase
            working = working.replace(phrase, token)

    # 1. 百分比（含小数百分比，如“百分之九十五点五”->“95.5%”、“百分之五十”->“50%”）
    def _rep_percent(match: re.Match[str]) -> str:
        body = match.group(1)
        parsed = _parse_dotted_cn_number(body) if "点" in body else (
            str(v) if (v := chinese_to_int(body)) is not None else None
        )
        return f"{parsed}%" if parsed is not None else match.group(0)

    working = re.sub(
        rf"百分之([{_CN_NUM_CHARS}]+(?:点[{_CN_PURE_DIGITS}]+)?)",
        _rep_percent,
        working,
    )

    # 2. 明确四位逐位年份（如“二零二六年”->“2026年”）
    def _rep_year(match: re.Match[str]) -> str:
        digits = "".join(str(_CN_DIGIT_MAP[ch]) for ch in match.group(1))
        return f"{digits}年"

    working = re.sub(rf"([{_CN_PURE_DIGITS}]{{4}})年", _rep_year, working)

    # 3. 明确多段版本号或小数（x.x / x.x.x，如“三点一四”“一点五倍”“v二点三点一”“版本三点零”）
    # 排除“八点钟”“八点分”“八点整”“八点一刻”这类时刻表达，避免把几点钟误改
    def _rep_dotted(match: re.Match[str]) -> str:
        parsed = _parse_dotted_cn_number(match.group(1))
        return parsed if parsed is not None else match.group(0)

    working = re.sub(
        rf"(?<![\uE000\uE001{_CN_NUM_CHARS}])"
        rf"([{_CN_NUM_CHARS}]{{1,5}}(?:点[{_CN_NUM_CHARS}]{{1,4}})+)"
        rf"(?!钟|半|分|整|刻|多|差|来|钟头)",
        _rep_dotted,
        working,
    )

    # 4. 紧跟西文单位符号的数值（如“六十 Hz”->“60 Hz”、“十六GB”->“16 GB”）
    def _rep_latin_unit(match: re.Match[str]) -> str:
        val = chinese_to_int(match.group(1))
        unit = match.group(2)
        if val is None:
            return match.group(0)
        return f"{val} {unit}"

    working = re.sub(
        rf"(?<![\uE000\uE001{_CN_NUM_CHARS}])([{_CN_NUM_CHARS}]{{1,6}})\s*({_LATIN_UNITS})(?![A-Za-z0-9])",
        _rep_latin_unit,
        working,
    )

    for token, phrase in placeholders.items():
        working = working.replace(token, phrase)

    return working
