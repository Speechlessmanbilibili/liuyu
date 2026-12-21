//! 离线中文克制型数字规范器、中英混合词元计数与精选专有名词大小写词库。
//!
//! 完整延续三轮复验打磨出的零误伤边界：
//! - 必转：明确带“分”字的“几点几分”时刻（如“八点二十五分”→“8:25”、“八点零五分”→“8:05”）、
//!   公历组合日期（年月日/号、年月、月日/号，如“二零二六年十二月二十一日”→“2026年12月21日”、“十月一日”→“10月1日”）与四位逐位年份、
//!   小数（含带空格或无空格接西文单位，兼防两位前导零时间口语误变小数）、多段版本号、百分比、西文单位数值与最纯粹的 3 类中文科技单位（赫兹系、毫秒微秒纳秒、毫安时与瓦时）；
//! - 严密保护：“八点半”“八点一刻”“九点整”“评分八点五分”“三点五分钟”“第一点一定要注意”
//!   “明天九点一起开会”“一点一点来”“下午三点一个会议”“五A景区”“三A大作”等高频日常表达；
//! - 离线大小写词库：保护 GitHub、TypeScript、FastAPI、Qwen3、Codex、CoT、GPUI 等专有名词与热词。

use std::collections::HashMap;

use once_cell::sync::Lazy;
use regex::{Captures, Regex};

const PROTECTED_PHRASES: &[&str] = &[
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
];

const CN_NUM_CHARS: &str = "零〇一二两三四五六七八九十百千万亿";
const CN_PURE_DIGITS: &str = "零〇一二三四五六七八九";
const LATIN_UNITS: &str =
    "GB|MB|KB|TB|PB|GHz|MHz|kHz|Hz|FPS|fps|ms|us|ns|dB|px|rem|em|mm|cm|km|kg|mAh|Wh|W|V|A";

const DOTTED_FORBIDDEN_NEXT: &str =
    "零〇一二两三四五六七八九十百千万亿钟半分整刻多差来钟头定起个下次点直样切边面些种件条项就才再要会能去看说做先都也还不没";
const TIME_FORBIDDEN_PREV: &str = "第这那哪每差涨降升加减超多少重高低约共满评打考得拿扣";
/// 仅排除“分”作计量单位词素的紧跟字（分钟、分钱、分之、分贝、分米、分数、分率、分量），不误拦“14点30分开会”等正常动词
const TIME_FORBIDDEN_NEXT: &str = "钟钱之贝米数率量";
/// 专防“有一点十分重要”“以上三点十分清晰”等副词“十分”被误判为时刻“X:10”的前后语境表（不含单字“上/下/中”，免误拦“早上/晚上/等下”）
const SHIFEN_ADVERB_PREV: &str = "有另某几该此";
const SHIFEN_ADVERB_NEXT: &str =
    "重关明清奇好难满喜感简困复离强高大小多深痛紧稳准快慢美棒糟惨烦累巧像珍宝丰充完顺舒";
const SINGLE_LETTER_UNIT_BAD_NEXT: &str = "级景大游画评类版股轮栋座区馆厅字型组段班排";

/// 最纯粹的 3 类多字无歧义中文科技单位正则（频率、微尺度耗时、电池容量，按长词优先排列）
const CN_TECH_UNITS_PATTERN: &str =
    "千兆赫兹|千兆赫|吉赫兹|吉赫|兆赫兹|兆赫|千赫兹|千赫|赫兹|毫秒|微秒|纳秒|毫安时|瓦时";

static RE_CN_TECH_UNIT: Lazy<Regex> = Lazy::new(|| {
    Regex::new(&format!(
        r"(?:(\d+(?:\.\d+)?)|([{CN_NUM_CHARS}]{{1,5}}点[{CN_PURE_DIGITS}]{{1,4}})|([{CN_NUM_CHARS}]{{1,6}}?))[ \t]*({CN_TECH_UNITS_PATTERN})"
    ))
    .unwrap()
});

static RE_EXACT_TIME: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r"(二十三|二十二|二十一|二十|十九|十八|十七|十六|十五|十四|十三|十二|十一|十|零|〇|一|二|两|三|四|五|六|七|八|九|2[0-3]|1\d|0?\d)点([二三四五]十[一二三四五六七八九]?|十[一二三四五六七八九]?|零[一二三四五六七八九]|〇[一二三四五六七八九]|[0-5]\d)分",
    )
    .unwrap()
});

static RE_CJK: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"[\u{3400}-\u{4dbf}\u{4e00}-\u{9fff}\u{f900}-\u{faff}]").unwrap());
static RE_LATIN_WORD: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"[A-Za-z0-9]+(?:[._'/-][A-Za-z0-9]+)*").unwrap());
static RE_PERCENT: Lazy<Regex> = Lazy::new(|| {
    Regex::new(&format!(
        "百分之([{CN_NUM_CHARS}]+(?:点[{CN_PURE_DIGITS}]+)?)"
    ))
    .unwrap()
});
static RE_CALENDAR_YMD: Lazy<Regex> = Lazy::new(|| {
    Regex::new(&format!(
        r"([{CN_PURE_DIGITS}]{{4}}|\d{{4}})年(十二|十一|十|一|二|三|四|五|六|七|八|九|1[0-2]|0?[1-9])月(三十一|三十|二十[一二三四五六七八九]?|十[一二三四五六七八九]?|[一二三四五六七八九]|3[01]|[12]\d|0?[1-9])([日号])"
    ))
    .unwrap()
});
static RE_CALENDAR_YM: Lazy<Regex> = Lazy::new(|| {
    Regex::new(&format!(
        r"([{CN_PURE_DIGITS}]{{4}}|\d{{4}})年(十二|十一|十|一|二|三|四|五|六|七|八|九|1[0-2]|0?[1-9])月"
    ))
    .unwrap()
});
static RE_CALENDAR_MD: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r"(十二|十一|十|一|二|三|四|五|六|七|八|九|1[0-2]|0?[1-9])月(三十一|三十|二十[一二三四五六七八九]?|十[一二三四五六七八九]?|[一二三四五六七八九]|3[01]|[12]\d|0?[1-9])([日号])",
    )
    .unwrap()
});
static RE_YEAR: Lazy<Regex> =
    Lazy::new(|| Regex::new(&format!("([{CN_PURE_DIGITS}]{{4}})年")).unwrap());
static RE_MULTI_DOT: Lazy<Regex> = Lazy::new(|| {
    Regex::new(&format!(
        "([{CN_NUM_CHARS}]{{1,5}}(?:点[{CN_NUM_CHARS}]{{1,4}}){{2,}})"
    ))
    .unwrap()
});
static RE_SINGLE_DOT: Lazy<Regex> = Lazy::new(|| {
    Regex::new(&format!(
        "([{CN_NUM_CHARS}]{{1,5}})点([{CN_PURE_DIGITS}]{{1,4}})"
    ))
    .unwrap()
});
static RE_SINGLE_DOT_PREV_HINT: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"(?:版本|[vV]|约|大概|大约|是|为|达|到|涨|降|升|提|加|减|乘|除|了|成|至|占|超|破|近|剩|差|重|长|宽|高|厚|距)$").unwrap()
});
/// 专用于两位前导零小数（如“一点零五”“二十三点零一”）的前置数值提示：排除“是/为/了/到”等泛动词及“约/大概/大约/近”等概数词，防“现在大概八点零五”“现在是二十三点零一”误变为小数
static RE_ZERO_DECIMAL_PREV_HINT: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"(?:版本|[vV]|达|涨|降|升|提|加|减|乘|除|占|超|破|剩|差|重|长|宽|高|厚|距|率|值|延迟|耗时|等于)$").unwrap()
});
static RE_SINGLE_DOT_NEXT_HINT: Lazy<Regex> = Lazy::new(|| {
    Regex::new(&format!(
        r"^(?:倍|元|块|毛|角|分钱|米|厘米|毫米|公里|千米|千克|公斤|克|斤|吨|升|毫升|毫秒|微秒|纳秒|秒|小时|年|天|度|摄氏度|折|万|亿|千|百|版本|欧姆|伏特|安培|瓦特|分贝|{CN_TECH_UNITS_PATTERN}|%|[ \t]*(?:{LATIN_UNITS})(?:[^A-Za-z0-9]|$))"
    ))
    .unwrap()
});
static RE_LEADING_LATIN_UNIT: Lazy<Regex> =
    Lazy::new(|| Regex::new(&format!(r"^({LATIN_UNITS})(?:[^A-Za-z0-9]|$)")).unwrap());
static RE_LATIN_UNIT_NUM: Lazy<Regex> = Lazy::new(|| {
    Regex::new(&format!(
        r"([{CN_NUM_CHARS}]{{1,6}})[ \t]*({LATIN_UNITS})"
    ))
    .unwrap()
});
static RE_ASCII_TOKEN: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"[A-Za-z][A-Za-z0-9._+-]*").unwrap());

/// 内置高价值科技与软件专有名词离线大小写纠偏表
static BUILTIN_CASE_TERMS: Lazy<HashMap<String, &'static str>> = Lazy::new(|| {
    let terms = [
        "GitHub",
        "GitLab",
        "FastAPI",
        "TypeScript",
        "JavaScript",
        "Next.js",
        "Node.js",
        "React",
        "Vue",
        "Rust",
        "Cargo",
        "GPUI",
        "Tauri",
        "Python",
        "PyTorch",
        "ONNX",
        "CUDA",
        "cuDNN",
        "TensorRT",
        "OpenAI",
        "ChatGPT",
        "Claude",
        "Gemini",
        "DeepSeek",
        "Codex",
        "CoT",
        "Antigravity",
        "Cursor",
        "Windsurf",
        "Copilot",
        "Qwen",
        "Qwen3",
        "Whisper",
        "Ollama",
        "WebSocket",
        "HTTP",
        "HTTPS",
        "JSON",
        "TOML",
        "SQLite",
        "PostgreSQL",
        "Redis",
        "Docker",
        "Linux",
        "Windows",
        "macOS",
        "iPhone",
        "iPad",
        "AirPods",
        "NVIDIA",
        "RTX",
        "CPU",
        "GPU",
        "API",
        "CLI",
        "SDK",
        "UI",
        "UX",
        "LLM",
        "RAG",
        "MCP",
        "VSCode",
        "PowerShell",
        "Markdown",
    ];
    let mut map = HashMap::with_capacity(terms.len());
    for t in terms {
        map.insert(t.to_ascii_lowercase(), t);
    }
    map
});

fn cn_digit(c: char) -> Option<i64> {
    match c {
        '零' | '〇' => Some(0),
        '一' => Some(1),
        '二' | '两' => Some(2),
        '三' => Some(3),
        '四' => Some(4),
        '五' => Some(5),
        '六' => Some(6),
        '七' => Some(7),
        '八' => Some(8),
        '九' => Some(9),
        _ => None,
    }
}

fn cn_unit(c: char) -> Option<i64> {
    match c {
        '十' => Some(10),
        '百' => Some(100),
        '千' => Some(1000),
        '万' => Some(10_000),
        '亿' => Some(100_000_000),
        _ => None,
    }
}

pub fn count_text_units(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }
    RE_CJK.find_iter(text).count() + RE_LATIN_WORD.find_iter(text).count()
}

/// 严格中文整数解析器：拒绝孤立单位（百、千、万）、连写约数（一两、三四、两三百、七八十）与重复位权，绝不静默吞字或误算为 0
pub fn chinese_to_int(cn: &str) -> Option<i64> {
    if cn.is_empty() {
        return None;
    }
    let mut chars_iter = cn.chars();
    if let (Some(first), None) = (chars_iter.next(), chars_iter.next()) {
        // 单字仅允许明确的 0～9 或省略“一”的“十”；拒绝孤立“百、千、万、亿”
        return match first {
            '十' => Some(10),
            _ => cn_digit(first),
        };
    }

    let mut total: i64 = 0;
    let mut section: i64 = 0;
    let mut pending_digit: Option<i64> = None;
    let mut has_zero_gap = false;
    let mut last_unit: i64 = 1;
    let mut section_last_unit: i64 = 10_000;
    let mut seen_yi = false;
    let mut has_wan_in_yi = false;
    let mut seen_any = false;

    for ch in cn.chars() {
        if let Some(d) = cn_digit(ch) {
            if d == 0 {
                // 拒绝开头悬空零、重复零、紧跟数字后的逐位连写零以及“十”位后接零（如“二十零五”“十零五”）
                if !seen_any || has_zero_gap || pending_digit.is_some() || section_last_unit == 10 {
                    return None;
                }
                has_zero_gap = true;
            } else {
                // 连续两个非零数字必为口语约数或非法写法（如“一两”“三四”“两三百”“七八十”），严格拒收
                if pending_digit.is_some() {
                    return None;
                }
                pending_digit = Some(d);
            }
            seen_any = true;
        } else if let Some(u) = cn_unit(ch) {
            if u >= 10_000 {
                // 拒绝悬空零直接接大单位（如“一百零万”“一千零万”）
                if has_zero_gap && pending_digit.is_none() {
                    return None;
                }
                let raw_d = pending_digit.take().unwrap_or(0);
                let mut tail_d = raw_d;
                if tail_d > 0
                    && section_last_unit >= 100
                    && section_last_unit < 10_000
                    && !has_zero_gap
                {
                    tail_d = tail_d.checked_mul(section_last_unit / 10)?;
                }
                let cur_sec = section.checked_add(tail_d)?;

                if u == 10_000 {
                    // 同一亿级内严禁重复出现“万”（拒绝“一万两万”“十万二十万”“一万万”及孤立“万”）
                    if has_wan_in_yi || cur_sec == 0 {
                        return None;
                    }
                    total = total.checked_add(cur_sec.checked_mul(u)?)?;
                    has_wan_in_yi = true;
                } else {
                    // 严禁重复出现“亿”（拒绝“一亿两亿”“一亿亿”）
                    if seen_yi {
                        return None;
                    }
                    if cur_sec == 0 {
                        // “一万亿”“十二万亿”等由万节整体进位至亿
                        if total > 0 && has_wan_in_yi {
                            total = total.checked_mul(u)?;
                        } else {
                            return None;
                        }
                    } else if has_wan_in_yi {
                        // “一万五千亿”与“一万五亿”先将万级整体合并再乘亿（“一万零五亿”按 10005 亿精确计算）
                        let merged_sub = if section == 0 && raw_d > 0 && !has_zero_gap {
                            raw_d.checked_mul(1000)?
                        } else {
                            cur_sec
                        };
                        total = total.checked_add(merged_sub)?.checked_mul(u)?;
                    } else {
                        total = cur_sec.checked_mul(u)?;
                    }
                    seen_yi = true;
                    has_wan_in_yi = false;
                }
                section = 0;
                section_last_unit = 10_000;
                has_zero_gap = false;
                last_unit = u;
            } else {
                // 同一万节内小单位必须严格递减（千 -> 百 -> 十），拒绝“二十十”“五百千”
                if u >= section_last_unit {
                    return None;
                }
                let digit = if u == 10 {
                    if let Some(d) = pending_digit.take() {
                        d
                    } else if (total == 0 && section == 0 && !has_zero_gap)
                        || (has_zero_gap && section_last_unit > 10)
                    {
                        // 仅允许开头“十六”或零后“一千零十五”省略“一”；拒绝“一万十”等
                        1
                    } else {
                        return None;
                    }
                } else {
                    // “百”和“千”前必须有明确非零数字，彻底拒绝孤立“百、千”与“一万千”
                    pending_digit.take()?
                };
                let term = digit.checked_mul(u)?;
                section = section.checked_add(term)?;
                has_zero_gap = false;
                section_last_unit = u;
                last_unit = u;
            }
            seen_any = true;
        } else {
            return None;
        }
    }

    if !seen_any || (has_zero_gap && pending_digit.is_none()) {
        return None;
    }

    let mut tail = pending_digit.unwrap_or(0);
    if tail > 0 && last_unit >= 100 && !has_zero_gap {
        tail = tail.checked_mul(last_unit / 10)?;
    }
    total.checked_add(section)?.checked_add(tail)
}

fn parse_dotted_cn_number(cn: &str) -> Option<String> {
    let segs: Vec<&str> = cn.split('点').collect();
    if segs.len() < 2 {
        return None;
    }
    let head = chinese_to_int(segs[0])?;
    let mut out = vec![head.to_string()];
    for seg in &segs[1..] {
        if seg.is_empty() {
            return None;
        }
        if seg.chars().all(|c| CN_PURE_DIGITS.contains(c)) {
            let digits: String = seg
                .chars()
                .filter_map(|c| cn_digit(c).map(|d| char::from_digit(d as u32, 10).unwrap()))
                .collect();
            out.push(digits);
        } else {
            out.push(chinese_to_int(seg)?.to_string());
        }
    }
    Some(out.join("."))
}

fn prev_char(s: &str, byte_idx: usize) -> Option<char> {
    s[..byte_idx].chars().next_back()
}

fn next_char(s: &str, byte_idx: usize) -> Option<char> {
    s[byte_idx..].chars().next()
}

fn is_forbidden_prefix(c: Option<char>) -> bool {
    matches!(c, Some('\u{E000}') | Some('\u{E001}'))
        || c.is_some_and(|ch| CN_NUM_CHARS.contains(ch))
}

/// 精准判定前导字是否构成序数或概数前缀（拦截“第/几”及“数十/数十点五”，绝不误伤“屏幕帧数二百四十赫兹”“常数三点一四”“总内存数十六GB”）
fn is_approx_prefix_for_cn(pc: Option<char>, cn_num: &str) -> bool {
    match pc {
        Some('第' | '几') => true,
        Some('数') => {
            let mut chars = cn_num.chars();
            matches!(chars.next(), Some('十'))
                && !chars
                    .next()
                    .is_some_and(|c| "一二两三四五六七八九".contains(c))
        }
        _ => false,
    }
}

fn map_cn_tech_unit(unit: &str) -> Option<&'static str> {
    match unit {
        "千兆赫兹" | "千兆赫" | "吉赫兹" | "吉赫" => Some("GHz"),
        "兆赫兹" | "兆赫" => Some("MHz"),
        "千赫兹" | "千赫" => Some("kHz"),
        "赫兹" => Some("Hz"),
        "毫秒" => Some("ms"),
        "微秒" => Some("μs"),
        "纳秒" => Some("ns"),
        "毫安时" => Some("mAh"),
        "瓦时" => Some("Wh"),
        _ => None,
    }
}

/// 当出现“一万五千赫兹”这类“万/亿+千赫”时，将“千”归还给数字部分并退回 Hz（输出 15000 Hz 而非 15000 kHz）
fn split_wan_qian_base_unit(unit: &str) -> Option<&'static str> {
    match unit {
        "千赫兹" | "千赫" => Some("Hz"),
        _ => None,
    }
}

fn parse_calendar_year(raw: &str) -> Option<String> {
    if raw.len() == 4 && raw.bytes().all(|b| b.is_ascii_digit()) {
        return Some(raw.to_string());
    }
    let digits: String = raw
        .chars()
        .filter_map(|c| cn_digit(c).map(|d| char::from_digit(d as u32, 10).unwrap()))
        .collect();
    (digits.len() == 4).then_some(digits)
}

fn parse_calendar_month(raw: &str) -> Option<u32> {
    if raw.bytes().all(|b| b.is_ascii_digit()) {
        let v = raw.parse::<u32>().ok()?;
        return (1..=12).contains(&v).then_some(v);
    }
    let v = chinese_to_int(raw)?;
    (1..=12).contains(&v).then_some(v as u32)
}

fn parse_calendar_day(raw: &str) -> Option<u32> {
    if raw.bytes().all(|b| b.is_ascii_digit()) {
        let v = raw.parse::<u32>().ok()?;
        return (1..=31).contains(&v).then_some(v);
    }
    let v = chinese_to_int(raw)?;
    (1..=31).contains(&v).then_some(v as u32)
}

/// 判定候选公历日期（含直接紧邻或经由“四位年份 + 年”承接的月日）前方是否带有“农历/阴历/旧历”前缀
fn has_lunar_date_prefix(s: &str, start: usize) -> bool {
    let prefix = &s[..start];
    if prefix.ends_with("农历") || prefix.ends_with("阴历") || prefix.ends_with("旧历") {
        return true;
    }
    if let Some(before_year) = prefix.strip_suffix('年') {
        let trimmed_digits = before_year
            .trim_end_matches(|c: char| c.is_ascii_digit() || CN_PURE_DIGITS.contains(c));
        let year_char_count = before_year[trimmed_digits.len()..].chars().count();
        if year_char_count == 4
            && (trimmed_digits.ends_with("农历")
                || trimmed_digits.ends_with("阴历")
                || trimmed_digits.ends_with("旧历"))
        {
            return true;
        }
    }
    false
}

fn parse_time_hour(raw: &str) -> Option<u32> {
    if raw.chars().all(|c| c.is_ascii_digit()) {
        let v = raw.parse::<u32>().ok()?;
        return (v <= 23).then_some(v);
    }
    let v = chinese_to_int(raw)?;
    (0..=23).contains(&v).then_some(v as u32)
}

fn parse_time_minute(raw: &str) -> Option<u32> {
    if raw.chars().all(|c| c.is_ascii_digit()) {
        if raw.len() != 2 {
            return None;
        }
        let v = raw.parse::<u32>().ok()?;
        return (v <= 59).then_some(v);
    }
    let trimmed = raw.strip_prefix('零').or_else(|| raw.strip_prefix('〇'));
    let v = if let Some(rest) = trimmed {
        chinese_to_int(rest)?
    } else {
        chinese_to_int(raw)?
    };
    (0..=59).contains(&v).then_some(v as u32)
}

/// 校验中文全角方括号内的候选语调或发声动作标签（1～12 个汉字，允许“·”“、”，不含空白、ASCII 或标点）
pub fn is_valid_bracket_voice_label(raw_label: &str) -> bool {
    let trimmed = raw_label.trim();
    if trimmed.contains('【')
        || trimmed.contains('】')
        || trimmed.contains('<')
        || trimmed.contains('>')
        || trimmed.contains('\n')
        || trimmed.contains('\r')
    {
        return false;
    }
    let char_len = trimmed.chars().count();
    if !(1..=12).contains(&char_len) {
        return false;
    }
    let mut has_cjk = false;
    for ch in trimmed.chars() {
        if matches!(ch as u32, 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF) {
            has_cjk = true;
        } else if matches!(ch, '·' | '、') {
            continue;
        } else {
            return false;
        }
    }
    has_cjk
}

/// LaTeX 合法文本模式命令前缀（供行内公式保护区与 Unicode 数学符规整共享单源，避免逻辑漂移）
pub const LATEX_TEXT_CMDS: &[&str] = &[
    "\\text{",
    "\\textrm{",
    "\\textsf{",
    "\\texttt{",
    "\\mathrm{",
    "\\operatorname{",
    "\\mathbf{",
    "\\textbf{",
    "\\textit{",
    "\\mbox{",
];

/// 判断字节偏移 `pos` 是否被奇数个紧邻前导反斜杠转义
pub fn is_escaped_byte(bytes: &[u8], pos: usize) -> bool {
    let mut backslashes = 0usize;
    let mut i = pos;
    while i > 0 && bytes[i - 1] == b'\\' {
        backslashes += 1;
        i -= 1;
    }
    backslashes % 2 == 1
}

/// 校验行内 `$...$` 内容是否符合单行数学公式特征（拦掉全部控制字符与跨中文句子的双美元价格误判，
/// 同时允许 `\text{...}` 等合法文本命令内的简短汉字并严格要求其花括号成对闭合）
fn is_valid_inline_latex_inner(inner: &str) -> bool {
    if inner.is_empty()
        || inner.contains('【')
        || inner.contains('】')
        || inner.chars().any(|c| c.is_control())
    {
        return false;
    }

    let bytes = inner.as_bytes();
    let mut i = 0usize;
    let mut text_brace_depth = 0usize;
    while i < bytes.len() {
        if text_brace_depth == 0 && bytes[i] == b'\\' && !is_escaped_byte(bytes, i) {
            let rest = &inner[i..];
            if let Some(cmd) = LATEX_TEXT_CMDS.iter().find(|&&c| rest.starts_with(c)) {
                text_brace_depth = 1;
                i += cmd.len();
                continue;
            }
        }
        let ch = inner[i..].chars().next().unwrap();
        if text_brace_depth > 0 {
            if ch == '{' && !is_escaped_byte(bytes, i) {
                text_brace_depth += 1;
            } else if ch == '}' && !is_escaped_byte(bytes, i) {
                text_brace_depth -= 1;
            } else if matches!(ch, '。' | '！' | '？') {
                return false;
            }
        } else {
            let is_cjk = matches!(ch as u32, 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF);
            let is_cn_sentence_punct = matches!(
                ch,
                '。' | '！' | '？' | '，' | '；' | '、' | '：' | '“' | '”' | '‘' | '’' | '（' | '）' | '《' | '》' | '「' | '」'
            );
            if is_cjk || is_cn_sentence_punct {
                return false;
            }
        }
        i += ch.len_utf8();
    }
    text_brace_depth == 0
}

/// 检查文本中是否包含至少一段合法的单行行内 LaTeX 公式（`$...$`）
pub fn contains_inline_latex(text: &str) -> bool {
    if !text.contains('$') {
        return false;
    }
    let mut pos = 0usize;
    while let Some(rel) = text[pos..].find('$') {
        let abs = pos + rel;
        if find_inline_latex_end(text, abs).is_some() {
            return true;
        }
        pos = abs + 1;
    }
    false
}

/// 若 `dollar_pos` 指向单行行内 LaTeX 公式（`$...$`）的起始 `$`，返回闭 `$` 之后的字节偏移；
/// 严格遵循行内数学边界规则（排除双美元 `$$`、首尾贴空格、闭 `$` 后紧跟数字的美元价格如 `$5 到 $10` 以及跨行或跨中文短语）
pub fn find_inline_latex_end(text: &str, dollar_pos: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    if dollar_pos >= bytes.len() || bytes[dollar_pos] != b'$' {
        return None;
    }
    if is_escaped_byte(bytes, dollar_pos) {
        return None;
    }
    if dollar_pos > 0 && bytes[dollar_pos - 1] == b'$' {
        return None;
    }
    if dollar_pos + 1 >= bytes.len() {
        return None;
    }
    if matches!(bytes[dollar_pos + 1], b'$' | b' ' | b'\t' | b'\n' | b'\r') {
        return None;
    }

    let mut i = dollar_pos + 1;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\n' || b == b'\r' {
            return None;
        }
        if b == b'$' && !is_escaped_byte(bytes, i) {
            if i + 1 < bytes.len() && bytes[i + 1] == b'$' {
                return None;
            }
            if matches!(bytes[i - 1], b' ' | b'\t') {
                return None;
            }
            if i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit() {
                return None;
            }
            let inner = &text[dollar_pos + 1..i];
            return is_valid_inline_latex_inner(inner).then_some(i + 1);
        }
        i += 1;
    }
    None
}

/// 在紧随 `<` 之后的同一行切片中查找配对闭合 `>`，返回 `(匹配 `>` 的字节偏移, 内部是否包含嵌套 `<`)`；
/// 扫描时自动整块跳过合法行内 LaTeX（`$...$`），确保 `$x < y$` 与 `$y > 0$` 绝不被误判为嵌套或提前闭合的语调界符
pub fn find_balanced_angle_close(after_lt: &str) -> Option<(usize, bool)> {
    let bytes = after_lt.as_bytes();
    let mut i = 0usize;
    let mut depth = 1usize;
    let mut saw_nested = false;
    while i < bytes.len() {
        if bytes[i] == b'$' {
            if let Some(latex_end) = find_inline_latex_end(after_lt, i) {
                i = latex_end;
                continue;
            }
        }
        let ch = after_lt[i..].chars().next().unwrap();
        match ch {
            '\n' | '\r' => return None,
            '<' => {
                depth += 1;
                saw_nested = true;
            }
            '>' => {
                depth -= 1;
                if depth == 0 {
                    return Some((i, saw_nested));
                }
            }
            _ => {}
        }
        i += ch.len_utf8();
    }
    None
}

fn map_text_outside_voice_tags_impl<F>(text: &str, f: &mut F, out: &mut String)
where
    F: FnMut(&str) -> String,
{
    if !text.contains('【') && !text.contains('$') {
        out.push_str(&f(text));
        return;
    }
    let mut pos = 0;
    let mut seg_start = 0;
    while pos < text.len() {
        let rest = &text[pos..];
        let next_bracket = rest.find('【').map(|r| pos + r);
        let next_dollar = rest.find('$').map(|r| pos + r);

        let (is_dollar, hit_abs) = match (next_bracket, next_dollar) {
            (Some(b), Some(d)) => {
                if d < b {
                    (true, d)
                } else {
                    (false, b)
                }
            }
            (Some(b), None) => (false, b),
            (None, Some(d)) => (true, d),
            (None, None) => break,
        };

        if is_dollar {
            if let Some(latex_end) = find_inline_latex_end(text, hit_abs) {
                if hit_abs > seg_start {
                    out.push_str(&f(&text[seg_start..hit_abs]));
                }
                out.push_str(&text[hit_abs..latex_end]);
                pos = latex_end;
                seg_start = pos;
                continue;
            }
            pos = hit_abs + 1;
            continue;
        }

        let open_abs = hit_abs;
        let after_open_idx = open_abs + '【'.len_utf8();
        let after_open = &text[after_open_idx..];

        if let Some(rel_close) = after_open.find('】') {
            let label = &after_open[..rel_close];
            if is_valid_bracket_voice_label(label) {
                let bracket_end = after_open_idx + rel_close + '】'.len_utf8();
                if open_abs > seg_start {
                    out.push_str(&f(&text[seg_start..open_abs]));
                }
                out.push_str(&text[open_abs..bracket_end]);

                // 若紧跟合法的轻量语调包裹 `<分句>`，保留外层 `<` 与 `>`，仅对内部非 LaTeX 真实口述正文递归执行文本规整
                let after_bracket = &text[bracket_end..];
                if let Some(after_lt) = after_bracket.strip_prefix('<') {
                    if let Some((rel_gt, saw_nested)) = find_balanced_angle_close(after_lt) {
                        if !saw_nested {
                            let inner = &after_lt[..rel_gt];
                            out.push('<');
                            map_text_outside_voice_tags_impl(inner, f, out);
                            out.push('>');
                            pos = bracket_end + 1 + rel_gt + 1;
                            seg_start = pos;
                            continue;
                        }
                    }
                }

                pos = bracket_end;
                seg_start = pos;
                continue;
            }
        }
        pos = after_open_idx;
    }
    if seg_start < text.len() {
        out.push_str(&f(&text[seg_start..]));
    }
}

/// 仅对轻量双轨标注（`【动作】` 与 `【语调】<……>`）与行内 LaTeX（`$...$`）同级受保护区间之外的真实正文执行变换，
/// 绝不改动方括号标签名、外层语调界符或行内数学公式内部字符
pub fn map_text_outside_voice_tags<F>(text: &str, mut f: F) -> String
where
    F: FnMut(&str) -> String,
{
    if !text.contains('【') && !text.contains('$') {
        return f(text);
    }
    let mut out = String::with_capacity(text.len());
    map_text_outside_voice_tags_impl(text, &mut f, &mut out);
    out
}

/// 克制型中文数字规范器（含公历日期、精确时刻、小数版本号、前导零时间口语护栏与 3 类安全中文科技单位，供离线或关闭云端语义规范时兜底）
pub fn normalize_chinese_numbers(text: &str) -> String {
    normalize_chinese_numbers_ex(text, true)
}

/// 可选是否执行本地机械中文科技单位转换的数字规范器（在线开启云端语义数字、日期、时刻与单位规范时由主流程直接跳过本函数，仅离线或定向单测调用）
pub fn normalize_chinese_numbers_ex(text: &str, convert_cn_tech_units: bool) -> String {
    if text.trim().is_empty() {
        return text.to_string();
    }

    let mut working = text.to_string();
    let mut placeholders: Vec<(String, &'static str)> = Vec::new();

    let mut sorted_phrases: Vec<&'static str> = PROTECTED_PHRASES.to_vec();
    sorted_phrases.sort_by_key(|p| std::cmp::Reverse(p.len()));
    for (idx, phrase) in sorted_phrases.into_iter().enumerate() {
        if working.contains(phrase) {
            let token = format!("\u{E000}P{idx}\u{E001}");
            working = working.replace(phrase, &token);
            placeholders.push((token, phrase));
        }
    }

    // 0. 明确带“分”字的“几点几分”精确时刻（如“八点二十五分”→“8:25”、“八点零五分”→“8:05”），保留“八点半”“评分八点五分”“三点五分钟”原样
    let snap_t = working.clone();
    working = RE_EXACT_TIME
        .replace_all(&snap_t, |caps: &Captures| {
            let m = caps.get(0).unwrap();
            let pc = prev_char(&snap_t, m.start());
            if is_forbidden_prefix(pc)
                || pc.is_some_and(|c| c.is_ascii_digit() || TIME_FORBIDDEN_PREV.contains(c))
            {
                return m.as_str().to_string();
            }
            if next_char(&snap_t, m.end()).is_some_and(|c| TIME_FORBIDDEN_NEXT.contains(c)) {
                return m.as_str().to_string();
            }
            // 专防“有一点十分重要”“以上三点十分清晰”等副词“十分”误改为时刻“X:10”，但明确时段词前（早上、晚上等）优先放行
            if &caps[2] == "十" {
                let prev_two: String = snap_t[..m.start()]
                    .chars()
                    .rev()
                    .take(2)
                    .collect::<Vec<_>>()
                    .into_iter()
                    .rev()
                    .collect();
                let is_explicit_time_period = matches!(
                    prev_two.as_str(),
                    "早上" | "晚上" | "上午" | "下午" | "中午" | "凌晨" | "傍晚" | "今早" | "今晚"
                        | "明早" | "明晚" | "昨早" | "昨晚"
                );
                if !is_explicit_time_period {
                    let nc = next_char(&snap_t, m.end());
                    let is_adverb_prev = pc.is_some_and(|c| SHIFEN_ADVERB_PREV.contains(c))
                        || matches!(
                            prev_two.as_str(),
                            "还有" | "只有" | "以上" | "以下" | "其中"
                        );
                    let is_adverb_next = nc.is_some_and(|c| SHIFEN_ADVERB_NEXT.contains(c));
                    if is_adverb_prev || is_adverb_next {
                        return m.as_str().to_string();
                    }
                }
            }
            match (parse_time_hour(&caps[1]), parse_time_minute(&caps[2])) {
                (Some(h), Some(min)) => format!("{h}:{min:02}"),
                _ => m.as_str().to_string(),
            }
        })
        .into_owned();

    // 1. 百分比
    working = RE_PERCENT
        .replace_all(&working, |caps: &Captures| {
            let body = &caps[1];
            let parsed = if body.contains('点') {
                parse_dotted_cn_number(body)
            } else {
                chinese_to_int(body).map(|v| v.to_string())
            };
            parsed.map(|p| format!("{p}%")).unwrap_or_else(|| caps[0].to_string())
        })
        .into_owned();

    // 2. 公历组合日期（年月日/号、年月、月日/号）与四位逐位年份，避免产生“2022年十月二十七日”式半中半西割裂；
    // 全链路统一跳过“农历/阴历/旧历”前缀，并允许完整“日/号”结尾日期紧跟时刻或数字（如“十月二十七日8:25”）
    let snap_ymd = working.clone();
    working = RE_CALENDAR_YMD
        .replace_all(&snap_ymd, |caps: &Captures| {
            let m = caps.get(0).unwrap();
            let pc = prev_char(&snap_ymd, m.start());
            if is_forbidden_prefix(pc)
                || pc.is_some_and(|c| c.is_ascii_digit())
                || has_lunar_date_prefix(&snap_ymd, m.start())
            {
                return m.as_str().to_string();
            }
            match (
                parse_calendar_year(&caps[1]),
                parse_calendar_month(&caps[2]),
                parse_calendar_day(&caps[3]),
            ) {
                (Some(y), Some(mon), Some(day)) => format!("{y}年{mon}月{day}{}", &caps[4]),
                _ => m.as_str().to_string(),
            }
        })
        .into_owned();

    let snap_ym = working.clone();
    working = RE_CALENDAR_YM
        .replace_all(&snap_ym, |caps: &Captures| {
            let m = caps.get(0).unwrap();
            let pc = prev_char(&snap_ym, m.start());
            if is_forbidden_prefix(pc)
                || pc.is_some_and(|c| c.is_ascii_digit())
                || has_lunar_date_prefix(&snap_ym, m.start())
            {
                return m.as_str().to_string();
            }
            if next_char(&snap_ym, m.end())
                .is_some_and(|c| CN_NUM_CHARS.contains(c) || c.is_ascii_digit() || c == '个')
            {
                return m.as_str().to_string();
            }
            match (parse_calendar_year(&caps[1]), parse_calendar_month(&caps[2])) {
                (Some(y), Some(mon)) => format!("{y}年{mon}月"),
                _ => m.as_str().to_string(),
            }
        })
        .into_owned();

    let snap_md = working.clone();
    working = RE_CALENDAR_MD
        .replace_all(&snap_md, |caps: &Captures| {
            let m = caps.get(0).unwrap();
            let pc = prev_char(&snap_md, m.start());
            if is_forbidden_prefix(pc)
                || pc.is_some_and(|c| c.is_ascii_digit() || "第几闰".contains(c))
                || has_lunar_date_prefix(&snap_md, m.start())
            {
                return m.as_str().to_string();
            }
            match (parse_calendar_month(&caps[1]), parse_calendar_day(&caps[2])) {
                (Some(mon), Some(day)) => format!("{mon}月{day}{}", &caps[3]),
                _ => m.as_str().to_string(),
            }
        })
        .into_owned();

    // 孤立四位逐位年份（同样避开农历/阴历/旧历前缀，防止将“农历二零二二年十月一日”撕成半中半西）
    let snap_y = working.clone();
    working = RE_YEAR
        .replace_all(&snap_y, |caps: &Captures| {
            let m = caps.get(0).unwrap();
            let pc = prev_char(&snap_y, m.start());
            if is_forbidden_prefix(pc)
                || pc.is_some_and(|c| c.is_ascii_digit())
                || has_lunar_date_prefix(&snap_y, m.start())
            {
                return m.as_str().to_string();
            }
            let digits: String = caps[1]
                .chars()
                .filter_map(|c| cn_digit(c).map(|d| char::from_digit(d as u32, 10).unwrap()))
                .collect();
            format!("{digits}年")
        })
        .into_owned();

    // 3A. 多段版本号（至少两个“点”，如“二点三点一”->“2.3.1”）
    let snap_a = working.clone();
    working = RE_MULTI_DOT
        .replace_all(&snap_a, |caps: &Captures| {
            let m = caps.get(0).unwrap();
            let pc = prev_char(&snap_a, m.start());
            if is_forbidden_prefix(pc) || pc == Some('.') || is_approx_prefix_for_cn(pc, &caps[1]) {
                return m.as_str().to_string();
            }
            if let Some(nc) = next_char(&snap_a, m.end()) {
                if CN_NUM_CHARS.contains(nc) || "钟半分整刻多差来".contains(nc) {
                    return m.as_str().to_string();
                }
            }
            parse_dotted_cn_number(&caps[1]).unwrap_or_else(|| m.as_str().to_string())
        })
        .into_owned();

    // 3B. 单点小数或两段版本号（严格排除“第X点”“几十点五”“数十点五”“八点二十五分”“第一点一定要注意”等口语）
    let snap_b = working.clone();
    working = RE_SINGLE_DOT
        .replace_all(&snap_b, |caps: &Captures| {
            let m = caps.get(0).unwrap();
            let whole = &caps[1];
            let frac = &caps[2];
            let pc = prev_char(&snap_b, m.start());
            if is_forbidden_prefix(pc) || pc == Some('.') || is_approx_prefix_for_cn(pc, whole) {
                return m.as_str().to_string();
            }
            if let Some(nc) = next_char(&snap_b, m.end()) {
                if DOTTED_FORBIDDEN_NEXT.contains(nc) {
                    return m.as_str().to_string();
                }
            }
            let prefix_slice: String = snap_b[..m.start()]
                .chars()
                .rev()
                .take(3)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect();
            let suffix_slice: String = snap_b[m.end()..].chars().take(12).collect();
            let is_zero_leading_time_like = frac.chars().count() == 2
                && matches!(frac.chars().next(), Some('零' | '〇'))
                && chinese_to_int(whole).is_some_and(|h| (0..=23).contains(&h));
            if frac.chars().count() == 1
                && !RE_SINGLE_DOT_PREV_HINT.is_match(&prefix_slice)
                && !RE_SINGLE_DOT_NEXT_HINT.is_match(&suffix_slice)
            {
                return m.as_str().to_string();
            }
            if is_zero_leading_time_like
                && !RE_ZERO_DECIMAL_PREV_HINT.is_match(&prefix_slice)
                && !RE_SINGLE_DOT_NEXT_HINT.is_match(&suffix_slice)
            {
                return m.as_str().to_string();
            }
            let Some(parsed) = parse_dotted_cn_number(&format!("{whole}点{frac}")) else {
                return m.as_str().to_string();
            };
            if RE_LEADING_LATIN_UNIT.is_match(&suffix_slice) {
                format!("{parsed} ")
            } else {
                parsed
            }
        })
        .into_owned();

    // 3C. 最纯粹的 3 类多字中文科技单位转标准西文符号（如“二百四十赫兹”→“240 Hz”、“四点一七毫秒”→“4.17 ms”、“五千毫安时”→“5000 mAh”）
    // 供离线或未启用云端语义规范时兜底（在线开启云端语义规范时主流程已跳过整个本地数字规整函数）
    if convert_cn_tech_units {
        let snap_u = working.clone();
        let mut last_unit_replaced_end: Option<usize> = None;
        working = RE_CN_TECH_UNIT
            .replace_all(&snap_u, |caps: &Captures| {
                let m = caps.get(0).unwrap();
                let unit_cn = &caps[4];
                let Some(mut symbol) = map_cn_tech_unit(unit_cn) else {
                    return m.as_str().to_string();
                };

                let pc = prev_char(&snap_u, m.start());
                if is_forbidden_prefix(pc)
                    || pc == Some('.')
                    || pc == Some('第')
                    || pc.is_some_and(|c| c.is_ascii_digit())
                {
                    return m.as_str().to_string();
                }
                // 防口语省略“的”导致“跑六十瓦时候”被误拆为“60 Wh候”
                if unit_cn == "瓦时" && next_char(&snap_u, m.end()) == Some('候') {
                    return m.as_str().to_string();
                }
                // 若前导为“数字+点”，避免截断撕裂未转换小数
                if pc == Some('点') {
                    let before_dot_idx = m.start() - '点'.len_utf8();
                    if prev_char(&snap_u, before_dot_idx)
                        .is_some_and(|ch| CN_NUM_CHARS.contains(ch) || ch.is_ascii_digit())
                    {
                        return m.as_str().to_string();
                    }
                }

                let parsed_num = if let Some(ascii_num) = caps.get(1) {
                    if matches!(pc, Some('第' | '几')) {
                        None
                    } else {
                        Some(ascii_num.as_str().to_string())
                    }
                } else if let Some(cn_dot) = caps.get(2) {
                    let raw_dot = cn_dot.as_str();
                    if is_approx_prefix_for_cn(pc, raw_dot) {
                        None
                    } else {
                        parse_dotted_cn_number(raw_dot)
                    }
                } else if let Some(cn_int) = caps.get(3) {
                    let raw_int = cn_int.as_str();
                    if is_approx_prefix_for_cn(pc, raw_int) {
                        None
                    } else if (raw_int.contains('万') || raw_int.contains('亿'))
                        && raw_int
                            .chars()
                            .last()
                            .is_some_and(|c| "一二两三四五六七八九".contains(c))
                        && split_wan_qian_base_unit(unit_cn).is_some()
                    {
                        // “一万五千赫兹”将“千”归还数值解析为 15000 Hz；而“一万千赫兹”因末字为“万”保留 10000 kHz
                        let combined = format!("{raw_int}千");
                        symbol = split_wan_qian_base_unit(unit_cn).unwrap();
                        chinese_to_int(&combined).map(|v| v.to_string())
                    } else {
                        chinese_to_int(raw_int).map(|v| v.to_string())
                    }
                } else {
                    None
                };

                let Some(num_out) = parsed_num else {
                    return m.as_str().to_string();
                };

                let adjacent_to_prev_unit = last_unit_replaced_end == Some(m.start())
                    || pc.is_some_and(|c| c.is_ascii_alphabetic());
                last_unit_replaced_end = Some(m.end());

                // 若紧邻前一个西文单位连续出现，自动补一个半角空格防粘连
                if adjacent_to_prev_unit {
                    format!(" {num_out} {symbol}")
                } else {
                    format!("{num_out} {symbol}")
                }
            })
            .into_owned();
    }

    // 4. 紧跟西文单位符号的数值（排除“五A景区”“三A大作”与紧跟“数字+点”防撕裂）
    let snap_c = working.clone();
    working = RE_LATIN_UNIT_NUM
        .replace_all(&snap_c, |caps: &Captures| {
            let m = caps.get(0).unwrap();
            let num_str = &caps[1];
            let unit = &caps[2];
            let pc = prev_char(&snap_c, m.start());
            if is_forbidden_prefix(pc)
                || is_approx_prefix_for_cn(pc, num_str)
                || pc == Some('.')
            {
                return m.as_str().to_string();
            }
            // 若前面是“数字+点”（未转换的小数），绝不截断撕裂
            if pc == Some('点') {
                let before_dot_idx = m.start() - '点'.len_utf8();
                if prev_char(&snap_c, before_dot_idx)
                    .is_some_and(|ch| CN_NUM_CHARS.contains(ch) || ch.is_ascii_digit())
                {
                    return m.as_str().to_string();
                }
            }
            // 西文单位后不可紧跟英文字母或数字（确保完整词边界）
            if next_char(&snap_c, m.end()).is_some_and(|c| c.is_ascii_alphanumeric()) {
                return m.as_str().to_string();
            }
            if unit.len() == 1 {
                if next_char(&snap_c, m.end())
                    .is_some_and(|c| SINGLE_LETTER_UNIT_BAD_NEXT.contains(c))
                {
                    return m.as_str().to_string();
                }
            }
            match chinese_to_int(num_str) {
                Some(v) => format!("{v} {unit}"),
                None => m.as_str().to_string(),
            }
        })
        .into_owned();

    for (token, phrase) in placeholders {
        working = working.replace(&token, phrase);
    }

    working
}

/// 离线专有名词大小写校对与自定义词条替换（保留用户热词精确大小写）
pub fn apply_offline_lexicon(
    text: &str,
    user_hotwords: &[String],
    word_replacements: &HashMap<String, String>,
) -> String {
    let mut out = text.to_string();
    for (src, dst) in word_replacements {
        if !src.is_empty() {
            out = out.replace(src, dst);
        }
    }

    let mut hotword_map: HashMap<String, &str> = HashMap::new();
    for w in user_hotwords {
        let trimmed = w.trim();
        if !trimmed.is_empty() && trimmed.is_ascii() {
            hotword_map.insert(trimmed.to_ascii_lowercase(), trimmed);
        }
    }

    RE_ASCII_TOKEN
        .replace_all(&out, |caps: &Captures| {
            let tok = &caps[0];
            let low = tok.to_ascii_lowercase();
            if let Some(hw) = hotword_map.get(&low) {
                (*hw).to_string()
            } else if let Some(builtin) = BUILTIN_CASE_TERMS.get(&low) {
                (*builtin).to_string()
            } else {
                tok.to_string()
            }
        })
        .into_owned()
}

pub fn builtin_lexicon_count() -> usize {
    BUILTIN_CASE_TERMS.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_number_normalizer_full_boundaries() {
        assert_eq!(normalize_chinese_numbers("圆周率大约是三点一四"), "圆周率大约是3.14");
        assert_eq!(normalize_chinese_numbers("我们升级到版本二点三点一"), "我们升级到版本2.3.1");
        assert_eq!(normalize_chinese_numbers("速度提升了一点五倍"), "速度提升了1.5倍");
        assert_eq!(normalize_chinese_numbers("这是v三点零版本"), "这是v3.0版本");
        assert_eq!(normalize_chinese_numbers("好评率达到百分之九十五点五"), "好评率达到95.5%");
        assert_eq!(
            normalize_chinese_numbers("二零二六年发布了新架构"),
            "2026年发布了新架构"
        );
        // 离线公历组合日期统一转阿拉伯数字（杜绝“2022年十月二十七日”割裂），支持紧跟时刻与常见承接词，并全链路保护农历、成语与口语时长
        assert_eq!(
            normalize_chinese_numbers(
                "今天是二零二二年十月二十七日，今天是2022年十二月二十一日，今天是十月一日，去年五月一号，二零二六年十二月"
            ),
            "今天是2022年10月27日，今天是2022年12月21日，今天是10月1日，去年5月1号，2026年12月"
        );
        assert_eq!(
            normalize_chinese_numbers(
                "今天是二零二二年十月二十七日八点二十五分，十月一日八点二十五分开会，今天是二零二二年十月二十七日二十三点零一，十月一日十点开会"
            ),
            "今天是2022年10月27日8:25，10月1日8:25开会，今天是2022年10月27日二十三点零一，10月1日十点开会"
        );
        assert_eq!(
            normalize_chinese_numbers(
                "然后十月一日我们出发，之前五月一号去过，这个十月一日放假，马上五月一日到了，接下来十月一日有活动，原本十月一日发布，闰五月一日保留"
            ),
            "然后10月1日我们出发，之前5月1号去过，这个10月1日放假，马上5月1日到了，接下来10月1日有活动，原本10月1日发布，闰五月一日保留"
        );
        assert_eq!(
            normalize_chinese_numbers(
                "农历八月十五吃月饼，农历十月一日拜访，农历二零二二年十月一日，农历2022年八月十五日，阴历二零二五年五月五日，农历二零二六年十二月，十月怀胎不容易，三个月后再看，五四运动和一二九运动"
            ),
            "农历八月十五吃月饼，农历十月一日拜访，农历二零二二年十月一日，农历2022年八月十五日，阴历二零二五年五月五日，农历二零二六年十二月，十月怀胎不容易，三个月后再看，五四运动和一二九运动"
        );
        // 离线两位前导零小数防误伤：无数值或单位语境（含“大概/大约/近”等概数词）不误变小数 23.01，有单位/版本语境照常转换
        assert_eq!(
            normalize_chinese_numbers(
                "现在是凌晨二十三点，哦，不是凌晨，重说，二十三点零一。现在是二十三点零一。晚上二十三点零一我们再对一下。现在大概八点零五，大约二十三点零一，临近九点零五。"
            ),
            "现在是凌晨二十三点，哦，不是凌晨，重说，二十三点零一。现在是二十三点零一。晚上二十三点零一我们再对一下。现在大概八点零五，大约二十三点零一，临近九点零五。"
        );
        assert_eq!(
            normalize_chinese_numbers(
                "这个电阻阻值是二十三点零一欧姆，大概四点零五毫秒，升级到一点零二版本，版本一点零五"
            ),
            "这个电阻阻值是23.01欧姆，大概4.05 ms，升级到1.02版本，版本1.05"
        );
        assert_eq!(normalize_chinese_numbers("显存十六GB，刷新率六十Hz"), "显存16 GB，刷新率60 Hz");
        assert_eq!(normalize_chinese_numbers("需要一点五GB内存"), "需要1.5 GB内存");
        assert_eq!(
            normalize_chinese_numbers("需要一点五 GB内存，主频二点四 GHz，延迟三点五 ms"),
            "需要1.5 GB内存，主频2.4 GHz，延迟3.5 ms"
        );
        assert_eq!(
            normalize_chinese_numbers("节点十六GB和重点八GB"),
            "节点16 GB和重点8 GB"
        );
        // 精确“几点几分”转冒号时刻（保留“八点半”“八点一刻”“九点整”“评分八点五分”“三点五分钟”原样）
        assert_eq!(
            normalize_chinese_numbers("八点二十五分到场，十一点四十五分结束"),
            "8:25到场，11:45结束"
        );
        assert_eq!(
            normalize_chinese_numbers("下午两点零五分出发，十四点十分集合，零点零五分重启，14点30分开会，二十三点五十九分截止"),
            "下午2:05出发，14:10集合，0:05重启，14:30开会，23:59截止"
        );
        assert_eq!(
            normalize_chinese_numbers("评分八点五分，三点五分钟跑完，三点二十分钟测试，八点一刻和九点整不动"),
            "评分八点五分，三点五分钟跑完，三点二十分钟测试，八点一刻和九点整不动"
        );
        assert_eq!(
            normalize_chinese_numbers("八点半开会，九点二十不带分字也不乱改"),
            "八点半开会，九点二十不带分字也不乱改"
        );
        assert_eq!(
            normalize_chinese_numbers("一百零八点二十分不能截断成时间"),
            "一百零八点二十分不能截断成时间"
        );
        // 专防高频副词“十分”被误判为时刻，同时保障“早上/晚上/下午/等下 + 几点十分”照常转换
        assert_eq!(
            normalize_chinese_numbers("有一点十分重要，以上三点十分清晰，其中一点十分奇怪，上一点十分关键"),
            "有一点十分重要，以上三点十分清晰，其中一点十分奇怪，上一点十分关键"
        );
        assert_eq!(
            normalize_chinese_numbers("早上八点十分出发，晚上九点十分准时开会，等下十点十分直播，下午三点十分到场"),
            "早上8:10出发，晚上9:10准时开会，等下10:10直播，下午3:10到场"
        );
        assert_eq!(
            normalize_chinese_numbers("第一点一定要注意，明天九点一起开会"),
            "第一点一定要注意，明天九点一起开会"
        );
        assert_eq!(
            normalize_chinese_numbers("一点一点来，下午三点一个会议"),
            "一点一点来，下午三点一个会议"
        );
        assert_eq!(
            normalize_chinese_numbers("五A景区和三A大作都不该改写"),
            "五A景区和三A大作都不该改写"
        );
        // 极端重叠大数安全回退，绝不算术溢出 panic；正常“一万亿”则正确解析
        assert_eq!(chinese_to_int("一亿亿亿"), None);
        assert_eq!(chinese_to_int("一万亿"), Some(1_000_000_000_000));
        assert_eq!(
            normalize_chinese_numbers("我有三个方案，明早八点半进行第二步测试"),
            "我有三个方案，明早八点半进行第二步测试"
        );
        // 最纯粹的 3 类中文科技单位转标准西文符号（频率、微尺度耗时、电池容量）
        assert_eq!(
            normalize_chinese_numbers(
                "显示器二百四十赫兹，延迟四点一七毫秒，主频三点五吉赫兹，带宽一百兆赫，采样率四十八千赫兹"
            ),
            "显示器240 Hz，延迟4.17 ms，主频3.5 GHz，带宽100 MHz，采样率48 kHz"
        );
        assert_eq!(
            normalize_chinese_numbers(
                "240赫兹刷新率，4.17毫秒响应，二百五十微秒和五十纳秒，五千毫安时电池，九十九点九瓦时电芯，一万五千赫兹音频"
            ),
            "240 Hz刷新率，4.17 ms响应，250 μs和50 ns，5000 mAh电池，99.9 Wh电芯，15000 Hz音频"
        );
        // 严密克制：非白名单中文单位、孤立单位、概数与约数表达全部原样保留
        assert_eq!(
            normalize_chinese_numbers(
                "延迟几毫秒，噪音三十分贝，两太字节硬盘，六十五瓦快充，二百二十伏电压，十欧姆电阻，一千尼特亮度，十厘米厚两亿像素"
            ),
            "延迟几毫秒，噪音三十分贝，两太字节硬盘，六十五瓦快充，二百二十伏电压，十欧姆电阻，一千尼特亮度，十厘米厚两亿像素"
        );
        assert_eq!(
            normalize_chinese_numbers(
                "采样率用千赫兹或千兆赫兹表示，电费按千瓦时计费，百毫秒级延迟，几十毫秒和数十毫秒，数百毫秒与上千赫兹，一两毫秒和两三百毫秒，几十GB，1.2.3毫秒和.5毫秒，第1毫秒，跑六十瓦时候"
            ),
            "采样率用千赫兹或千兆赫兹表示，电费按千瓦时计费，百毫秒级延迟，几十毫秒和数十毫秒，数百毫秒与上千赫兹，一两毫秒和两三百毫秒，几十GB，1.2.3毫秒和.5毫秒，第1毫秒，跑六十瓦时候"
        );
        assert_eq!(
            normalize_chinese_numbers(
                "一万两万赫兹，延迟几十点一五毫秒，几十点五 GB，数十点五 GB，数十点一五毫秒"
            ),
            "一万两万赫兹，延迟几十点一五毫秒，几十点五 GB，数十点五 GB，数十点一五毫秒"
        );
        assert_eq!(
            normalize_chinese_numbers(
                "屏幕帧数二百四十赫兹，参数三点五吉赫兹，刷新帧数六十Hz，总内存数十六GB，常数三点一四，系数零点八五"
            ),
            "屏幕帧数240 Hz，参数3.5 GHz，刷新帧数60 Hz，总内存数16 GB，常数3.14，系数0.85"
        );
        assert_eq!(
            normalize_chinese_numbers("一万千赫兹测试，一千零十五毫秒"),
            "10000 kHz测试，1015 ms"
        );
        assert_eq!(chinese_to_int("千"), None);
        assert_eq!(chinese_to_int("百"), None);
        assert_eq!(chinese_to_int("零百"), None);
        assert_eq!(chinese_to_int("零十"), None);
        assert_eq!(chinese_to_int("二十十"), None);
        assert_eq!(chinese_to_int("五百千"), None);
        assert_eq!(chinese_to_int("一百零"), None);
        assert_eq!(chinese_to_int("一百零万"), None);
        assert_eq!(chinese_to_int("二十零五"), None);
        assert_eq!(chinese_to_int("十零五"), None);
        assert_eq!(chinese_to_int("一两"), None);
        assert_eq!(chinese_to_int("两三百"), None);
        assert_eq!(chinese_to_int("三四"), None);
        assert_eq!(chinese_to_int("一万千"), None);
        assert_eq!(chinese_to_int("一万两万"), None);
        assert_eq!(chinese_to_int("十万二十万"), None);
        assert_eq!(chinese_to_int("一亿两亿"), None);
        assert_eq!(chinese_to_int("一万五千亿"), Some(1_500_000_000_000));
        assert_eq!(chinese_to_int("一亿五千万"), Some(150_000_000));
    }

    #[test]
    fn test_lexicon_and_unit_counting() {
        assert_eq!(count_text_units("这是一段中文测试文本"), 10);
        assert_eq!(count_text_units("升级到 v2.3.1 使用 FastAPI"), 7);
        let out = apply_offline_lexicon(
            "用 github 和 fastapi 在 gpui 上跑 codex",
            &["three".into()],
            &HashMap::new(),
        );
        assert!(out.contains("GitHub"));
        assert!(out.contains("FastAPI"));
        assert!(out.contains("GPUI"));
        assert!(out.contains("Codex"));
    }

    #[test]
    fn test_voice_tag_safe_mapping_and_unit_bypass() {
        // 1. 验证跳过本地机械单位转换时，中文单位原样留给云端语义判断，同时保留年份与百分比转换
        let bypassed = normalize_chinese_numbers_ex(
            "二零二六年显示器二百四十赫兹，延迟四点一七毫秒，准确率百分之九十五",
            false,
        );
        assert_eq!(
            bypassed,
            "2026年显示器二百四十赫兹，延迟4.17毫秒，准确率95%"
        );

        // 2. 验证标签外文本映射绝不破坏【动作】与【语调】<……>标签名，同时正常规整尖括号内正文
        let wrapped =
            "【深吸一口气】行，【质疑升调】<用 github 测二百四十赫兹，【叹气】，结果还行？>";
        let out = map_text_outside_voice_tags(wrapped, |seg| {
            let lex = apply_offline_lexicon(seg, &[], &HashMap::new());
            normalize_chinese_numbers(&lex)
        });
        assert_eq!(
            out,
            "【深吸一口气】行，【质疑升调】<用 GitHub 测240 Hz，【叹气】，结果还行？>"
        );

        // 3. 验证行内 LaTeX `$...$` 与 `【……】` 同级受保护：跳过内部数字/词表/尖括号干扰，同时不误把双美元价格当成公式
        let with_latex = "【质疑升调】<如果 $x < y$ 且 $y > 0$，并且 $\\text{github} = 2024$，那用 github 测二百四十赫兹对吗？>";
        let out_latex = map_text_outside_voice_tags(with_latex, |seg| {
            let lex = apply_offline_lexicon(seg, &[], &HashMap::new());
            normalize_chinese_numbers(&lex)
        });
        assert_eq!(
            out_latex,
            "【质疑升调】<如果 $x < y$ 且 $y > 0$，并且 $\\text{github} = 2024$，那用 GitHub 测240 Hz对吗？>"
        );

        // 4. 双美元价格 `$5 ... $10` 不被误识别为行内 LaTeX，中间正常正文仍照常规整
        let price = "花了$5在github买了二百四十赫兹设备，又花了$10";
        let out_price = map_text_outside_voice_tags(price, |seg| {
            let lex = apply_offline_lexicon(seg, &[], &HashMap::new());
            normalize_chinese_numbers(&lex)
        });
        assert_eq!(out_price, "花了$5在GitHub买了240 Hz设备，又花了$10");

        // 5. 回归重要-1：未闭合 `\text{`、被转义 `\\text{中文}` 以及含控制字符的公式一律不被识别为合法保护区
        assert_eq!(find_inline_latex_end("$\\text{总和 = x + y$", 0), None);
        assert_eq!(find_inline_latex_end("$a \\\\text{中文}$", 0), None);
        assert_eq!(find_inline_latex_end("$\x0crac{1}{2}$", 0), None);
        assert!(find_inline_latex_end("$\\textrm{总和} = 0$", 0).is_some());
        assert!(contains_inline_latex("算一下 $x^2 + y^2 = r^2$"));
        assert!(!contains_inline_latex("花了$5买了$10"));
    }
}
