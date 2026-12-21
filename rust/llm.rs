//! 纯 Rust 日常场景大模型润色、安全输出护栏与千问离线模型流式下载器。
//!
//! 关键设计原则：
//! 1. AI 环境下且开启“完整保留原话”时，跳过外部与本地大模型整段改写（仍遵循本地克制数字规范开关，且可选按编号定位仅校准“的、地、得”），100% 忠实保留原文思维链；
//! 2. 日常应用走外接/本地大模型润色（零正则口癖删减脚本），未填 API Key 时零延迟回退；
//! 3. 内置输出安全护栏，防止模型把口述内容当提问作答或异常截断/膨胀；
//! 4. test_connection 强制关闭本地兜底，杜绝云端配置错误却因本地 Ollama 存在而假阳性通过。

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::time::{Duration, Instant};

use futures_util::StreamExt;
use reqwest::Client;
use serde_json::{json, Value};

use crate::config::{
    resolve_gemini_api_key, LiuyuConfig, ProfileConfig, ANTI_DOMESTICATION_RULES, LIGHT_FIX_PROMPT,
};
use crate::gemini_stt::{sanitize_and_normalize_voice_annotations, strip_all_voice_tags_clean};
use crate::sherpa::{get_models_root_dir, has_qwen3_files, QWEN3_ASR_ARCHIVE_URL};
use crate::text_norm::{
    apply_offline_lexicon, contains_inline_latex, count_text_units, find_balanced_angle_close,
    find_inline_latex_end, is_valid_bracket_voice_label, map_text_outside_voice_tags,
    normalize_chinese_numbers,
};

#[derive(Clone, Debug)]
pub struct PolishResult {
    pub final_text: String,
    pub mode: String, // "agent_raw" | "verbatim" | "llm" | "local_llm" | "fallback_raw" | "short_raw"
    pub used_llm: bool,
    pub elapsed_ms: u64,
    pub note: String,
}

#[derive(Clone, Debug)]
pub struct ConnectionTestResult {
    pub ok: bool,
    pub elapsed_ms: u64,
    pub sample_output: String,
    pub error: String,
}

#[derive(Clone, Debug)]
pub struct DownloadProgress {
    pub phase: String, // "downloading" | "extracting" | "done" | "error"
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub percent: f32,
    pub message: String,
}

fn has_effective_cloud_key(cfg: &LiuyuConfig) -> bool {
    if cfg.llm_provider == "gemini" {
        resolve_gemini_api_key(&cfg.llm_api_key).is_available()
    } else {
        !cfg.llm_api_key.trim().is_empty()
    }
}

/// 智能拼接 OpenAI 兼容接口地址，正确兼容 /v1、/v3、/v4、/v1beta/openai 等版本后缀
pub fn build_openai_chat_url(base_url: &str) -> String {
    let trimmed = base_url.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return "https://api.openai.com/v1/chat/completions".to_string();
    }
    if trimmed.ends_with("/chat/completions") {
        return trimmed.to_string();
    }
    if let Some(last_seg) = trimmed.rsplit('/').next() {
        let lower = last_seg.to_ascii_lowercase();
        let is_version_seg = lower.starts_with('v')
            && lower.len() >= 2
            && lower[1..].chars().all(|c| c.is_ascii_digit());
        if is_version_seg || trimmed.to_ascii_lowercase().ends_with("/v1beta/openai") {
            return format!("{}/chat/completions", trimmed);
        }
    }
    format!("{}/v1/chat/completions", trimmed)
}

/// 智能拼接本地 Ollama 原生 /api/chat 地址（自动兼容默认附带的 /v1 或已手填 /api/chat 后缀）
pub fn build_ollama_chat_url(endpoint: &str) -> String {
    let mut base = endpoint.trim().trim_end_matches('/').to_string();
    if base.is_empty() {
        return "http://127.0.0.1:11434/api/chat".to_string();
    }
    if base.to_ascii_lowercase().ends_with("/api/chat") {
        return base;
    }
    if base.to_ascii_lowercase().ends_with("/v1") {
        base.truncate(base.len() - 3);
        base = base.trim_end_matches('/').to_string();
    }
    format!("{}/api/chat", base)
}

/// 用 <TRANSCRIPT> 标签安全包裹口述原文，强化防助手作答隔离边界
fn wrap_transcript(user_text: &str) -> String {
    format!("<TRANSCRIPT>\n{}\n</TRANSCRIPT>", user_text)
}

/// 结构化编号定位“的、地、得”校准专用指令（强制 JSON 极短输出，物理级杜绝增删改写）
const DE_PARTICLE_SYSTEM_PROMPT: &str = "\
你是中文“的、地、得”精准校准器。用户输入是一段在每个“的 / 地 / 得”位置加上 ⟨编号:原字⟩ 标记的语音听写文本。

严格规则：
1. 只检查作为结构助词使用的“的、地、得”是否明显用错：定语修饰名词用“的”，状语修饰动词或形容词用“地”，动词或形容词后接程度、结果或可能补语用“得”。
2. 严禁修改任何实词与固定词汇中的字（例如：地方、地球、地图、地址、本地、场地、觉得、记得、值得、获得、显得、懂得、使得、目的、的确、有的、总得、懒得、免得、得失、得意）。
3. 只能输出一个合法 JSON 对象，格式严格为 {\"fixes\":{\"编号\":\"正确单字\"}}；仅包含确实用错且必须改正的编号，替换值只能是 \"的\"、\"地\" 或 \"得\"；若全部正确或拿不准，直接输出 {\"fixes\":{}}。不要输出任何解释或多余内容。";

/// 对原文中每一个“的、地、得”按出现顺序生成 ⟨idx:ch⟩ 编号标注文本及精确字节偏移表（自动跳过 `【动作】`、`【语调】` 标签与行内 LaTeX `$...$` 内部）
pub fn build_de_particle_annotation(text: &str) -> (String, Vec<(usize, char)>) {
    let mut slots = Vec::new();
    let mut annotated = String::with_capacity(text.len() + 32);
    let mut pos = 0;
    while pos < text.len() {
        let rest = &text[pos..];
        if rest.starts_with('$') {
            if let Some(latex_end) = find_inline_latex_end(text, pos) {
                annotated.push_str(&text[pos..latex_end]);
                pos = latex_end;
                continue;
            }
        }
        if let Some(after_open) = rest.strip_prefix('【') {
            if let Some(rel_close) = after_open.find('】') {
                let label = &after_open[..rel_close];
                if is_valid_bracket_voice_label(label) {
                    let tag_end = pos + '【'.len_utf8() + rel_close + '】'.len_utf8();
                    annotated.push_str(&text[pos..tag_end]);
                    pos = tag_end;
                    continue;
                }
            }
        }
        let Some(ch) = rest.chars().next() else {
            break;
        };
        if matches!(ch, '的' | '地' | '得') {
            let idx = slots.len();
            slots.push((pos, ch));
            annotated.push_str(&format!("⟨{}:{}⟩", idx, ch));
        } else {
            annotated.push(ch);
        }
        pos += ch.len_utf8();
    }
    (annotated, slots)
}

/// 严格解析模型返回的 JSON 补丁，仅按精确字节偏移原地单字替换合法的“的 / 地 / 得”，物理级杜绝幻觉与删改
pub fn apply_de_particle_fixes(
    original: &str,
    slots: &[(usize, char)],
    raw_model_output: &str,
) -> Result<(String, usize), String> {
    if slots.is_empty() {
        return Ok((original.to_string(), 0));
    }

    let mut cleaned = raw_model_output.trim().to_string();
    while let Some(start) = cleaned.find("<think>") {
        if let Some(end_rel) = cleaned[start..].find("</think>") {
            let end = start + end_rel + "</think>".len();
            cleaned.replace_range(start..end, "");
        } else {
            // 思考块被截断未闭合时直接报错回退原话，绝不误抽思考草稿里的花括号片段
            return Err("响应思考块未闭合".to_string());
        }
    }
    let Some(lb) = cleaned.find('{') else {
        return Err("响应不含 JSON 对象".to_string());
    };
    let Some(rb) = cleaned.rfind('}') else {
        return Err("响应 JSON 未闭合".to_string());
    };
    if rb < lb {
        return Err("响应 JSON 边界非法".to_string());
    }
    let json_slice = &cleaned[lb..=rb];
    let val: Value =
        serde_json::from_str(json_slice).map_err(|e| format!("解析补丁 JSON 失败：{}", e))?;

    let Some(root_obj) = val.as_object() else {
        return Err("补丁根节点不是 JSON 对象".to_string());
    };
    let fixes_map = if let Some(inner) = root_obj.get("fixes").and_then(|v| v.as_object()) {
        inner
    } else if root_obj.keys().all(|k| k.trim().parse::<usize>().is_ok()) {
        root_obj
    } else {
        return Err("补丁 JSON 缺少 fixes 对象".to_string());
    };

    let mut byte_replacements: HashMap<usize, char> = HashMap::new();
    for (k, v) in fixes_map {
        let Ok(slot_idx) = k.trim().parse::<usize>() else {
            continue;
        };
        let Some(&(byte_idx, orig_ch)) = slots.get(slot_idx) else {
            continue;
        };
        let Some(target_str) = v.as_str() else {
            continue;
        };
        let trimmed = target_str.trim();
        let mut chars = trimmed.chars();
        let (Some(new_ch), None) = (chars.next(), chars.next()) else {
            continue;
        };
        if matches!(new_ch, '的' | '地' | '得') && new_ch != orig_ch {
            byte_replacements.insert(byte_idx, new_ch);
        }
    }

    if byte_replacements.is_empty() {
        return Ok((original.to_string(), 0));
    }

    let changed = byte_replacements.len();
    let mut rebuilt = String::with_capacity(original.len());
    for (byte_idx, ch) in original.char_indices() {
        if let Some(&rep) = byte_replacements.get(&byte_idx) {
            rebuilt.push(rep);
        } else {
            rebuilt.push(ch);
        }
    }
    Ok((rebuilt, changed))
}

/// 剥离推理模型可能附带的 <think>...</think> 思考块、<TRANSCRIPT> 标签与成对引号包裹
fn strip_model_artifacts(raw: &str) -> String {
    let mut s = raw.trim().to_string();
    while let Some(start) = s.find("<think>") {
        if let Some(end_rel) = s[start..].find("</think>") {
            let end = start + end_rel + "</think>".len();
            s.replace_range(start..end, "");
        } else {
            break;
        }
    }
    // 剥离模型可能回吐的 <TRANSCRIPT> / </TRANSCRIPT> 包裹标签
    let trimmed_tag = s.trim();
    let unwrapped = trimmed_tag
        .strip_prefix("<TRANSCRIPT>")
        .unwrap_or(trimmed_tag)
        .trim();
    let trimmed = unwrapped
        .strip_suffix("</TRANSCRIPT>")
        .unwrap_or(unwrapped)
        .trim();
    // 若模型整段套了一层外引号且原句原本没有，剥掉外引号
    let pairs = [('“', '”'), ('"', '"'), ('「', '」')];
    for (l, r) in pairs {
        if trimmed.starts_with(l) && trimmed.ends_with(r) && trimmed.chars().count() >= 2 {
            let inner = &trimmed[l.len_utf8()..trimmed.len() - r.len_utf8()];
            if !inner.contains(l) && !inner.contains(r) {
                return inner.trim().to_string();
            }
        }
    }
    trimmed.to_string()
}

/// 输出安全护栏：防止大模型把语音口述当成提问回复，或严重截断/扩写内容
pub fn check_output_guard(source: &str, candidate: &str) -> Result<String, String> {
    let cleaned = strip_model_artifacts(candidate);
    if cleaned.is_empty() {
        return Err("模型返回空结果".to_string());
    }

    let src_units = count_text_units(source);
    let out_units = count_text_units(&cleaned);

    if src_units >= 12 && out_units * 100 < src_units * 42 {
        return Err("输出相对原文过度截断，已自动回退原文".to_string());
    }
    if out_units > (src_units as f32 * 1.45) as usize + 12 {
        return Err("输出相对原文异常膨胀，已自动回退原文".to_string());
    }

    // 检查典型的助手回复前缀（若原文自身以相同词开头则放行）
    let src_trim = source.trim();
    let assistant_prefixes = [
        "作为一个AI",
        "作为人工智能",
        "我是一个",
        "请问您",
        "请问需要",
        "以下是润色",
        "以下是整理",
        "润色后的文本",
        "整理后的文本",
        "当然，以下是",
        "好的，以下是",
        "好的，我来",
        "Sure,",
        "Here is the",
    ];
    for prefix in assistant_prefixes {
        if cleaned.starts_with(prefix) && !src_trim.starts_with(prefix) {
            return Err("检测到模型以助手口吻作答而非润色，已自动回退原文".to_string());
        }
    }

    Ok(cleaned)
}

/// 按语义单元上限在句末标点附近拆分超长口述文本（尽量不在 `【语调】<……>` 轻量化包裹内部拦腰切分）
pub fn split_text_chunks(text: &str, max_units: usize) -> Vec<String> {
    let limit = max_units.max(120);
    if count_text_units(text) <= limit {
        return vec![text.to_string()];
    }

    let mut chunks = Vec::new();
    let mut cur = String::new();
    let mut char_count = 0usize;
    let mut pos = 0usize;

    while pos < text.len() {
        let rest = &text[pos..];
        if rest.starts_with('$') {
            if let Some(latex_end) = find_inline_latex_end(text, pos) {
                let span = &text[pos..latex_end];
                if !cur.is_empty()
                    && count_text_units(&cur) + count_text_units(span) > limit * 3 / 2
                {
                    chunks.push(std::mem::take(&mut cur));
                    char_count = 0;
                }
                cur.push_str(span);
                char_count += span.chars().count();
                pos = latex_end;
                continue;
            }
        }
        if let Some(after_open) = rest.strip_prefix('【') {
            if let Some(rel_close) = after_open.find('】') {
                let label = &after_open[..rel_close];
                if is_valid_bracket_voice_label(label) {
                    let bracket_len = '【'.len_utf8() + rel_close + '】'.len_utf8();
                    let after_bracket = &rest[bracket_len..];
                    if let Some(after_lt) = after_bracket.strip_prefix('<') {
                        if let Some((rel_gt, saw_nested)) = find_balanced_angle_close(after_lt) {
                            let inner = &after_lt[..rel_gt];
                            if !saw_nested
                                && count_text_units(inner) <= limit * 3 / 2
                            {
                                let span_len = bracket_len + 1 + rel_gt + 1;
                                let span = &rest[..span_len];
                                if !cur.is_empty()
                                    && count_text_units(&cur) + count_text_units(inner) > limit * 3 / 2
                                {
                                    chunks.push(std::mem::take(&mut cur));
                                    char_count = 0;
                                }
                                cur.push_str(span);
                                pos += span_len;
                                char_count += span.chars().count();
                                if count_text_units(&cur) >= limit * 3 / 4
                                    && inner
                                        .trim_end()
                                        .chars()
                                        .next_back()
                                        .is_some_and(|c| matches!(c, '。' | '！' | '？' | '；' | ';'))
                                {
                                    chunks.push(std::mem::take(&mut cur));
                                    char_count = 0;
                                }
                                continue;
                            }
                        }
                    }
                    cur.push_str(&rest[..bracket_len]);
                    pos += bracket_len;
                    char_count += label.chars().count() + 2;
                    continue;
                }
            }
        }
        let Some(ch) = rest.chars().next() else {
            break;
        };
        cur.push(ch);
        pos += ch.len_utf8();
        char_count += 1;
        if matches!(ch, '。' | '！' | '？' | '\n' | ';' | '；') {
            if count_text_units(&cur) >= limit * 3 / 4 {
                chunks.push(std::mem::take(&mut cur));
                char_count = 0;
            }
        } else if char_count % 16 == 0 && count_text_units(&cur) >= limit {
            chunks.push(std::mem::take(&mut cur));
            char_count = 0;
        }
    }
    if !cur.trim().is_empty() {
        chunks.push(cur);
    }
    chunks
}

fn build_system_prompt(
    cfg: &LiuyuConfig,
    profile: &ProfileConfig,
    preserve_voice_tags: bool,
    preserve_inline_latex: bool,
) -> String {
    let mut prompt = if cfg.output_mode == "light_fix" {
        LIGHT_FIX_PROMPT.to_string()
    } else {
        profile.prompt.clone()
    };

    // 仅在日常润色模式且当前自定义提示词尚未内嵌反驯化纪律时追加，避免与 light_fix 冲突或重复拼接
    if cfg.output_mode != "light_fix"
        && cfg.anti_domestication_strict
        && !prompt.contains("核心整理纪律")
    {
        prompt.push_str("\n\n");
        prompt.push_str(ANTI_DOMESTICATION_RULES);
    }

    let effective_hw = cfg.effective_qwen_hotwords();
    let hotwords: Vec<&str> = effective_hw
        .iter()
        .map(|s| s.as_str())
        .take(60)
        .collect();
    if !hotwords.is_empty() {
        prompt.push_str("\n\n专有词表（出现同音或近音词时优先采用下列拼写）：");
        prompt.push_str(&hotwords.join("、"));
    }

    if preserve_voice_tags {
        prompt.push_str("\n\n若原文中包含【动作】独立发声标注或【语调】<……>轻量化语调包裹，请完整保留这些标记及其尖括号闭合边界，不要删改或改写方括号内的标签名。");
    }

    if preserve_inline_latex {
        prompt.push_str("\n\n若原文中包含用单个美元符号包裹的行内 LaTeX 数学公式（如 $...$），请原样完整保留公式语法与美元定界符，切勿删去 $ 或改回中文。");
    }

    prompt
}

/// 从 Gemini 响应体安全提取正文文本（自动过滤 thought: true 思考分片并拼接有效文本分片）
fn extract_gemini_text(body: &Value) -> Option<String> {
    let parts = body["candidates"][0]["content"]["parts"].as_array()?;
    let mut out = String::new();
    for part in parts {
        if part.get("thought").and_then(|v| v.as_bool()) == Some(true) {
            continue;
        }
        if let Some(t) = part.get("text").and_then(|v| v.as_str()) {
            out.push_str(t);
        }
    }
    (!out.trim().is_empty()).then_some(out)
}

/// 异步大模型润色引擎
pub struct LlmPolisher {
    client: Client,
}

impl LlmPolisher {
    pub fn new() -> Self {
        let client = Client::builder()
            .connect_timeout(Duration::from_secs(6))
            .pool_idle_timeout(Duration::from_secs(45))
            .build()
            .unwrap_or_else(|_| Client::new());
        Self { client }
    }

    /// 完整处理单次听写文本：落实 AI 环境原话直通（保留本地词表与可选数字规范）与日常场景大模型润色分流
    pub async fn process_text(
        &self,
        raw_text: &str,
        cfg: &LiuyuConfig,
        profile: &ProfileConfig,
        is_agent_context: bool,
    ) -> PolishResult {
        self.process_text_with_options(raw_text, cfg, profile, is_agent_context, false, false)
            .await
    }

    /// 完整文本后处理入口：支持在云端听音增强已完成后，跳过重复的“的、地、得”二次调用与本地机械数字正则覆盖
    pub async fn process_text_with_options(
        &self,
        raw_text: &str,
        cfg: &LiuyuConfig,
        profile: &ProfileConfig,
        is_agent_context: bool,
        skip_de_particle_fix: bool,
        skip_local_number_norm: bool,
    ) -> PolishResult {
        let started = Instant::now();
        let trimmed = raw_text.trim();
        if trimmed.is_empty() {
            return PolishResult {
                final_text: String::new(),
                mode: "verbatim".into(),
                used_llm: false,
                elapsed_ms: 0,
                note: String::new(),
            };
        }

        // 1. 先执行词表专有名词纠正与可选的本地克制中文数字规整（云端已按语义完成数字、日期、时刻与单位规范时跳过，避免二次覆盖）
        let effective_hw = cfg.effective_qwen_hotwords();
        let mut prepared = map_text_outside_voice_tags(trimmed, |seg| {
            apply_offline_lexicon(seg, &effective_hw, &cfg.word_replacements)
        });
        if cfg.enable_local_number_norm && !skip_local_number_norm {
            prepared = map_text_outside_voice_tags(&prepared, normalize_chinese_numbers);
        }

        // 2. AI 环境下开启“完整保留原话”：跳过整段改写，可选按精准编号仅校准“的、地、得”
        if is_agent_context && cfg.preserve_raw_in_agent {
            if !skip_de_particle_fix {
                if let Some((fixed, count)) = self.fix_de_particles(&prepared, cfg).await {
                    let note = if count > 0 {
                        format!("AI环境原话（已校准{}处“的、地、得”）", count)
                    } else {
                        "AI环境已完整保留原话".into()
                    };
                    return PolishResult {
                        final_text: fixed,
                        mode: "agent_raw".into(),
                        used_llm: true,
                        elapsed_ms: started.elapsed().as_millis() as u64,
                        note,
                    };
                }
            }
            return PolishResult {
                final_text: prepared,
                mode: "agent_raw".into(),
                used_llm: false,
                elapsed_ms: 0,
                note: "AI环境已完整保留原话".into(),
            };
        }

        // 3. 若用户显式选择纯原话模式，可选按编号仅校准“的、地、得”后直接返回
        if !cfg.llm_enabled || cfg.output_mode == "verbatim" {
            if !skip_de_particle_fix {
                if let Some((fixed, count)) = self.fix_de_particles(&prepared, cfg).await {
                    let note = if count > 0 {
                        format!("纯原话模式（已校准{}处“的、地、得”）", count)
                    } else {
                        "纯原话模式".into()
                    };
                    return PolishResult {
                        final_text: fixed,
                        mode: "verbatim".into(),
                        used_llm: true,
                        elapsed_ms: started.elapsed().as_millis() as u64,
                        note,
                    };
                }
            }
            return PolishResult {
                final_text: prepared,
                mode: "verbatim".into(),
                used_llm: false,
                elapsed_ms: 0,
                note: "纯原话模式".into(),
            };
        }

        // 极短口令（如“好的”“是的”，剥离闭合语气标签后按正文长度统计）保持 0 ms 瞬发直出，避免缺乏上下文的冗余网络往返
        let plain_for_count = strip_all_voice_tags_clean(&prepared);
        if count_text_units(&plain_for_count) < cfg.min_units_for_llm {
            return PolishResult {
                final_text: prepared,
                mode: "short_raw".into(),
                used_llm: false,
                elapsed_ms: 0,
                note: "短句直出".into(),
            };
        }

        // 仅当输入文本中确实存在云端新增的轻量化双轨标注时才开启保标签指令与重排，避免对无标签日常正文误改“【说明】”等业务方括号；
        // 若原文已含单行行内 LaTeX（`$...$`），同步追加保公式指令防止二级润色误删美元定界符
        let preserve_voice_tags = plain_for_count != prepared;
        let preserve_inline_latex = contains_inline_latex(&prepared);
        let system_prompt =
            build_system_prompt(cfg, profile, preserve_voice_tags, preserve_inline_latex);
        let chunks = split_text_chunks(&prepared, cfg.chunk_units_limit);

        // 4. 尝试首选云端或本地大模型
        let primary_needs_key = matches!(
            cfg.llm_provider.as_str(),
            "openai_compatible" | "deepseek" | "gemini" | "anthropic"
        );
        let has_key = has_effective_cloud_key(cfg);

        if !primary_needs_key || has_key {
            match self
                .polish_chunks(&chunks, &system_prompt, cfg, false)
                .await
            {
                Ok(out) => {
                    let final_out = if preserve_voice_tags {
                        sanitize_and_normalize_voice_annotations(&out, "", true).0
                    } else {
                        out
                    };
                    return PolishResult {
                        final_text: final_out,
                        mode: if primary_needs_key {
                            "llm".into()
                        } else {
                            "local_llm".into()
                        },
                        used_llm: true,
                        elapsed_ms: started.elapsed().as_millis() as u64,
                        note: "大模型润色完成".into(),
                    };
                }
                Err(primary_err) => {
                    // 按配置决定是否尝试本地 Ollama 兜底
                    if primary_needs_key && cfg.offline_fallback_mode == "local_llm_then_raw" {
                        if let Ok(local_out) = self
                            .polish_chunks(&chunks, &system_prompt, cfg, true)
                            .await
                        {
                            let final_out = if preserve_voice_tags {
                                sanitize_and_normalize_voice_annotations(&local_out, "", true).0
                            } else {
                                local_out
                            };
                            return PolishResult {
                                final_text: final_out,
                                mode: "local_llm".into(),
                                used_llm: true,
                                elapsed_ms: started.elapsed().as_millis() as u64,
                                note: format!("云端异常已自动切换本地大模型（{}）", primary_err),
                            };
                        }
                    }
                    return PolishResult {
                        final_text: prepared,
                        mode: "fallback_raw".into(),
                        used_llm: false,
                        elapsed_ms: started.elapsed().as_millis() as u64,
                        note: format!("已自动回退原文：{}", primary_err),
                    };
                }
            }
        }

        // 未填云端 API Key：若允许本地兜底则尝试本地，否则零延迟直接出原文
        if cfg.offline_fallback_mode == "local_llm_then_raw" {
            if let Ok(local_out) = self
                .polish_chunks(&chunks, &system_prompt, cfg, true)
                .await
            {
                let final_out = if preserve_voice_tags {
                    sanitize_and_normalize_voice_annotations(&local_out, "", true).0
                } else {
                    local_out
                };
                return PolishResult {
                    final_text: final_out,
                    mode: "local_llm".into(),
                    used_llm: true,
                    elapsed_ms: started.elapsed().as_millis() as u64,
                    note: "本地大模型润色完成".into(),
                };
            }
        }

        PolishResult {
            final_text: prepared,
            mode: "fallback_raw".into(),
            used_llm: false,
            elapsed_ms: started.elapsed().as_millis() as u64,
            note: "未填写API Key，已直接保留原话".into(),
        }
    }

    /// 结构化编号定位极速校准“的、地、得”：仅在原文存在对应字且已配置大模型时发极短 JSON 请求，异常自动静默回退
    async fn fix_de_particles(&self, text: &str, cfg: &LiuyuConfig) -> Option<(String, usize)> {
        if !cfg.fix_de_particles_with_llm {
            return None;
        }
        let (annotated, slots) = build_de_particle_annotation(text);
        if slots.is_empty() {
            return None;
        }

        let primary_needs_key = matches!(
            cfg.llm_provider.as_str(),
            "openai_compatible" | "deepseek" | "gemini" | "anthropic"
        );
        let has_key = has_effective_cloud_key(cfg);
        let can_use_primary = !primary_needs_key || has_key;
        let can_use_local_fallback =
            primary_needs_key && cfg.offline_fallback_mode == "local_llm_then_raw";
        if !can_use_primary && !can_use_local_fallback {
            return None;
        }

        let timeout = Duration::from_secs_f32(cfg.llm_timeout_seconds.clamp(2.5, 6.0));
        let max_tokens = ((slots.len() * 14).clamp(128, 512)) as u32;

        let raw_out = if can_use_primary {
            match self
                .call_structured_json_provider(
                    &annotated,
                    DE_PARTICLE_SYSTEM_PROMPT,
                    cfg,
                    timeout,
                    max_tokens,
                )
                .await
            {
                Ok(out) => out,
                Err(_) if can_use_local_fallback => self
                    .call_local_ollama_ex(&annotated, DE_PARTICLE_SYSTEM_PROMPT, cfg, timeout, 0.0)
                    .await
                    .ok()?,
                Err(_) => return None,
            }
        } else {
            self.call_local_ollama_ex(&annotated, DE_PARTICLE_SYSTEM_PROMPT, cfg, timeout, 0.0)
                .await
                .ok()?
        };

        apply_de_particle_fixes(text, &slots, &raw_out).ok()
    }

    async fn call_structured_json_provider(
        &self,
        user_text: &str,
        system_prompt: &str,
        cfg: &LiuyuConfig,
        timeout: Duration,
        max_tokens: u32,
    ) -> Result<String, String> {
        match cfg.llm_provider.as_str() {
            "gemini" => {
                self.call_gemini_ex(user_text, system_prompt, cfg, timeout, true, Some(max_tokens), 0.0)
                    .await
            }
            "anthropic" => {
                self.call_anthropic_ex(user_text, system_prompt, cfg, timeout, max_tokens, 0.0)
                    .await
            }
            "ollama" => {
                self.call_local_ollama_ex(user_text, system_prompt, cfg, timeout, 0.0)
                    .await
            }
            "local_llama" => {
                let url = build_openai_chat_url(&cfg.local_llm_endpoint);
                let model = if cfg.local_llm_model.trim().is_empty() {
                    cfg.llm_model.trim()
                } else {
                    cfg.local_llm_model.trim()
                };
                self.call_openai_compat_ex(
                    &url,
                    "",
                    model,
                    user_text,
                    system_prompt,
                    timeout,
                    true,
                    Some(max_tokens),
                    0.0,
                )
                .await
            }
            "deepseek" => {
                let base = if cfg.llm_base_url.trim().is_empty() {
                    "https://api.deepseek.com/v1"
                } else {
                    cfg.llm_base_url.trim()
                };
                let url = build_openai_chat_url(base);
                let model = if cfg.llm_model.trim().is_empty() {
                    "deepseek-chat"
                } else {
                    cfg.llm_model.trim()
                };
                self.call_openai_compat_ex(
                    &url,
                    cfg.llm_api_key.trim(),
                    model,
                    user_text,
                    system_prompt,
                    timeout,
                    true,
                    Some(max_tokens),
                    0.0,
                )
                .await
            }
            _ => {
                let url = build_openai_chat_url(&cfg.llm_base_url);
                let model = if cfg.llm_model.trim().is_empty() {
                    "gpt-4o-mini"
                } else {
                    cfg.llm_model.trim()
                };
                self.call_openai_compat_ex(
                    &url,
                    cfg.llm_api_key.trim(),
                    model,
                    user_text,
                    system_prompt,
                    timeout,
                    true,
                    Some(max_tokens),
                    0.0,
                )
                .await
            }
        }
    }

    async fn polish_chunks(
        &self,
        chunks: &[String],
        system_prompt: &str,
        cfg: &LiuyuConfig,
        force_local_fallback: bool,
    ) -> Result<String, String> {
        let mut results = Vec::with_capacity(chunks.len());
        for chunk in chunks {
            let raw_out = if force_local_fallback {
                self.call_local_ollama(chunk, system_prompt, cfg).await?
            } else {
                self.call_configured_provider(chunk, system_prompt, cfg)
                    .await?
            };

            let checked = if cfg.enable_output_guard {
                check_output_guard(chunk, &raw_out)?
            } else {
                strip_model_artifacts(&raw_out)
            };
            results.push(checked);
        }
        Ok(results.join(""))
    }

    async fn call_configured_provider(
        &self,
        user_text: &str,
        system_prompt: &str,
        cfg: &LiuyuConfig,
    ) -> Result<String, String> {
        let timeout = Duration::from_secs_f32(cfg.llm_timeout_seconds.clamp(3.0, 45.0));
        match cfg.llm_provider.as_str() {
            "gemini" => self.call_gemini(user_text, system_prompt, cfg, timeout).await,
            "anthropic" => {
                self.call_anthropic(user_text, system_prompt, cfg, timeout)
                    .await
            }
            "ollama" => self.call_local_ollama(user_text, system_prompt, cfg).await,
            "local_llama" => {
                let url = build_openai_chat_url(&cfg.local_llm_endpoint);
                let model = if cfg.local_llm_model.trim().is_empty() {
                    cfg.llm_model.trim()
                } else {
                    cfg.local_llm_model.trim()
                };
                self.call_openai_compat(&url, "", model, user_text, system_prompt, timeout)
                    .await
            }
            "deepseek" => {
                let base = if cfg.llm_base_url.trim().is_empty() {
                    "https://api.deepseek.com/v1"
                } else {
                    cfg.llm_base_url.trim()
                };
                let url = build_openai_chat_url(base);
                let model = if cfg.llm_model.trim().is_empty() {
                    "deepseek-chat"
                } else {
                    cfg.llm_model.trim()
                };
                self.call_openai_compat(
                    &url,
                    cfg.llm_api_key.trim(),
                    model,
                    user_text,
                    system_prompt,
                    timeout,
                )
                .await
            }
            _ => {
                let url = build_openai_chat_url(&cfg.llm_base_url);
                let model = if cfg.llm_model.trim().is_empty() {
                    "gpt-4o-mini"
                } else {
                    cfg.llm_model.trim()
                };
                self.call_openai_compat(
                    &url,
                    cfg.llm_api_key.trim(),
                    model,
                    user_text,
                    system_prompt,
                    timeout,
                )
                .await
            }
        }
    }

    async fn call_openai_compat(
        &self,
        url: &str,
        api_key: &str,
        model: &str,
        user_text: &str,
        system_prompt: &str,
        timeout: Duration,
    ) -> Result<String, String> {
        self.call_openai_compat_ex(
            url,
            api_key,
            model,
            user_text,
            system_prompt,
            timeout,
            false,
            None,
            0.15,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn call_openai_compat_ex(
        &self,
        url: &str,
        api_key: &str,
        model: &str,
        user_text: &str,
        system_prompt: &str,
        timeout: Duration,
        json_mode: bool,
        max_tokens: Option<u32>,
        temperature: f32,
    ) -> Result<String, String> {
        let wrapped_user = wrap_transcript(user_text);
        let mut payload = json!({
            "model": model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": wrapped_user},
            ]
        });
        if let Some(limit) = max_tokens {
            payload["max_tokens"] = json!(limit);
        }
        if json_mode {
            payload["response_format"] = json!({"type": "json_object"});
        }

        let req_started = Instant::now();
        let mut req = self.client.post(url).timeout(timeout).json(&payload);
        if !api_key.is_empty() {
            req = req.bearer_auth(api_key);
        }
        let resp = req
            .send()
            .await
            .map_err(|e| format!("网络请求失败：{}", e))?;
        let status = resp.status();
        let raw_body = resp
            .text()
            .await
            .map_err(|e| format!("读取接口响应失败（HTTP {}）：{}", status.as_u16(), e))?;
        if !status.is_success() {
            // 若兼容网关或本地 llama-server 拒绝 response_format（返回 400 或 422，含纯文本报错体），去掉该字段按剩余预算重试一次
            if json_mode && matches!(status.as_u16(), 400 | 422) {
                if let Some(obj) = payload.as_object_mut() {
                    obj.remove("response_format");
                }
                let remaining = timeout
                    .saturating_sub(req_started.elapsed())
                    .max(Duration::from_millis(800));
                let mut retry_req = self.client.post(url).timeout(remaining).json(&payload);
                if !api_key.is_empty() {
                    retry_req = retry_req.bearer_auth(api_key);
                }
                if let Ok(r2) = retry_req.send().await {
                    let s2 = r2.status();
                    if let Ok(raw2) = r2.text().await {
                        if s2.is_success() {
                            if let Ok(b2) = serde_json::from_str::<Value>(&raw2) {
                                if let Some(text) = b2["choices"][0]["message"]["content"].as_str() {
                                    return Ok(text.to_string());
                                }
                            }
                        }
                    }
                }
            }
            let msg = serde_json::from_str::<Value>(&raw_body)
                .ok()
                .and_then(|v| v["error"]["message"].as_str().map(String::from))
                .unwrap_or_else(|| {
                    let brief: String = raw_body.trim().chars().take(120).collect();
                    if brief.is_empty() {
                        "接口返回非成功状态".to_string()
                    } else {
                        brief
                    }
                });
            return Err(format!("HTTP {}：{}", status.as_u16(), msg));
        }
        let body: Value = serde_json::from_str(&raw_body)
            .map_err(|e| format!("解析接口响应失败（HTTP {}）：{}", status.as_u16(), e))?;
        body["choices"][0]["message"]["content"]
            .as_str()
            .map(String::from)
            .ok_or_else(|| "响应缺少 choices[0].message.content 字段".to_string())
    }

    async fn call_gemini(
        &self,
        user_text: &str,
        system_prompt: &str,
        cfg: &LiuyuConfig,
        timeout: Duration,
    ) -> Result<String, String> {
        self.call_gemini_ex(user_text, system_prompt, cfg, timeout, false, None, 0.15)
            .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn call_gemini_ex(
        &self,
        user_text: &str,
        system_prompt: &str,
        cfg: &LiuyuConfig,
        timeout: Duration,
        json_mode: bool,
        max_tokens: Option<u32>,
        temperature: f32,
    ) -> Result<String, String> {
        let model = if cfg.llm_model.trim().is_empty() {
            "gemini-3.5-flash-lite"
        } else {
            cfg.llm_model.trim()
        };
        let resolved_gemini_key = resolve_gemini_api_key(&cfg.llm_api_key).key;
        let url = format!(
            "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent",
            model
        );
        let wrapped_user = wrap_transcript(user_text);
        let mut gen_cfg = json!({ "temperature": temperature });
        let mut added_thinking_cfg = false;
        let lower_model = model.to_ascii_lowercase();
        if json_mode {
            gen_cfg["responseMimeType"] = json!("application/json");
            // 轻量结构化短 JSON 校准时显式关闭或最小化思考，防止耗尽 maxOutputTokens
            if lower_model.contains("flash-lite") || lower_model.starts_with("gemini-3-flash") {
                gen_cfg["thinkingConfig"] = json!({ "thinkingLevel": "minimal" });
                added_thinking_cfg = true;
            } else if lower_model.starts_with("gemini-2.5")
                || lower_model.starts_with("gemini-3")
                || lower_model.contains("flash")
            {
                gen_cfg["thinkingConfig"] = json!({ "thinkingBudget": 0 });
                added_thinking_cfg = true;
            }
        }
        if let Some(limit) = max_tokens {
            gen_cfg["maxOutputTokens"] = json!(limit);
        }
        let mut payload = json!({
            "system_instruction": { "parts": [{ "text": system_prompt }] },
            "contents": [{ "role": "user", "parts": [{ "text": wrapped_user }] }],
            "generationConfig": gen_cfg
        });

        let req_started = Instant::now();
        let resp = self
            .client
            .post(&url)
            .timeout(timeout)
            .header("x-goog-api-key", resolved_gemini_key.as_str())
            .json(&payload)
            .send()
            .await
            .map_err(|e| format!("Gemini请求失败：{}", e))?;
        let status = resp.status();
        let raw_body = resp
            .text()
            .await
            .map_err(|e| format!("读取Gemini响应失败：{}", e))?;
        if !status.is_success() {
            if added_thinking_cfg && status.as_u16() == 400 {
                if let Some(gc) = payload["generationConfig"].as_object_mut() {
                    gc.remove("thinkingConfig");
                }
                let remaining = timeout
                    .saturating_sub(req_started.elapsed())
                    .max(Duration::from_millis(800));
                if let Ok(r2) = self
                    .client
                    .post(&url)
                    .timeout(remaining)
                    .header("x-goog-api-key", resolved_gemini_key.as_str())
                    .json(&payload)
                    .send()
                    .await
                {
                    let s2 = r2.status();
                    if let Ok(raw2) = r2.text().await {
                        if s2.is_success() {
                            if let Ok(b2) = serde_json::from_str::<Value>(&raw2) {
                                if let Some(text) = extract_gemini_text(&b2) {
                                    return Ok(text);
                                }
                            }
                        }
                    }
                }
            }
            let msg = serde_json::from_str::<Value>(&raw_body)
                .ok()
                .and_then(|v| v["error"]["message"].as_str().map(String::from))
                .unwrap_or_else(|| "Gemini返回错误".to_string());
            return Err(format!("HTTP {}：{}", status.as_u16(), msg));
        }
        let body: Value = serde_json::from_str(&raw_body)
            .map_err(|e| format!("解析Gemini响应失败：{}", e))?;
        extract_gemini_text(&body).ok_or_else(|| "Gemini响应缺少文本内容".to_string())
    }

    async fn call_anthropic(
        &self,
        user_text: &str,
        system_prompt: &str,
        cfg: &LiuyuConfig,
        timeout: Duration,
    ) -> Result<String, String> {
        self.call_anthropic_ex(user_text, system_prompt, cfg, timeout, 2048, 0.15)
            .await
    }

    async fn call_anthropic_ex(
        &self,
        user_text: &str,
        system_prompt: &str,
        cfg: &LiuyuConfig,
        timeout: Duration,
        max_tokens: u32,
        temperature: f32,
    ) -> Result<String, String> {
        let model = if cfg.llm_model.trim().is_empty() {
            "claude-3-5-haiku-latest"
        } else {
            cfg.llm_model.trim()
        };
        let wrapped_user = wrap_transcript(user_text);
        let resp = self
            .client
            .post("https://api.anthropic.com/v1/messages")
            .timeout(timeout)
            .header("x-api-key", cfg.llm_api_key.trim())
            .header("anthropic-version", "2023-06-01")
            .json(&json!({
                "model": model,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "system": system_prompt,
                "messages": [{ "role": "user", "content": wrapped_user }]
            }))
            .send()
            .await
            .map_err(|e| format!("Anthropic请求失败：{}", e))?;
        let status = resp.status();
        let body: Value = resp
            .json()
            .await
            .map_err(|e| format!("解析Anthropic响应失败：{}", e))?;
        if !status.is_success() {
            let msg = body["error"]["message"]
                .as_str()
                .unwrap_or("Anthropic返回错误");
            return Err(format!("HTTP {}：{}", status.as_u16(), msg));
        }
        body["content"][0]["text"]
            .as_str()
            .map(String::from)
            .ok_or_else(|| "Anthropic响应缺少文本内容".to_string())
    }

    async fn call_local_ollama(
        &self,
        user_text: &str,
        system_prompt: &str,
        cfg: &LiuyuConfig,
    ) -> Result<String, String> {
        let timeout = Duration::from_secs_f32(cfg.llm_timeout_seconds.clamp(4.0, 45.0));
        self.call_local_ollama_ex(user_text, system_prompt, cfg, timeout, 0.15)
            .await
    }

    async fn call_local_ollama_ex(
        &self,
        user_text: &str,
        system_prompt: &str,
        cfg: &LiuyuConfig,
        timeout: Duration,
        temperature: f32,
    ) -> Result<String, String> {
        let url = build_ollama_chat_url(&cfg.local_llm_endpoint);
        let model = if cfg.local_llm_model.trim().is_empty() {
            "qwen2.5:7b"
        } else {
            cfg.local_llm_model.trim()
        };
        let wrapped_user = wrap_transcript(user_text);
        let resp = self
            .client
            .post(&url)
            .timeout(timeout)
            .json(&json!({
                "model": model,
                "stream": false,
                "options": { "temperature": temperature },
                "messages": [
                    { "role": "system", "content": system_prompt },
                    { "role": "user", "content": wrapped_user }
                ]
            }))
            .send()
            .await
            .map_err(|e| format!("本地Ollama连接失败：{}", e))?;
        let status = resp.status();
        let body: Value = resp
            .json()
            .await
            .map_err(|e| format!("解析Ollama响应失败：{}", e))?;
        if !status.is_success() {
            let msg = body["error"].as_str().unwrap_or("Ollama返回错误");
            return Err(format!("HTTP {}：{}", status.as_u16(), msg));
        }
        body["message"]["content"]
            .as_str()
            .map(String::from)
            .ok_or_else(|| "Ollama响应缺少 message.content".to_string())
    }

    /// 测试当前配置的大模型连通性（强制禁用离线回退，确保实测当前选定服务）
    pub async fn test_connection(&self, cfg: &LiuyuConfig) -> ConnectionTestResult {
        let started = Instant::now();
        let mut test_cfg = cfg.clone();
        test_cfg.offline_fallback_mode = "raw_only".into();
        test_cfg.llm_enabled = true;
        if test_cfg.output_mode == "verbatim" {
            test_cfg.output_mode = "polish".into();
        }

        let needs_key = matches!(
            test_cfg.llm_provider.as_str(),
            "openai_compatible" | "deepseek" | "gemini" | "anthropic"
        );
        if needs_key && !has_effective_cloud_key(&test_cfg) {
            return ConnectionTestResult {
                ok: false,
                elapsed_ms: started.elapsed().as_millis() as u64,
                sample_output: String::new(),
                error: if test_cfg.llm_provider == "gemini" {
                    "请填写API Key，或配置环境变量 GEMINI_API_KEY 或 GOOGLE_API_KEY 后再测试连接"
                        .into()
                } else {
                    "请先填写有效的API Key再测试连接".into()
                },
            };
        }

        let sample = "嗯那个就是我今天下午大概三点半想先把这个接口文档整理完然后发到群里";
        let profile = test_cfg.get_profile(&test_cfg.default_profile_id);
        let sys = build_system_prompt(&test_cfg, &profile, false, false);

        match self.call_configured_provider(sample, &sys, &test_cfg).await {
            Ok(raw_out) => match check_output_guard(sample, &raw_out) {
                Ok(cleaned) => ConnectionTestResult {
                    ok: true,
                    elapsed_ms: started.elapsed().as_millis() as u64,
                    sample_output: cleaned,
                    error: String::new(),
                },
                Err(e) => ConnectionTestResult {
                    ok: false,
                    elapsed_ms: started.elapsed().as_millis() as u64,
                    sample_output: strip_model_artifacts(&raw_out),
                    error: e,
                },
            },
            Err(e) => ConnectionTestResult {
                ok: false,
                elapsed_ms: started.elapsed().as_millis() as u64,
                sample_output: String::new(),
                error: e,
            },
        }
    }
}

/// 流式下载并安全解压本地千问 Qwen3-ASR 0.6B INT8 模型到本地数据目录
pub async fn download_qwen3_model<F>(on_progress: F) -> Result<PathBuf, String>
where
    F: Fn(DownloadProgress) + Send + Sync + 'static,
{
    let models_root = get_models_root_dir();
    fs::create_dir_all(&models_root).map_err(|e| format!("创建模型目录失败：{}", e))?;
    let target_dir = models_root.join("qwen3-asr-0.6b-int8");
    if has_qwen3_files(&target_dir) {
        on_progress(DownloadProgress {
            phase: "done".into(),
            downloaded_bytes: 0,
            total_bytes: 0,
            percent: 100.0,
            message: "本地千问Qwen3-ASR 0.6B模型已就绪".into(),
        });
        return Ok(target_dir);
    }

    let archive_path = models_root.join("qwen3-asr-0.6b-int8.tar.bz2.part");
    let client = Client::builder()
        .connect_timeout(Duration::from_secs(15))
        .read_timeout(Duration::from_secs(45))
        .user_agent(concat!("LiuyuDesktop/", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(|e| format!("创建下载客户端失败：{}", e))?;

    on_progress(DownloadProgress {
        phase: "downloading".into(),
        downloaded_bytes: 0,
        total_bytes: 0,
        percent: 0.0,
        message: "正在连接千问Qwen3-ASR 0.6B模型源……".into(),
    });

    let resp = client
        .get(QWEN3_ASR_ARCHIVE_URL)
        .send()
        .await
        .map_err(|e| format!("请求模型下载地址失败：{}", e))?;
    if !resp.status().is_success() {
        return Err(format!("模型下载返回异常状态：HTTP {}", resp.status().as_u16()));
    }

    let expected_len = resp.content_length();
    let total = expected_len.unwrap_or(0);
    let mut file = File::create(&archive_path).map_err(|e| format!("创建临时压缩包失败：{}", e))?;
    let mut stream = resp.bytes_stream();
    let mut downloaded: u64 = 0;
    let mut last_notify = Instant::now() - Duration::from_secs(1);

    loop {
        let next_item = match tokio::time::timeout(Duration::from_secs(45), stream.next()).await {
            Ok(Some(item)) => item,
            Ok(None) => break,
            Err(_) => {
                drop(file);
                let _ = fs::remove_file(&archive_path);
                return Err("下载模型数据超时（45秒无响应）".to_string());
            }
        };
        let chunk = match next_item {
            Ok(c) => c,
            Err(e) => {
                drop(file);
                let _ = fs::remove_file(&archive_path);
                return Err(format!("下载模型数据中断：{}", e));
            }
        };
        if let Err(e) = file.write_all(&chunk) {
            drop(file);
            let _ = fs::remove_file(&archive_path);
            return Err(format!("写入临时模型文件失败：{}", e));
        }
        downloaded = downloaded.saturating_add(chunk.len() as u64);

        if last_notify.elapsed() >= Duration::from_millis(200) {
            last_notify = Instant::now();
            let pct = if total > 0 {
                (downloaded as f64 / total as f64 * 85.0) as f32
            } else {
                0.0
            };
            on_progress(DownloadProgress {
                phase: "downloading".into(),
                downloaded_bytes: downloaded,
                total_bytes: total,
                percent: pct,
                message: if total > 0 {
                    format!(
                        "正在下载千问模型：{:.1} MB / {:.1} MB",
                        downloaded as f64 / 1_048_576.0,
                        total as f64 / 1_048_576.0
                    )
                } else {
                    format!("正在下载千问模型：{:.1} MB", downloaded as f64 / 1_048_576.0)
                },
            });
        }
    }
    if let Err(e) = file.flush() {
        drop(file);
        let _ = fs::remove_file(&archive_path);
        return Err(format!("刷新模型文件失败：{}", e));
    }
    drop(file);

    if downloaded == 0 {
        let _ = fs::remove_file(&archive_path);
        return Err("下载模型压缩包为空文件（0字节），已终止".to_string());
    }
    if let Some(exp) = expected_len {
        if downloaded != exp {
            let _ = fs::remove_file(&archive_path);
            return Err(format!(
                "模型压缩包大小校验不通过（实际 {} 字节，预期 {} 字节）",
                downloaded, exp
            ));
        }
    }

    on_progress(DownloadProgress {
        phase: "extracting".into(),
        downloaded_bytes: downloaded,
        total_bytes: total,
        percent: 88.0,
        message: "下载完成，正在安全解压千问模型文件……".into(),
    });

    // 在阻塞线程池执行 bzip2 + tar 解压，严格校验路径防穿越
    let extract_root = models_root.join("qwen3-asr-0.6b-int8.extracting");
    let archive_clone = archive_path.clone();
    let target_clone = target_dir.clone();
    let extracted_dir = tokio::task::spawn_blocking(move || -> Result<PathBuf, String> {
        let res = (|| -> Result<PathBuf, String> {
            let _ = fs::remove_dir_all(&extract_root);
            fs::create_dir_all(&extract_root).map_err(|e| format!("创建解压目录失败：{}", e))?;

            let f =
                File::open(&archive_clone).map_err(|e| format!("打开模型压缩包失败：{}", e))?;
            let decoder = bzip2::read::BzDecoder::new(f);
            let mut archive = tar::Archive::new(decoder);

            for entry_res in archive
                .entries()
                .map_err(|e| format!("读取压缩包索引失败：{}", e))?
            {
                let mut entry = entry_res.map_err(|e| format!("读取压缩包条目失败：{}", e))?;
                // 严禁符号链接、硬链接及设备节点，仅放行普通文件与目录，杜绝 tar 符号链接逃逸
                let entry_type = entry.header().entry_type();
                if !entry_type.is_file() && !entry_type.is_dir() {
                    continue;
                }
                let path = entry
                    .path()
                    .map_err(|e| format!("读取压缩包路径失败：{}", e))?;
                for comp in path.components() {
                    if matches!(
                        comp,
                        Component::ParentDir | Component::RootDir | Component::Prefix(_)
                    ) {
                        return Err("压缩包内检测到非法路径条目，已终止解压".to_string());
                    }
                }
                entry
                    .unpack_in(&extract_root)
                    .map_err(|e| format!("解压模型条目失败：{}", e))?;
            }

            // 查找解压后的实际模型根目录（压缩包内通常带一层子目录）
            let found = find_extracted_model_dir(&extract_root)
                .ok_or_else(|| "解压完成但未找到完整的千问Qwen3-ASR模型文件".to_string())?;
            if target_clone.exists() {
                let _ = fs::remove_dir_all(&target_clone);
            }
            fs::rename(&found, &target_clone)
                .map_err(|e| format!("移动模型目录就位失败：{}", e))?;
            Ok(target_clone)
        })();

        // 无论解压成功与否均清理临时解压目录与压缩包，不残留数百 MB 垃圾文件
        let _ = fs::remove_dir_all(&extract_root);
        let _ = fs::remove_file(&archive_clone);
        res
    })
    .await
    .map_err(|e| format!("解压任务异常：{}", e))??;

    on_progress(DownloadProgress {
        phase: "done".into(),
        downloaded_bytes: downloaded,
        total_bytes: total,
        percent: 100.0,
        message: "千问Qwen3-ASR 0.6B模型已下载并校验完成".into(),
    });
    Ok(extracted_dir)
}

fn find_extracted_model_dir(root: &Path) -> Option<PathBuf> {
    if has_qwen3_files(root) {
        return Some(root.to_path_buf());
    }
    if let Ok(rd) = fs::read_dir(root) {
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() && has_qwen3_files(&p) {
                return Some(p);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_build_openai_chat_url() {
        assert_eq!(
            build_openai_chat_url("https://api.openai.com/v1"),
            "https://api.openai.com/v1/chat/completions"
        );
        assert_eq!(
            build_openai_chat_url("https://ark.cn-beijing.volces.com/api/v3"),
            "https://ark.cn-beijing.volces.com/api/v3/chat/completions"
        );
        assert_eq!(
            build_openai_chat_url("https://open.bigmodel.cn/api/paas/v4/"),
            "https://open.bigmodel.cn/api/paas/v4/chat/completions"
        );
        assert_eq!(
            build_openai_chat_url("https://generativelanguage.googleapis.com/v1beta/openai"),
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
        );
        assert_eq!(
            build_openai_chat_url("https://example.com/custom/chat/completions"),
            "https://example.com/custom/chat/completions"
        );
        assert_eq!(
            build_ollama_chat_url("http://127.0.0.1:11434/v1"),
            "http://127.0.0.1:11434/api/chat"
        );
        assert_eq!(
            build_ollama_chat_url("http://127.0.0.1:11434/"),
            "http://127.0.0.1:11434/api/chat"
        );
        assert_eq!(
            build_ollama_chat_url("http://127.0.0.1:11434/api/chat"),
            "http://127.0.0.1:11434/api/chat"
        );
        // 验证系统提示词不会重复拼接反驯化规则且不污染 light_fix 模式
        let mut cfg = LiuyuConfig::default();
        let prof = cfg.get_profile("general");
        let p_polish = build_system_prompt(&cfg, &prof, false, false);
        assert_eq!(p_polish.matches("核心整理纪律").count(), 1);
        cfg.output_mode = "light_fix".into();
        let p_light = build_system_prompt(&cfg, &prof, false, false);
        assert!(!p_light.contains("核心整理纪律"));
        let p_tagged = build_system_prompt(&cfg, &prof, true, true);
        assert!(p_tagged.contains("【动作】"));
        assert!(p_tagged.contains("【语调】<……>"));
        assert!(p_tagged.contains("行内 LaTeX 数学公式"));
        // 验证“的、地、得”编号器自动跳过【动作】与【语调】方括号标签内部（如“明显得意”“轻快的笑”）
        let (ann_tagged, slots_tagged) =
            build_de_particle_annotation("【明显得意】<他跑的很快，【轻快的笑】>");
        assert_eq!(slots_tagged.len(), 1);
        assert_eq!(
            ann_tagged,
            "【明显得意】<他跑⟨0:的⟩很快，【轻快的笑】>"
        );
        // 验证“的、地、得”编号器同样跳过行内 LaTeX `$...$` 内部（如 `\text{总的}`）
        let (ann_latex, slots_latex) =
            build_de_particle_annotation("计算 $\\text{总的} = 0$ 的结果");
        assert_eq!(slots_latex.len(), 1);
        assert_eq!(ann_latex, "计算 $\\text{总的} = 0$ ⟨0:的⟩结果");
        // 验证剥离模型回吐的 <TRANSCRIPT> 标签
        assert_eq!(
            strip_model_artifacts("<TRANSCRIPT>\n明天九点开会。\n</TRANSCRIPT>"),
            "明天九点开会。"
        );
    }

    #[test]
    fn test_output_guard_rules() {
        assert!(check_output_guard("今天下午三点开会讨论需求。", "今天下午三点开会讨论需求。").is_ok());
        // 源句以“好的”开头时，正常输出“好的，”必须放行
        assert!(check_output_guard("好的那我们明天九点再核对一下", "好的，那我们明天九点再核对一下。").is_ok());
        // 典型的助手作答必须拦截
        assert!(check_output_guard("帮我看看这个方案行不行", "作为一个AI助手，我认为这个方案很好。").is_err());
        // 过度截断必须拦截
        assert!(check_output_guard(
            "这是一段很长的口述内容用来测试输出护栏在模型漏掉大半内容时能否准确识别并回退",
            "太短了"
        )
        .is_err());
    }

    #[tokio::test]
    async fn test_agent_raw_preservation_bypasses_llm_and_follows_number_norm() {
        let polisher = LlmPolisher::new();
        let mut cfg = LiuyuConfig::default();
        cfg.preserve_raw_in_agent = true;
        cfg.enable_local_number_norm = true;
        let profile = cfg.get_profile("code");
        let res = polisher
            .process_text("嗯那个我觉得三点五倍可以保留原样", &cfg, &profile, true)
            .await;
        assert_eq!(res.mode, "agent_raw");
        assert!(!res.used_llm);
        assert_eq!(res.final_text, "嗯那个我觉得3.5倍可以保留原样");

        cfg.enable_local_number_norm = false;
        let res_off = polisher
            .process_text("嗯那个我觉得三点五倍可以保留原样", &cfg, &profile, true)
            .await;
        assert_eq!(res_off.mode, "agent_raw");
        assert!(!res_off.used_llm);
        assert_eq!(res_off.final_text, "嗯那个我觉得三点五倍可以保留原样");

        // 云端已按语义完成数字、日期、时刻与单位规范时，自动跳过本地机械数字正则防止二次覆盖
        cfg.enable_local_number_norm = true;
        let res_cloud_skip = polisher
            .process_text_with_options(
                "今天是2026年12月21日，十月怀胎不容易，延迟4.7 ms",
                &cfg,
                &profile,
                true,
                true,
                true,
            )
            .await;
        assert_eq!(res_cloud_skip.mode, "agent_raw");
        assert_eq!(
            res_cloud_skip.final_text,
            "今天是2026年12月21日，十月怀胎不容易，延迟4.7 ms"
        );
        let res_cloud_skip_raw = polisher
            .process_text_with_options("嗯那个我觉得三点五倍可以保留原样", &cfg, &profile, true, true, true)
            .await;
        assert_eq!(
            res_cloud_skip_raw.final_text,
            "嗯那个我觉得三点五倍可以保留原样"
        );
    }

    #[test]
    fn test_de_particle_annotation_and_strict_patch_guard() {
        // 无“的、地、得”时零槽位跳过请求
        let (_, empty_slots) = build_de_particle_annotation("今天天气真不错，直接上屏");
        assert!(empty_slots.is_empty());

        // 含干扰方括号与正常实词“觉得”“地方”
        let src = "它跑的挺快，我认真的试了[0:的]一下，觉得这地方不错。";
        let (ann, slots) = build_de_particle_annotation(src);
        assert_eq!(slots.len(), 5);
        assert!(ann.contains("⟨0:的⟩"));
        assert!(ann.contains("⟨1:的⟩"));

        // 含 <think>、围栏与非法幻觉条目（越界编号、多字、非“的/地/得”字符）全部被硬拦截
        let raw_resp = "<think>分析一下</think>\n```json\n{\"fixes\":{\"0\":\"得\",\"1\":\"地\",\"2\":\"坏\",\"3\":\"觉得\",\"99\":\"的\"}}\n```";
        let (fixed, count) = apply_de_particle_fixes(src, &slots, raw_resp).unwrap();
        assert_eq!(count, 2);
        assert_eq!(fixed, "它跑得挺快，我认真地试了[0:的]一下，觉得这地方不错。");

        // 无错误返回空对象时 0 改动且原文一字不动
        let (unchanged, zero) = apply_de_particle_fixes(src, &slots, "{\"fixes\":{}}").unwrap();
        assert_eq!(zero, 0);
        assert_eq!(unchanged, src);

        // 未闭合 <think> 思考块必须拒收报错，绝不误抽草稿内花括号
        let unclosed_think = "<think>草稿 {\"fixes\":{\"0\":\"地\"}} 被截断";
        assert!(apply_de_particle_fixes(src, &slots, unclosed_think).is_err());

        // Gemini 多分片响应中过滤 thought: true 思考分片，仅提取正式正文分片
        let gemini_body = json!({
            "candidates": [{
                "content": {
                    "parts": [
                        { "text": "内部思考草稿", "thought": true },
                        { "text": "{\"fixes\":{\"0\":\"得\"}}" }
                    ]
                }
            }]
        });
        assert_eq!(
            extract_gemini_text(&gemini_body).as_deref(),
            Some("{\"fixes\":{\"0\":\"得\"}}")
        );
    }
}
