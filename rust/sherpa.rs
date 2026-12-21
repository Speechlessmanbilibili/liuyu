//! 纯 Rust 动态加载 sherpa-onnx-c-api.dll 运行本地千问 Qwen3-ASR 0.6B 模型。
//!
//! 直接对齐 sherpa-onnx 2.0.4 官方 c-api.h 的 C ABI 布局，零 Python 依赖，
//! 内置 200 ms 短窗语音活动检测、静音低谷切分、跨段英文防粘连拼接与 Qwen3 语种控制头清洗护栏。

use std::ffi::{CStr, CString, c_char, c_float, c_int};
use std::fs;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::Arc;
use std::time::Instant;

use libloading::Library;
use parking_lot::Mutex;

pub const SAMPLE_RATE: i32 = 16000;
pub const MAX_SINGLE_CHUNK_SEC: f32 = 24.0;
pub const MIN_AUDIO_SEC: f32 = 0.22;

pub const QWEN3_ASR_ARCHIVE_URL: &str = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25.tar.bz2";

const QWEN3_REQUIRED_FILES: &[&str] = &[
    "conv_frontend.onnx",
    "encoder.int8.onnx",
    "decoder.int8.onnx",
    "tokenizer/vocab.json",
    "tokenizer/merges.txt",
    "tokenizer/tokenizer_config.json",
];

// ===== sherpa-onnx 2.0.4 C ABI 结构体（严格按 c-api.h 字段顺序与对齐定义） =====

#[repr(C)]
struct SherpaOnnxFeatureConfig {
    sample_rate: i32,
    feature_dim: i32,
}

#[repr(C)]
struct SherpaOnnxOfflineTransducerModelConfig {
    encoder: *const c_char,
    decoder: *const c_char,
    joiner: *const c_char,
}

#[repr(C)]
struct SherpaOnnxOfflineParaformerModelConfig {
    model: *const c_char,
}

#[repr(C)]
struct SherpaOnnxOfflineNemoEncDecCtcModelConfig {
    model: *const c_char,
}

#[repr(C)]
struct SherpaOnnxOfflineWhisperModelConfig {
    encoder: *const c_char,
    decoder: *const c_char,
    language: *const c_char,
    task: *const c_char,
    tail_paddings: i32,
    enable_token_timestamps: i32,
    enable_segment_timestamps: i32,
}

#[repr(C)]
struct SherpaOnnxOfflineTdnnModelConfig {
    model: *const c_char,
}

#[repr(C)]
struct SherpaOnnxOfflineSenseVoiceModelConfig {
    model: *const c_char,
    language: *const c_char,
    use_itn: i32,
}

#[repr(C)]
struct SherpaOnnxOfflineMoonshineModelConfig {
    preprocessor: *const c_char,
    encoder: *const c_char,
    uncached_decoder: *const c_char,
    cached_decoder: *const c_char,
    merged_decoder: *const c_char,
}

#[repr(C)]
struct SherpaOnnxOfflineFireRedAsrModelConfig {
    encoder: *const c_char,
    decoder: *const c_char,
}

#[repr(C)]
struct SherpaOnnxOfflineDolphinModelConfig {
    model: *const c_char,
}

#[repr(C)]
struct SherpaOnnxOfflineZipformerCtcModelConfig {
    model: *const c_char,
}

#[repr(C)]
struct SherpaOnnxOfflineCanaryModelConfig {
    encoder: *const c_char,
    decoder: *const c_char,
    src_lang: *const c_char,
    tgt_lang: *const c_char,
    use_pnc: i32,
}

#[repr(C)]
struct SherpaOnnxOfflineWenetCtcModelConfig {
    model: *const c_char,
}

#[repr(C)]
struct SherpaOnnxOfflineOmnilingualAsrCtcModelConfig {
    model: *const c_char,
}

#[repr(C)]
struct SherpaOnnxOfflineMedAsrCtcModelConfig {
    model: *const c_char,
}

#[repr(C)]
struct SherpaOnnxOfflineFunASRNanoModelConfig {
    encoder_adaptor: *const c_char,
    llm: *const c_char,
    embedding: *const c_char,
    tokenizer: *const c_char,
    system_prompt: *const c_char,
    user_prompt: *const c_char,
    max_new_tokens: i32,
    temperature: f32,
    top_p: f32,
    seed: i32,
    language: *const c_char,
    itn: i32,
    hotwords: *const c_char,
}

#[repr(C)]
struct SherpaOnnxOfflineFireRedAsrCtcModelConfig {
    model: *const c_char,
}

#[repr(C)]
struct SherpaOnnxOfflineQwen3ASRModelConfig {
    conv_frontend: *const c_char,
    encoder: *const c_char,
    decoder: *const c_char,
    tokenizer: *const c_char,
    max_total_len: i32,
    max_new_tokens: i32,
    temperature: f32,
    top_p: f32,
    seed: i32,
    hotwords: *const c_char,
}

#[repr(C)]
struct SherpaOnnxOfflineCohereTranscribeModelConfig {
    encoder: *const c_char,
    decoder: *const c_char,
    language: *const c_char,
    use_punct: i32,
    use_itn: i32,
}

#[repr(C)]
struct SherpaOnnxOfflineW2vBertCtcModelConfig {
    model: *const c_char,
}

#[repr(C)]
struct SherpaOnnxKaldiModelConfig {
    model_dir: *const c_char,
}

#[repr(C)]
struct SherpaOnnxOfflineModelConfig {
    transducer: SherpaOnnxOfflineTransducerModelConfig,
    paraformer: SherpaOnnxOfflineParaformerModelConfig,
    nemo_ctc: SherpaOnnxOfflineNemoEncDecCtcModelConfig,
    whisper: SherpaOnnxOfflineWhisperModelConfig,
    tdnn: SherpaOnnxOfflineTdnnModelConfig,
    tokens: *const c_char,
    num_threads: i32,
    debug: i32,
    provider: *const c_char,
    model_type: *const c_char,
    modeling_unit: *const c_char,
    bpe_vocab: *const c_char,
    telespeech_ctc: *const c_char,
    sense_voice: SherpaOnnxOfflineSenseVoiceModelConfig,
    moonshine: SherpaOnnxOfflineMoonshineModelConfig,
    fire_red_asr: SherpaOnnxOfflineFireRedAsrModelConfig,
    dolphin: SherpaOnnxOfflineDolphinModelConfig,
    zipformer_ctc: SherpaOnnxOfflineZipformerCtcModelConfig,
    canary: SherpaOnnxOfflineCanaryModelConfig,
    wenet_ctc: SherpaOnnxOfflineWenetCtcModelConfig,
    omnilingual: SherpaOnnxOfflineOmnilingualAsrCtcModelConfig,
    medasr: SherpaOnnxOfflineMedAsrCtcModelConfig,
    funasr_nano: SherpaOnnxOfflineFunASRNanoModelConfig,
    fire_red_asr_ctc: SherpaOnnxOfflineFireRedAsrCtcModelConfig,
    qwen3_asr: SherpaOnnxOfflineQwen3ASRModelConfig,
    cohere_transcribe: SherpaOnnxOfflineCohereTranscribeModelConfig,
    w2v_bert_ctc: SherpaOnnxOfflineW2vBertCtcModelConfig,
    kaldi: SherpaOnnxKaldiModelConfig,
}

#[repr(C)]
struct SherpaOnnxOfflineLMConfig {
    model: *const c_char,
    scale: f32,
}

#[repr(C)]
struct SherpaOnnxHomophoneReplacerConfig {
    dict_dir: *const c_char,
    lexicon: *const c_char,
    rule_fsts: *const c_char,
}

#[repr(C)]
struct SherpaOnnxOfflineCtcFstDecoderConfig {
    graph: *const c_char,
    max_active: i32,
}

#[repr(C)]
struct SherpaOnnxOfflineRecognizerConfig {
    feat_config: SherpaOnnxFeatureConfig,
    model_config: SherpaOnnxOfflineModelConfig,
    lm_config: SherpaOnnxOfflineLMConfig,
    decoding_method: *const c_char,
    max_active_paths: i32,
    hotwords_file: *const c_char,
    hotwords_score: f32,
    rule_fsts: *const c_char,
    rule_fars: *const c_char,
    blank_penalty: f32,
    hr: SherpaOnnxHomophoneReplacerConfig,
    ctc_fst_decoder_config: SherpaOnnxOfflineCtcFstDecoderConfig,
}

#[repr(C)]
struct SherpaOnnxOfflineRecognizer {
    _private: [u8; 0],
}

#[repr(C)]
struct SherpaOnnxOfflineStream {
    _private: [u8; 0],
}

#[repr(C)]
struct SherpaOnnxOfflineRecognizerResult {
    text: *const c_char,
    timestamps: *mut c_float,
    count: i32,
    tokens: *const c_char,
    tokens_arr: *const *const c_char,
    json: *const c_char,
    lang: *const c_char,
    emotion: *const c_char,
    event: *const c_char,
    durations: *mut c_float,
    ys_log_probs: *mut c_float,
    segment_timestamps: *const c_float,
    segment_durations: *const c_float,
    segment_texts: *const c_char,
    segment_texts_arr: *const *const c_char,
    segment_count: i32,
}

type FnCreateRecognizer =
    unsafe extern "C" fn(*const SherpaOnnxOfflineRecognizerConfig) -> *const SherpaOnnxOfflineRecognizer;
type FnDestroyRecognizer = unsafe extern "C" fn(*const SherpaOnnxOfflineRecognizer);
type FnCreateStream =
    unsafe extern "C" fn(*const SherpaOnnxOfflineRecognizer) -> *const SherpaOnnxOfflineStream;
type FnDestroyStream = unsafe extern "C" fn(*const SherpaOnnxOfflineStream);
type FnAcceptWaveform =
    unsafe extern "C" fn(*const SherpaOnnxOfflineStream, c_int, *const c_float, c_int);
type FnDecodeStream =
    unsafe extern "C" fn(*const SherpaOnnxOfflineRecognizer, *const SherpaOnnxOfflineStream);
type FnGetResult =
    unsafe extern "C" fn(*const SherpaOnnxOfflineStream) -> *const SherpaOnnxOfflineRecognizerResult;
type FnDestroyResult = unsafe extern "C" fn(*const SherpaOnnxOfflineRecognizerResult);

struct SherpaApi {
    _lib: Library,
    create_recognizer: FnCreateRecognizer,
    destroy_recognizer: FnDestroyRecognizer,
    create_stream: FnCreateStream,
    destroy_stream: FnDestroyStream,
    accept_waveform: FnAcceptWaveform,
    decode_stream: FnDecodeStream,
    get_result: FnGetResult,
    destroy_result: FnDestroyResult,
}

// SherpaApi 仅持有只读函数指针与共享库句柄，跨线程安全
unsafe impl Send for SherpaApi {}
unsafe impl Sync for SherpaApi {}

impl SherpaApi {
    fn load() -> Result<Self, String> {
        let dll_path = locate_sherpa_dll()
            .ok_or_else(|| "未找到 sherpa-onnx-c-api.dll，请确认程序目录完整".to_string())?;

        // 先尝试加载同目录 onnxruntime.dll，确保 Windows 依赖解析精准命中本地版本
        if let Some(dir) = dll_path.parent() {
            let ort = dir.join("onnxruntime.dll");
            if ort.is_file() {
                let _ = unsafe { Library::new(&ort) }.map(std::mem::forget);
            }
        }

        let lib = unsafe { Library::new(&dll_path) }
            .map_err(|e| format!("加载 {} 失败：{}", dll_path.display(), e))?;

        unsafe {
            let create_recognizer = *lib
                .get::<FnCreateRecognizer>(b"SherpaOnnxCreateOfflineRecognizer\0")
                .map_err(|e| format!("缺少 SherpaOnnxCreateOfflineRecognizer：{}", e))?;
            let destroy_recognizer = *lib
                .get::<FnDestroyRecognizer>(b"SherpaOnnxDestroyOfflineRecognizer\0")
                .map_err(|e| format!("缺少 SherpaOnnxDestroyOfflineRecognizer：{}", e))?;
            let create_stream = *lib
                .get::<FnCreateStream>(b"SherpaOnnxCreateOfflineStream\0")
                .map_err(|e| format!("缺少 SherpaOnnxCreateOfflineStream：{}", e))?;
            let destroy_stream = *lib
                .get::<FnDestroyStream>(b"SherpaOnnxDestroyOfflineStream\0")
                .map_err(|e| format!("缺少 SherpaOnnxDestroyOfflineStream：{}", e))?;
            let accept_waveform = *lib
                .get::<FnAcceptWaveform>(b"SherpaOnnxAcceptWaveformOffline\0")
                .map_err(|e| format!("缺少 SherpaOnnxAcceptWaveformOffline：{}", e))?;
            let decode_stream = *lib
                .get::<FnDecodeStream>(b"SherpaOnnxDecodeOfflineStream\0")
                .map_err(|e| format!("缺少 SherpaOnnxDecodeOfflineStream：{}", e))?;
            let get_result = *lib
                .get::<FnGetResult>(b"SherpaOnnxGetOfflineStreamResult\0")
                .map_err(|e| format!("缺少 SherpaOnnxGetOfflineStreamResult：{}", e))?;
            let destroy_result = *lib
                .get::<FnDestroyResult>(b"SherpaOnnxDestroyOfflineRecognizerResult\0")
                .map_err(|e| format!("缺少 SherpaOnnxDestroyOfflineRecognizerResult：{}", e))?;

            Ok(Self {
                _lib: lib,
                create_recognizer,
                destroy_recognizer,
                create_stream,
                destroy_stream,
                accept_waveform,
                decode_stream,
                get_result,
                destroy_result,
            })
        }
    }
}

struct RecognizerHandle {
    api: Arc<SherpaApi>,
    ptr: *const SherpaOnnxOfflineRecognizer,
}

unsafe impl Send for RecognizerHandle {}

impl Drop for RecognizerHandle {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                (self.api.destroy_recognizer)(self.ptr);
            }
            self.ptr = ptr::null();
        }
    }
}

/// 定位 sherpa-onnx-c-api.dll（优先同级可执行文件目录，其次开发目录 vendor/sherpa-onnx）
pub fn locate_sherpa_dll() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("sherpa-onnx-c-api.dll"));
            candidates.push(dir.join("..").join("sherpa-onnx-c-api.dll"));
            candidates.push(
                dir.join("..")
                    .join("..")
                    .join("vendor")
                    .join("sherpa-onnx")
                    .join("sherpa-onnx-c-api.dll"),
            );
            candidates.push(
                dir.join("..")
                    .join("..")
                    .join("..")
                    .join("vendor")
                    .join("sherpa-onnx")
                    .join("sherpa-onnx-c-api.dll"),
            );
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("vendor").join("sherpa-onnx").join("sherpa-onnx-c-api.dll"));
        candidates.push(cwd.join("sherpa-onnx-c-api.dll"));
    }
    candidates.into_iter().find(|p| p.is_file())
}

pub fn has_qwen3_files(dir: &Path) -> bool {
    dir.is_dir()
        && QWEN3_REQUIRED_FILES.iter().all(|rel| {
            let p = dir.join(rel);
            p.is_file() && fs::metadata(&p).map(|m| m.len() > 0).unwrap_or(false)
        })
}

pub fn get_models_root_dir() -> PathBuf {
    let base = std::env::var("LIUYU_DATA_DIR")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            std::env::var("LOCALAPPDATA")
                .map(|p| PathBuf::from(p).join("Liuyu"))
                .unwrap_or_else(|_| PathBuf::from(".liuyu"))
        });
    let models = base.join("models");
    let _ = fs::create_dir_all(&models);
    models
}

/// 自动发现本机已下载的 Qwen3-ASR 0.6B 模型目录
pub fn resolve_qwen3_model_dir(custom_dir: &str) -> Option<PathBuf> {
    let mut candidates = Vec::new();
    let trimmed_custom = custom_dir.trim();
    if !trimmed_custom.is_empty() {
        candidates.push(PathBuf::from(trimmed_custom));
    }
    let models_root = get_models_root_dir();
    candidates.push(models_root.join("qwen3-asr-0.6b-int8"));
    candidates.push(models_root.join("sherpa-onnx-qwen3-asr-0.6b-int8"));
    if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
        candidates.push(
            PathBuf::from(local_app)
                .join("Whisperstream")
                .join("models")
                .join("qwen3-asr-0.6b-int8"),
        );
    }
    candidates.into_iter().find(|p| has_qwen3_files(p))
}

/// 剥离千问 Qwen3-ASR 偶发漏出的语种控制头（如 `language Chinese<asr_text>`、`language None<asr_text>`）与特殊控制记号，
/// 绝不误删人话中正常说出的英文词 "language"
pub fn strip_qwen3_control_prefix(raw: &str) -> String {
    let mut s = raw.trim();
    // 1. 剥离段首 `language <ASCII语种名><asr_text>` 或直接段首 `<asr_text>`
    loop {
        let lower = s.to_ascii_lowercase();
        if let Some(tag_pos) = lower.find("<asr_text>") {
            let prefix = lower[..tag_pos].trim();
            let is_control_header = prefix.is_empty()
                || prefix.strip_prefix("language").is_some_and(|rest| {
                    let lang = rest.trim();
                    !lang.is_empty()
                        && lang.len() <= 32
                        && lang
                            .chars()
                            .all(|c| c.is_ascii_alphabetic() || matches!(c, ' ' | '_' | '-'))
                });
            if is_control_header {
                s = s[tag_pos + "<asr_text>".len()..].trim_start();
                continue;
            }
        }
        break;
    }

    // 2. 清理残余的孤立 `<asr_text>` 与常见 Qwen 特殊控制记号
    let mut cleaned = s.to_string();
    for tok in [
        "<asr_text>",
        "<ASR_TEXT>",
        "<|im_end|>",
        "<|im_start|>",
        "<|endoftext|>",
        "<|asr_text|>",
    ] {
        if cleaned.contains(tok) {
            cleaned = cleaned.replace(tok, "");
        }
    }
    cleaned.trim().to_string()
}

/// 自然拼接两段转写文本：英文数字交界自动补半角空格防粘连，中文无缝衔接
pub fn join_transcript_segments(left: &str, right: &str) -> String {
    let a = left.trim();
    let b = right.trim();
    if a.is_empty() {
        return b.to_string();
    }
    if b.is_empty() {
        return a.to_string();
    }
    let last_alnum = a.chars().last().is_some_and(|c| c.is_ascii_alphanumeric());
    let first_alnum = b.chars().next().is_some_and(|c| c.is_ascii_alphanumeric());
    if last_alnum && first_alnum {
        format!("{a} {b}")
    } else {
        format!("{a}{b}")
    }
}

/// 按 200 ms 短窗检测音频中是否存在有效说话能量，避免长停顿后的轻声短句被全局平均 RMS 稀释丢弃
pub fn has_voice_activity(audio: &[f32], sample_rate: i32) -> bool {
    if audio.is_empty() {
        return false;
    }
    let win = ((0.20 * sample_rate as f32) as usize).max(1);
    if audio.len() <= win {
        let rms = (audio.iter().map(|&v| v * v).sum::<f32>() / audio.len() as f32).sqrt();
        return rms >= 0.0018;
    }
    let step = (win / 2).max(1);
    let mut pos = 0;
    let mut max_rms = 0.0f32;
    while pos + win <= audio.len() {
        let seg = &audio[pos..pos + win];
        let rms = (seg.iter().map(|&v| v * v).sum::<f32>() / seg.len() as f32).sqrt();
        if rms > max_rms {
            max_rms = rms;
            if max_rms >= 0.0022 {
                return true;
            }
        }
        pos += step;
    }
    let tail = &audio[audio.len() - win..];
    let tail_rms = (tail.iter().map(|&v| v * v).sum::<f32>() / tail.len() as f32).sqrt();
    max_rms.max(tail_rms) >= 0.0022
}

/// 在指定窗口内寻找 120 ms 能量最低的静音停顿点，供长段流式听写滚动锁死前文
pub fn find_silence_split_point(audio: &[f32], sample_rate: i32, min_sec: f32, max_sec: f32) -> usize {
    let total = audio.len();
    let lo = ((min_sec * sample_rate as f32) as usize).min(total);
    let hi = ((max_sec * sample_rate as f32) as usize).min(total);
    let win = ((0.12 * sample_rate as f32) as usize).max(1);
    if hi <= lo + win {
        return hi;
    }
    let mut best_pos = hi;
    let mut best_energy = f32::INFINITY;
    let step = (win / 2).max(1);
    let mut pos = lo;
    while pos + win <= hi {
        let seg = &audio[pos..pos + win];
        let energy = seg.iter().map(|&v| v * v).sum::<f32>() / seg.len() as f32;
        if energy < best_energy {
            best_energy = energy;
            best_pos = pos + win / 2;
        }
        pos += step;
    }
    best_pos
}

/// 超过单段上限（24 秒）的长音频在能量最低静音处自动切分
pub fn split_audio_at_silence(audio: &[f32], sample_rate: i32, max_chunk_sec: f32) -> Vec<&[f32]> {
    let max_samples = (max_chunk_sec * sample_rate as f32) as usize;
    if audio.len() <= max_samples {
        return vec![audio];
    }
    let mut chunks = Vec::new();
    let mut start = 0usize;
    let total = audio.len();
    let win = ((0.12 * sample_rate as f32) as usize).max(1);

    while start < total {
        let end = (start + max_samples).min(total);
        if end >= total {
            chunks.push(&audio[start..total]);
            break;
        }
        let search_lo = start + (max_samples as f32 * 0.65) as usize;
        let search_hi = (end.saturating_sub(win)).max(search_lo + win).min(end);
        let mut best_pos = end;
        let mut best_energy = f32::INFINITY;
        let step = (win / 2).max(1);
        let mut pos = search_lo;
        while pos + win <= search_hi {
            let seg = &audio[pos..pos + win];
            let energy = seg.iter().map(|&v| v * v).sum::<f32>() / seg.len() as f32;
            if energy < best_energy {
                best_energy = energy;
                best_pos = pos + win / 2;
            }
            pos += step;
        }
        chunks.push(&audio[start..best_pos]);
        start = best_pos;
    }
    chunks
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SttStatus {
    pub loaded: bool,
    pub loading: bool,
    pub model_ready: bool,
    pub model_dir: String,
    pub provider_label: String,
    pub last_error: String,
    /// 单调递增的生命周期世代号，供 UI 丢弃跨线程乱序到达的过期状态广播
    pub lifecycle_gen: u64,
}

/// 按世代加载本地千问模型的原子返回结果：所携带的 `SttStatus` 均在 `meta` 锁内同锁构建，其 `lifecycle_gen` 恒等于调用方世代
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LoadForGenOutcome {
    /// 已被更新世代取代或进程正在停机，不产生任何状态广播与报错
    Skipped,
    /// 当前世代加载完成（或快路径已就绪）
    Loaded(SttStatus),
    /// 当前世代加载失败，附带报错文案与本世代权威状态
    Failed(String, SttStatus),
}

#[derive(Clone, Debug)]
pub struct TranscribeResult {
    pub text: String,
    pub elapsed_ms: u64,
    pub provider: String,
}

struct SttMeta {
    loaded: bool,
    loading: bool,
    provider_label: String,
    model_dir: String,
    hotwords_sig: String,
    custom_dir: String,
    last_error: String,
    needs_reload: bool,
    /// 单调递增的配置与重载版本号，防止旧加载线程完成后抹除并发到达的新配置重载需求
    config_gen: u64,
    /// 单调递增的生命周期世代号（在 meta 锁内与 loading / needs_reload 原子同步更新，彻底消灭 TOCTOU 竞态）
    lifecycle_gen: u64,
}

struct SttRuntime {
    api: Option<Arc<SherpaApi>>,
    handle: Option<RecognizerHandle>,
}

/// 线程安全的本地千问 Qwen3-ASR 0.6B 原生语音识别引擎。
/// 采用轻量元数据锁（meta）与重量级加载推理锁（runtime）分离设计，确保界面查状态和改配置永不阻塞。
pub struct LocalSttEngine {
    meta: Mutex<SttMeta>,
    runtime: Mutex<SttRuntime>,
}

impl LocalSttEngine {
    pub fn new(custom_dir: String, hotwords: &[String]) -> Self {
        Self {
            meta: Mutex::new(SttMeta {
                loaded: false,
                loading: false,
                provider_label: String::new(),
                model_dir: String::new(),
                hotwords_sig: Self::hotwords_signature(hotwords),
                custom_dir,
                last_error: String::new(),
                needs_reload: false,
                config_gen: 1,
                lifecycle_gen: 0,
            }),
            runtime: Mutex::new(SttRuntime {
                api: None,
                handle: None,
            }),
        }
    }

    pub fn hotwords_signature(hotwords: &[String]) -> String {
        hotwords
            .iter()
            .map(|w| w.trim())
            .filter(|w| !w.is_empty())
            .take(120)
            .collect::<Vec<_>>()
            .join(",")
    }

    fn build_status_locked(m: &SttMeta) -> SttStatus {
        let resolved = resolve_qwen3_model_dir(&m.custom_dir);
        SttStatus {
            loaded: m.loaded && !m.needs_reload,
            loading: m.loading,
            model_ready: resolved.is_some(),
            model_dir: if !m.model_dir.is_empty() && !m.needs_reload {
                m.model_dir.clone()
            } else {
                resolved
                    .map(|p| p.to_string_lossy().to_string())
                    .unwrap_or_default()
            },
            provider_label: m.provider_label.clone(),
            last_error: m.last_error.clone(),
            lifecycle_gen: m.lifecycle_gen,
        }
    }

    /// 仅访问轻量元数据锁，微秒级返回，永不阻塞主线程 UI
    pub fn get_status(&self) -> SttStatus {
        let m = self.meta.lock();
        Self::build_status_locked(&m)
    }

    /// 仅当自定义目录或热词列表实际发生变化时才标记需后台重载，修改无关设置零开销零阻塞
    pub fn update_settings(&self, custom_dir: &str, hotwords: &[String]) -> bool {
        let new_sig = Self::hotwords_signature(hotwords);
        let mut m = self.meta.lock();
        let changed = m.custom_dir != custom_dir || m.hotwords_sig != new_sig;
        m.custom_dir = custom_dir.to_string();
        m.hotwords_sig = new_sig;
        if changed {
            m.needs_reload = true;
            m.loaded = false;
            m.model_dir.clear();
            m.provider_label.clear();
            m.last_error.clear();
            m.config_gen = m.config_gen.wrapping_add(1).max(1);
        }
        changed
    }

    /// 在 meta 锁内原子递增生命周期世代并置位常规预热 `loading = true`，返回 `(gen, status)` 供调用者同步广播；
    /// 后台线程绝不再回头覆写 `loading`，从根源杜绝旧世代线程晚到写脏新世代状态
    pub fn begin_preload(&self) -> (u64, SttStatus) {
        let mut m = self.meta.lock();
        m.lifecycle_gen = m.lifecycle_gen.wrapping_add(1).max(1);
        if !m.loaded || m.needs_reload {
            m.loading = true;
            m.last_error.clear();
        }
        (m.lifecycle_gen, Self::build_status_locked(&m))
    }

    /// 在 meta 锁内原子递增生命周期世代并标记强制重载（`loaded = false`, `needs_reload = true`, `loading = true`）
    pub fn begin_force_reload(&self) -> (u64, SttStatus) {
        let mut m = self.meta.lock();
        m.lifecycle_gen = m.lifecycle_gen.wrapping_add(1).max(1);
        m.needs_reload = true;
        m.loaded = false;
        m.loading = true;
        m.last_error.clear();
        m.config_gen = m.config_gen.wrapping_add(1).max(1);
        (m.lifecycle_gen, Self::build_status_locked(&m))
    }

    /// 在 meta 锁内原子递增生命周期世代并清零 `loading`，抢占任何在途旧预热/重载线程并返回最新状态供调用者同步广播
    pub fn begin_unload(&self) -> (u64, SttStatus) {
        let mut m = self.meta.lock();
        m.lifecycle_gen = m.lifecycle_gen.wrapping_add(1).max(1);
        m.loading = false;
        (m.lifecycle_gen, Self::build_status_locked(&m))
    }

    /// 若后台线程派生失败或停机提前中止且当前世代仍是 `expected_gen`，安全清零 `loading` 防止永久滞留
    pub fn abort_lifecycle_if_current(&self, expected_gen: u64) -> Option<SttStatus> {
        let mut m = self.meta.lock();
        if m.lifecycle_gen == expected_gen {
            m.loading = false;
            Some(Self::build_status_locked(&m))
        } else {
            None
        }
    }

    pub fn is_lifecycle_current(&self, expected_gen: u64) -> bool {
        self.meta.lock().lifecycle_gen == expected_gen
    }

    /// 将加载结果按双重世代（`config_gen` 与 `lifecycle_gen`）安全落盘到 `SttMeta`，并在同锁内构建本世代权威 `SttStatus`：
    /// 仅当两项世代均未变动时才更新 `loaded`/`loading`/`last_error` 并返回本世代快照；
    /// 否则绝不触碰新世代的 `loading` 或 `last_error`，杜绝旧线程偷读新世代号绕过 UI 乱序防线
    fn apply_load_outcome_locked(
        m: &mut SttMeta,
        load_gen: u64,
        load_lifecycle_gen: u64,
        res: Result<(String, String), String>,
    ) -> LoadForGenOutcome {
        let still_same = m.config_gen == load_gen && m.lifecycle_gen == load_lifecycle_gen;
        match res {
            Ok((dir_str, prov_label)) => {
                if still_same {
                    m.model_dir = dir_str;
                    m.provider_label = prov_label;
                    m.loaded = true;
                    m.needs_reload = false;
                    m.loading = false;
                    m.last_error.clear();
                    LoadForGenOutcome::Loaded(Self::build_status_locked(m))
                } else {
                    // 加载期间配置或生命周期已切至新世代：绝不触碰新世代的 loading 或 last_error，交由新世代接管
                    m.loaded = false;
                    m.needs_reload = true;
                    LoadForGenOutcome::Skipped
                }
            }
            Err(err) => {
                if still_same {
                    m.loading = false;
                    m.loaded = false;
                    m.last_error = err.clone();
                    LoadForGenOutcome::Failed(err, Self::build_status_locked(m))
                } else {
                    LoadForGenOutcome::Skipped
                }
            }
        }
    }

    fn ensure_loaded_with_runtime_inner<F>(
        &self,
        rt: &mut SttRuntime,
        expected_gen: Option<u64>,
        still_running: F,
    ) -> LoadForGenOutcome
    where
        F: FnOnce() -> bool,
    {
        // 单次 meta 锁内原子完成世代校验、停机校验、快路径短路与参数快照，彻底消除双锁 TOCTOU 窗口
        let (custom_dir, hotwords_sig, load_gen, load_lifecycle_gen) = {
            let mut m = self.meta.lock();
            if let Some(eg) = expected_gen {
                if m.lifecycle_gen != eg {
                    return LoadForGenOutcome::Skipped;
                }
                if !still_running() {
                    m.loading = false;
                    return LoadForGenOutcome::Skipped;
                }
            }
            if rt.handle.is_some() && !m.needs_reload {
                m.loading = false;
                return LoadForGenOutcome::Loaded(Self::build_status_locked(&m));
            }
            // 按世代调用已由 begin_preload / begin_force_reload 原子置位 loading，此处仅在直调 ensure_loaded / transcribe 时兜底置位
            if expected_gen.is_none() {
                m.loading = true;
                m.last_error.clear();
            }
            (
                m.custom_dir.clone(),
                m.hotwords_sig.clone(),
                m.config_gen,
                m.lifecycle_gen,
            )
        };

        // 先卸载旧句柄释放内存再创建新实例（未持 meta 锁，不阻塞界面查状态）
        rt.handle = None;

        let res = (|| -> Result<(String, String), String> {
            let model_dir = resolve_qwen3_model_dir(&custom_dir).ok_or_else(|| {
                "未检测到千问Qwen3-ASR 0.6B本地模型，请在模型与词库页点击“下载模型”".to_string()
            })?;

            let api = match &rt.api {
                Some(a) => Arc::clone(a),
                None => {
                    let loaded = Arc::new(SherpaApi::load()?);
                    rt.api = Some(Arc::clone(&loaded));
                    loaded
                }
            };

            let cpu_threads = std::thread::available_parallelism()
                .map(|n| (n.get() / 2).clamp(2, 8) as i32)
                .unwrap_or(6);

            let c_conv = path_to_cstring(&model_dir.join("conv_frontend.onnx"))?;
            let c_enc = path_to_cstring(&model_dir.join("encoder.int8.onnx"))?;
            let c_dec = path_to_cstring(&model_dir.join("decoder.int8.onnx"))?;
            let c_tok = path_to_cstring(&model_dir.join("tokenizer"))?;
            let c_provider = CString::new("cpu").unwrap();
            let c_decoding = CString::new("greedy_search").unwrap();
            let c_hotwords = CString::new(hotwords_sig.as_str()).unwrap_or_default();

            let mut cfg: SherpaOnnxOfflineRecognizerConfig = unsafe { std::mem::zeroed() };
            cfg.feat_config.sample_rate = SAMPLE_RATE;
            cfg.feat_config.feature_dim = 128;
            cfg.model_config.num_threads = cpu_threads;
            cfg.model_config.debug = 0;
            cfg.model_config.provider = c_provider.as_ptr();
            cfg.model_config.qwen3_asr.conv_frontend = c_conv.as_ptr();
            cfg.model_config.qwen3_asr.encoder = c_enc.as_ptr();
            cfg.model_config.qwen3_asr.decoder = c_dec.as_ptr();
            cfg.model_config.qwen3_asr.tokenizer = c_tok.as_ptr();
            cfg.model_config.qwen3_asr.max_total_len = 1024;
            cfg.model_config.qwen3_asr.max_new_tokens = 512;
            cfg.model_config.qwen3_asr.temperature = 1e-6;
            cfg.model_config.qwen3_asr.top_p = 0.8;
            cfg.model_config.qwen3_asr.seed = 42;
            if !hotwords_sig.is_empty() {
                cfg.model_config.qwen3_asr.hotwords = c_hotwords.as_ptr();
            }
            cfg.decoding_method = c_decoding.as_ptr();

            let ptr = unsafe { (api.create_recognizer)(&cfg) };
            if ptr.is_null() {
                return Err("初始化千问Qwen3-ASR 0.6B识别器失败，请确认模型文件完整".to_string());
            }

            rt.handle = Some(RecognizerHandle { api, ptr });
            Ok((
                model_dir.to_string_lossy().to_string(),
                format!("CPU（{cpu_threads}线程）"),
            ))
        })();

        let mut m = self.meta.lock();
        Self::apply_load_outcome_locked(&mut m, load_gen, load_lifecycle_gen, res)
    }

    fn ensure_loaded_with_runtime(&self, rt: &mut SttRuntime) -> Result<(), String> {
        match self.ensure_loaded_with_runtime_inner(rt, None, || true) {
            LoadForGenOutcome::Loaded(_) => Ok(()),
            LoadForGenOutcome::Failed(err, _) => Err(err),
            LoadForGenOutcome::Skipped => {
                if rt.handle.is_some() {
                    Ok(())
                } else {
                    Err("本地千问模型加载被新配置中断，请重试".to_string())
                }
            }
        }
    }

    pub fn ensure_loaded(&self) -> Result<(), String> {
        let mut rt = self.runtime.lock();
        self.ensure_loaded_with_runtime(&mut rt)
    }

    /// 在持有 `runtime -> meta` 严格单向锁序的前提下原子校验生命周期世代并执行加载；
    /// 返回的 `SttStatus` 在 `meta` 锁内同锁构建，其 `lifecycle_gen` 数学上恒等于 `expected_gen`
    pub fn ensure_loaded_for_gen<F>(&self, expected_gen: u64, still_running: F) -> LoadForGenOutcome
    where
        F: FnOnce() -> bool,
    {
        let mut rt = self.runtime.lock();
        self.ensure_loaded_with_runtime_inner(&mut rt, Some(expected_gen), still_running)
    }

    /// 在持有 `runtime -> meta` 严格单向锁序的前提下按世代安全卸载千问句柄释放约 1 GB 内存；
    /// 回调入参为当前 `model_ready` 状态，先在 `meta` 锁内移出句柄并释放 `meta` 锁后再析构 ONNX 句柄，避免阻塞 UI 查状态
    pub fn unload_for_gen<F>(&self, expected_gen: u64, should_unload: F) -> Option<SttStatus>
    where
        F: FnOnce(bool) -> bool,
    {
        let mut rt = self.runtime.lock();
        let (old_handle, status) = {
            let mut m = self.meta.lock();
            if m.lifecycle_gen != expected_gen {
                return None;
            }
            let model_ready = resolve_qwen3_model_dir(&m.custom_dir).is_some();
            if !should_unload(model_ready) {
                m.loading = false;
                return None;
            }
            let taken = rt.handle.take();
            m.loaded = false;
            m.loading = false;
            m.needs_reload = false;
            m.model_dir.clear();
            m.provider_label.clear();
            m.last_error.clear();
            m.config_gen = m.config_gen.wrapping_add(1).max(1);
            (taken, Self::build_status_locked(&m))
        };
        // 在释放 meta 锁后、仍持有 runtime 锁的安全窗口内析构约 1 GB 句柄，既不阻塞界面查状态也不产生内存峰值叠加
        drop(old_handle);
        Some(status)
    }

    pub fn transcribe(&self, audio: &[f32]) -> Result<TranscribeResult, String> {
        if audio.is_empty() || (audio.len() as f32 / SAMPLE_RATE as f32) < MIN_AUDIO_SEC {
            return Ok(TranscribeResult {
                text: String::new(),
                elapsed_ms: 0,
                provider: String::new(),
            });
        }
        if !has_voice_activity(audio, SAMPLE_RATE) {
            return Ok(TranscribeResult {
                text: String::new(),
                elapsed_ms: 0,
                provider: String::new(),
            });
        }

        let t0 = Instant::now();
        let chunks = split_audio_at_silence(audio, SAMPLE_RATE, MAX_SINGLE_CHUNK_SEC);

        let mut rt = self.runtime.lock();
        self.ensure_loaded_with_runtime(&mut rt)?;
        let handle = rt
            .handle
            .as_ref()
            .ok_or_else(|| "语音识别模型尚未就绪".to_string())?;
        let provider = self.meta.lock().provider_label.clone();

        let mut merged = String::new();
        for chunk in chunks {
            unsafe {
                let stream = (handle.api.create_stream)(handle.ptr);
                if stream.is_null() {
                    continue;
                }
                (handle.api.accept_waveform)(
                    stream,
                    SAMPLE_RATE,
                    chunk.as_ptr(),
                    chunk.len() as c_int,
                );
                (handle.api.decode_stream)(handle.ptr, stream);
                let result = (handle.api.get_result)(stream);
                if !result.is_null() {
                    let text_ptr = (*result).text;
                    if !text_ptr.is_null() {
                        let raw_seg = CStr::from_ptr(text_ptr).to_string_lossy();
                        let seg = strip_qwen3_control_prefix(&raw_seg);
                        if !seg.is_empty() {
                            merged = join_transcript_segments(&merged, &seg);
                        }
                    }
                    (handle.api.destroy_result)(result);
                }
                (handle.api.destroy_stream)(stream);
            }
        }

        Ok(TranscribeResult {
            text: merged,
            elapsed_ms: t0.elapsed().as_millis() as u64,
            provider,
        })
    }
}

fn path_to_cstring(p: &Path) -> Result<CString, String> {
    CString::new(p.to_string_lossy().as_bytes())
        .map_err(|_| format!("模型路径包含非法字符：{}", p.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_segment_join_and_voice_activity() {
        assert_eq!(join_transcript_segments("hello", "world"), "hello world");
        assert_eq!(join_transcript_segments("切换回", "千问引擎"), "切换回千问引擎");

        let mut sparse = vec![0.0f32; 16000 * 10];
        let start = sparse.len() - 6400;
        for v in &mut sparse[start..] {
            *v = 0.006;
        }
        assert!(has_voice_activity(&sparse, SAMPLE_RATE));
        assert!(!has_voice_activity(&vec![0.0f32; 16000 * 2], SAMPLE_RATE));
    }

    #[test]
    fn test_strip_qwen3_control_prefix() {
        assert_eq!(
            strip_qwen3_control_prefix("language Chinese<asr_text>我试试看哈"),
            "我试试看哈"
        );
        assert_eq!(
            strip_qwen3_control_prefix("  language English<asr_text>Hello world<|im_end|>"),
            "Hello world"
        );
        assert_eq!(
            strip_qwen3_control_prefix("language None<asr_text>"),
            ""
        );
        assert_eq!(
            strip_qwen3_control_prefix("<asr_text>直接正文本"),
            "直接正文本"
        );
        // 绝不误删人话中正常说出的英文词 "language"
        assert_eq!(
            strip_qwen3_control_prefix("language model 是大语言模型"),
            "language model 是大语言模型"
        );
    }

    #[test]
    fn test_real_qwen3_ffi_load_and_decode() {
        if resolve_qwen3_model_dir("").is_none() || locate_sherpa_dll().is_none() {
            return;
        }
        let engine = LocalSttEngine::new(
            String::new(),
            &["Codex".into(), "CoT".into(), "Antigravity".into()],
        );
        engine.ensure_loaded().expect("应能通过原生 C API 加载本地千问 Qwen3-ASR 0.6B");
        let status = engine.get_status();
        assert!(status.loaded);
        assert!(status.model_ready);
        // 构造 1 秒轻噪声测试解码管线不崩溃
        let sample: Vec<f32> = (0..16000).map(|i| ((i as f32) * 0.05).sin() * 0.01).collect();
        let res = engine.transcribe(&sample).expect("本地 Qwen3-ASR 解码调用应成功返回");
        assert!(res.elapsed_ms < 15_000);
        // 验证强制重载在 meta 锁内原子置位 loading = true 且重新加载成功后返回的同锁状态严格等于本世代
        let (reload_gen, st_reloading) = engine.begin_force_reload();
        assert!(st_reloading.loading);
        assert!(!st_reloading.loaded);
        assert_eq!(st_reloading.lifecycle_gen, reload_gen);
        match engine.ensure_loaded_for_gen(reload_gen, || true) {
            LoadForGenOutcome::Loaded(st_after) => {
                assert_eq!(st_after.lifecycle_gen, reload_gen);
                assert!(st_after.loaded && !st_after.loading);
            }
            other => panic!("强制重载千问本地模型应成功，实际返回：{:?}", other),
        }
    }

    #[test]
    fn test_settings_update_and_unload_resets_loading_and_error() {
        // 1. 验证旧世代线程绝不会倒写或滞留新世代的 loading/loaded 状态，且卸载同时清空残留 model_dir
        let engine = LocalSttEngine::new(r"Z:\__liuyu_nonexistent_dir__".into(), &[]);
        engine.meta.lock().model_dir = r"C:\stale\model\dir".into();
        let (gen1, st1) = engine.begin_force_reload();
        assert!(st1.loading);
        assert!(!st1.loaded);

        let (gen2, st_unloading) = engine.begin_unload();
        assert!(gen2 > gen1);
        assert!(!st_unloading.loading);
        assert_eq!(st_unloading.lifecycle_gen, gen2);
        let unloaded = engine
            .unload_for_gen(gen2, |_| true)
            .expect("当前世代应成功执行卸载");
        assert!(!unloaded.loading);
        assert!(!unloaded.loaded);
        assert_eq!(unloaded.lifecycle_gen, gen2);
        assert!(engine.meta.lock().model_dir.is_empty());

        // 过期线程 gen1 晚到尝试加载：必须直接返回 Skipped，绝不把 loading 写回 true
        assert_eq!(
            engine.ensure_loaded_for_gen(gen1, || true),
            LoadForGenOutcome::Skipped
        );
        let after_stale = engine.get_status();
        assert!(!after_stale.loading);
        assert!(!after_stale.loaded);

        // 2. 验证同 config_gen 下（如下载完成触发 begin_preload 未改 config_gen），旧世代加载失败/成功回写绝不覆写新世代的 loading 与 last_error
        let (gen_old, _) = engine.begin_preload();
        let snap_cfg_gen = engine.meta.lock().config_gen;
        let (gen_new, st_new) = engine.begin_preload();
        assert_eq!(engine.meta.lock().config_gen, snap_cfg_gen);
        assert!(gen_new > gen_old);
        assert!(st_new.loading);
        {
            let mut m = engine.meta.lock();
            let err_res = LocalSttEngine::apply_load_outcome_locked(
                &mut m,
                snap_cfg_gen,
                gen_old,
                Err("旧世代模型损坏报错".into()),
            );
            assert_eq!(err_res, LoadForGenOutcome::Skipped);
            assert!(m.loading, "旧世代失败绝不能把新世代 loading 改回 false");
            assert!(m.last_error.is_empty(), "旧世代失败绝不能覆写新世代 last_error");

            let ok_res = LocalSttEngine::apply_load_outcome_locked(
                &mut m,
                snap_cfg_gen,
                gen_old,
                Ok(("dir".into(), "CPU".into())),
            );
            assert_eq!(ok_res, LoadForGenOutcome::Skipped);
            assert!(m.loading && !m.loaded && m.needs_reload);

            // 当前世代正常落盘时，返回快照的 lifecycle_gen 严格等于 gen_new
            let cur_ok = LocalSttEngine::apply_load_outcome_locked(
                &mut m,
                snap_cfg_gen,
                gen_new,
                Ok(("dir_new".into(), "CPU".into())),
            );
            match cur_ok {
                LoadForGenOutcome::Loaded(st) => {
                    assert_eq!(st.lifecycle_gen, gen_new);
                    assert!(st.loaded && !st.loading);
                }
                other => panic!("当前世代成功落盘应返回 Loaded，实际：{:?}", other),
            }
        }

        // 3. 验证当前世代派生失败或中止时 abort_lifecycle_if_current 能安全清零 loading，且过期世代不误清
        let (gen3, st3) = engine.begin_force_reload();
        assert!(st3.loading);
        assert!(engine.abort_lifecycle_if_current(gen1).is_none());
        assert!(engine.get_status().loading);
        let aborted = engine
            .abort_lifecycle_if_current(gen3)
            .expect("当前世代中止应清零 loading");
        assert!(!aborted.loading);
        assert_eq!(aborted.lifecycle_gen, gen3);

        // 4. 验证 update_settings 自动清空旧报错
        {
            let mut m = engine.meta.lock();
            m.last_error = "旧报错".into();
        }
        assert!(engine.update_settings(r"Z:\__liuyu_nonexistent_dir__", &["流语".into()]));
        assert!(engine.get_status().last_error.is_empty());
    }
}
