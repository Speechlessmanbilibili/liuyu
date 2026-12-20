//! 纯 Rust 动态加载 sherpa-onnx-c-api.dll 运行本地千问 Qwen3-ASR 0.6B 模型。
//!
//! 直接对齐 sherpa-onnx 2.0.4 官方 c-api.h 的 C ABI 布局，零 Python 依赖，
//! 内置 200 ms 短窗语音活动检测、静音低谷切分、跨段英文防粘连拼接与在线模型下载解压。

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
    dir.is_dir() && QWEN3_REQUIRED_FILES.iter().all(|rel| dir.join(rel).is_file())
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
    if !custom_dir.trim().is_empty() {
        candidates.push(PathBuf::from(custom_dir.trim()));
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

#[derive(Clone, Debug)]
pub struct SttStatus {
    pub loaded: bool,
    pub loading: bool,
    pub model_ready: bool,
    pub model_dir: String,
    pub provider_label: String,
    pub last_error: String,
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
}

struct SttRuntime {
    api: Option<Arc<SherpaApi>>,
    handle: Option<RecognizerHandle>,
}

/// 线程安全的本地千问 Qwen3-ASR 0.6B 原生语音识别引擎。
/// 采用轻量元数据锁（meta）与重量级加载/推理锁（runtime）分离设计，确保 UI 查状态和改配置永不阻塞。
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

    /// 仅访问轻量元数据锁，微秒级返回，永不阻塞主线程 UI
    pub fn get_status(&self) -> SttStatus {
        let m = self.meta.lock();
        let resolved = resolve_qwen3_model_dir(&m.custom_dir);
        SttStatus {
            loaded: m.loaded && !m.needs_reload,
            loading: m.loading,
            model_ready: resolved.is_some(),
            model_dir: if !m.model_dir.is_empty() {
                m.model_dir.clone()
            } else {
                resolved
                    .map(|p| p.to_string_lossy().to_string())
                    .unwrap_or_default()
            },
            provider_label: m.provider_label.clone(),
            last_error: m.last_error.clone(),
        }
    }

    /// 仅当模型目录或热词列表实际发生变化时才标记需后台重载，修改无关设置零开销零阻塞
    pub fn update_settings(&self, custom_dir: &str, hotwords: &[String]) -> bool {
        let new_sig = Self::hotwords_signature(hotwords);
        let mut m = self.meta.lock();
        let changed = m.custom_dir != custom_dir || m.hotwords_sig != new_sig;
        m.custom_dir = custom_dir.to_string();
        m.hotwords_sig = new_sig;
        if changed {
            m.needs_reload = true;
            m.loaded = false;
            m.provider_label.clear();
            m.config_gen = m.config_gen.wrapping_add(1).max(1);
        }
        changed
    }

    /// 标记即将进入常规预热加载态，便于后台线程在拿推理锁前即可向界面广播“正在加载……”
    pub fn mark_loading_pending(&self) {
        let mut m = self.meta.lock();
        if !m.loaded || m.needs_reload {
            m.loading = true;
            m.last_error.clear();
        }
    }

    /// 无条件标记强制重载并立即进入 loading = true（供“重新加载”按钮先广播加载态再执行重载）
    pub fn mark_force_reload_pending(&self) {
        let mut m = self.meta.lock();
        m.needs_reload = true;
        m.loaded = false;
        m.loading = true;
        m.last_error.clear();
        m.config_gen = m.config_gen.wrapping_add(1).max(1);
    }

    fn ensure_loaded_with_runtime(&self, rt: &mut SttRuntime) -> Result<(), String> {
        let (custom_dir, hotwords_sig, load_gen) = {
            let mut m = self.meta.lock();
            if rt.handle.is_some() && !m.needs_reload {
                m.loading = false;
                return Ok(());
            }
            m.loading = true;
            m.last_error.clear();
            (m.custom_dir.clone(), m.hotwords_sig.clone(), m.config_gen)
        };

        // 先卸载旧句柄释放内存再创建新实例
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
        match res {
            Ok((dir_str, prov_label)) => {
                m.model_dir = dir_str;
                m.provider_label = prov_label;
                if m.config_gen == load_gen {
                    m.loaded = true;
                    m.needs_reload = false;
                    m.loading = false;
                    m.last_error.clear();
                } else {
                    // 加载期间配置已再次更新，保留 needs_reload 并复位 loading，交给后续重载线程按新配置重装
                    m.loaded = false;
                    m.loading = false;
                    m.needs_reload = true;
                }
                Ok(())
            }
            Err(err) => {
                m.loading = false;
                m.loaded = false;
                m.last_error = err.clone();
                Err(err)
            }
        }
    }

    pub fn ensure_loaded(&self) -> Result<(), String> {
        let mut rt = self.runtime.lock();
        self.ensure_loaded_with_runtime(&mut rt)
    }

    /// 在持有 runtime 互斥锁的前提下复核期望态后再加载，根除预热、重载与卸载之间的跨线程 TOCTOU 竞态
    pub fn ensure_loaded_if<F>(&self, should_proceed: F) -> Result<bool, String>
    where
        F: FnOnce() -> bool,
    {
        let mut rt = self.runtime.lock();
        if !should_proceed() {
            let mut m = self.meta.lock();
            m.loading = false;
            return Ok(false);
        }
        self.ensure_loaded_with_runtime(&mut rt)?;
        Ok(true)
    }

    /// 在持有 runtime 互斥锁的前提下复核期望态后再卸载千问句柄释放约 1 GB 内存，避免晚到卸载误杀新热好的模型
    pub fn unload_if<F>(&self, should_proceed: F) -> bool
    where
        F: FnOnce() -> bool,
    {
        let mut rt = self.runtime.lock();
        if !should_proceed() {
            return false;
        }
        rt.handle = None;
        let mut m = self.meta.lock();
        m.loaded = false;
        m.loading = false;
        m.needs_reload = false;
        m.provider_label.clear();
        m.last_error.clear();
        m.config_gen = m.config_gen.wrapping_add(1).max(1);
        true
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
                        let seg = CStr::from_ptr(text_ptr).to_string_lossy().trim().to_string();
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
        assert!(res.elapsed_ms < 10_000);
        // 验证强制重载能立即广播 loading = true 且重新加载成功后恢复就绪
        engine.mark_force_reload_pending();
        let st_reloading = engine.get_status();
        assert!(st_reloading.loading);
        assert!(!st_reloading.loaded);
        engine.ensure_loaded().expect("强制重载千问本地模型应成功");
        let st_after = engine.get_status();
        assert!(st_after.loaded && !st_after.loading);
    }
}
