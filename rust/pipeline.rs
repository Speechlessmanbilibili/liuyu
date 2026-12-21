//! 流语纯 Rust 零延迟听写核心管线。
//!
//! 核心实时性与并发安全设计：
//! 1. 按下快捷键后 < 0.1 ms 内先切换状态并广播 UiEvent::OverlayChanged，零轮询唤醒常驻 GPU 的 GPUI 顶部浮条；
//! 2. 麦克风打开与本地千问 0.6B 转写完全在后台线程异步进行，携带 session_id 防止跨会话误关麦；
//! 3. 彻底不静音 Windows 系统外放音量（仅尊重用户可选的自身轻提示音）；
//! 4. 录音阶段与后台识别/云端听音微校对完全解耦：上一句结束进入后台整理期间，随时按下快捷键可立即开启下一句录音；
//! 5. 引入单调提交序号 `commit_seq` 与有序进框队列（CommitQueueState）：多句并行识别、绝不丢弃上一句，严格按开口顺序 1 → 2 → 3 顺次进框；若期间已切换至其他窗口，则自动安全留存剪贴板防错窗口误输入。

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use chrono::Local;
use parking_lot::Mutex;
use tokio::runtime::Runtime;
use tokio::sync::mpsc::{self, UnboundedReceiver, UnboundedSender};

use crate::audio::{
    list_input_devices, AudioDeviceInfo, AudioLevel, AudioRecorder, TARGET_SAMPLE_RATE,
};
use crate::config::{resolve_gemini_api_key, ConfigManager, LiuyuConfig, ProfileConfig};
use crate::context::{resolve_context_profile, ForegroundContext};
use crate::gemini_stt::GeminiSttEngine;
use crate::hotkeys::{format_hotkey_label, GlobalHotkeyManager, HotkeyConfig, HotkeyEvent};
use crate::injector::{
    compute_incremental_diff, InjectOutcome, TargetEditability, TextInjector,
};
use crate::llm::{download_qwen3_model, ConnectionTestResult, DownloadProgress, LlmPolisher};
use crate::sherpa::{
    find_silence_split_point, has_voice_activity, join_transcript_segments, LoadForGenOutcome,
    LocalSttEngine, SttStatus,
};
use crate::text_norm::{
    apply_offline_lexicon, map_text_outside_voice_tags, normalize_chinese_numbers,
    normalize_chinese_numbers_ex,
};
use crate::windows_app::{get_foreground_window_hwnd, play_soft_chime};

fn join_segments_list(segs: &[String]) -> String {
    segs.iter()
        .fold(String::new(), |acc, seg| join_transcript_segments(&acc, seg))
}

const MAX_RECORDS: usize = 20;
const STREAMING_POLL_INTERVAL_MS: u64 = 220;
const STREAMING_MIN_AUDIO_SAMPLES: usize = (TARGET_SAMPLE_RATE as usize) * 45 / 100; // 0.45 秒
const STREAMING_ROLLOVER_SAMPLES: usize = (TARGET_SAMPLE_RATE as usize) * 14; // 14 秒强制滚动切分
const STREAMING_SOFT_PAUSE_SAMPLES: usize = (TARGET_SAMPLE_RATE as usize) * 6; // 6 秒后遇静音自然切分

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PipelinePhase {
    Idle,
    Recording,
    Processing,
}

#[derive(Clone, Debug)]
pub struct DictationRecord {
    pub id: u64,
    pub timestamp: String,
    pub raw_text: String,
    pub final_text: String,
    pub mode: String, // "audio_enhance" | "agent_raw" | "llm" | "local_llm" | "verbatim" | "fallback_raw" | "short_raw"
    pub emotion: Option<String>,
    pub app_name: String,
    pub stt_ms: u64,
    pub llm_ms: u64,
    pub note: String,
}

#[derive(Clone, Debug)]
pub struct OverlaySnapshot {
    pub phase: PipelinePhase,
    pub is_agent_context: bool,
    pub app_name: String,
    pub stop_hint: String,
    pub preview_text: String,
    pub show_overlay: bool,
    pub overlay_show_preview: bool,
    pub overlay_position: String,
}

#[derive(Clone, Debug)]
pub enum UiEvent {
    OverlayChanged(OverlaySnapshot),
    AudioLevel(AudioLevel),
    SttStatusChanged(SttStatus),
    DownloadProgress(DownloadProgress),
    RecordAdded(DictationRecord),
    ConfigChanged(LiuyuConfig),
    MicMonitoringChanged(bool),
    Notice { message: String, is_error: bool },
}

/// 单次听写会话专属的注入协调状态，串行保护流式打字、最终收尾修正与 Esc 取消
struct SessionInjectState {
    /// 已通过 SendInput 真实注入目标输入框的文本基线
    injected_text: String,
    /// 上一次自动注入完成后的真实用户按键序号；若此后出现人工编辑按键则禁止退格改写
    last_injected_keyseq: u64,
    /// 本次会话期间是否检测到主人手动敲击编辑键盘
    user_edited_manually: bool,
    /// 本次会话是否已被 Esc 显式取消
    cancelled: bool,
    /// 流式模式在首次打字前探测到目标属于黑盒 Unknown 窗口，收尾时同步留存剪贴板兜底
    streaming_unknown_target: bool,
}

struct ActiveSession {
    session_id: u64,
    hook_gen: u64,
    is_toggle: bool,
    /// 正在同步排空本会话音频缓冲区，阻止新会话在排空完成前抢先开麦
    stopping: bool,
    target_hwnd: isize,
    profile: ProfileConfig,
    context: ForegroundContext,
    config_snapshot: LiuyuConfig,
    /// 已锁定切分的音频样本偏移
    cursor_samples: usize,
    /// 已锁定切分的识别片段（供流式收尾零重算拼接）
    committed_raw_segments: Vec<String>,
    /// 供顶部浮条和主窗展示的实时文本（与实际注入基线严格解耦）
    preview_text: String,
    /// 本会话专属注入协调锁
    inject_coord: Arc<Mutex<SessionInjectState>>,
    started_at: Instant,
}

struct RuntimeState {
    active: Option<ActiveSession>,
    /// 最近一次转入后台整理的上下文信息（供 Processing 悬浮条展示应用名与 AI 标识）
    last_processing_context: Option<(bool, String)>,
    records: VecDeque<DictationRecord>,
    last_final_text: String,
    last_raw_text: String,
    downloading_model: bool,
    monitoring_mic: bool,
}

impl Default for RuntimeState {
    fn default() -> Self {
        Self {
            active: None,
            last_processing_context: None,
            records: VecDeque::with_capacity(MAX_RECORDS),
            last_final_text: String::new(),
            last_raw_text: String::new(),
            downloading_model: false,
            monitoring_mic: false,
        }
    }
}

struct ReadyCommitPayload {
    session_id: u64,
    target_hwnd: isize,
    cfg: LiuyuConfig,
    context: ForegroundContext,
    inject_coord: Arc<Mutex<SessionInjectState>>,
    raw_text: String,
    final_text: String,
    mode: String,
    emotion: Option<String>,
    stt_ms: u64,
    llm_ms: u64,
    base_note: String,
}

enum ReadyCommit {
    Deliver(Box<ReadyCommitPayload>),
    Skip { notice_err: Option<String> },
}

/// 严格按单调提交序号 `1 → 2 → 3` 顺序排空的并发提交队列
struct CommitQueueState<T> {
    next_seq: u64,
    ready: BTreeMap<u64, T>,
    draining: bool,
}

impl<T> CommitQueueState<T> {
    fn new() -> Self {
        Self {
            next_seq: 1,
            ready: BTreeMap::new(),
            draining: false,
        }
    }

    /// 投递一条已完成项；若当前尚无线程在排空且已就绪队首序号，则认领排空权返回 true
    fn insert_and_try_claim_drain(&mut self, seq: u64, item: T) -> bool {
        self.ready.insert(seq, item);
        if self.draining || !self.ready.contains_key(&self.next_seq) {
            return false;
        }
        self.draining = true;
        true
    }

    /// 弹出当前队首项并推进 `next_seq`；若队首尚未就绪则释放排空权并返回 None
    fn pop_next_or_release(&mut self) -> Option<T> {
        if let Some(item) = self.ready.remove(&self.next_seq) {
            self.next_seq = self.next_seq.saturating_add(1);
            Some(item)
        } else {
            self.draining = false;
            None
        }
    }
}

/// RAII 兜底守卫：确保后台识别线程无论提前返回、空音频还是意外 panic，均会按序交还提交槽位，绝不卡死后续句子
struct CommitSlotGuard {
    pipeline: Arc<DictationPipeline>,
    commit_seq: u64,
    submitted: bool,
}

impl CommitSlotGuard {
    fn new(pipeline: Arc<DictationPipeline>, commit_seq: u64) -> Self {
        Self {
            pipeline,
            commit_seq,
            submitted: false,
        }
    }

    fn submit(mut self, item: ReadyCommit) {
        self.submitted = true;
        self.pipeline.submit_and_drain_commit(self.commit_seq, item);
    }
}

impl Drop for CommitSlotGuard {
    fn drop(&mut self) {
        if !self.submitted {
            self.pipeline.submit_and_drain_commit(
                self.commit_seq,
                ReadyCommit::Skip { notice_err: None },
            );
        }
    }
}

/// RAII 待提交计数扣减守卫：确保 `execute_ready_commit` 无论提前返回还是意外 panic 均必扣减 `pending_commits` 并刷新浮条，绝不滞留 Processing
struct PendingCommitGuard<'a> {
    pipeline: &'a DictationPipeline,
    active: bool,
}

impl<'a> PendingCommitGuard<'a> {
    fn new(pipeline: &'a DictationPipeline) -> Self {
        Self {
            pipeline,
            active: true,
        }
    }

    fn disarm(&mut self) {
        self.active = false;
    }
}

impl Drop for PendingCommitGuard<'_> {
    fn drop(&mut self) {
        if self.active {
            self.pipeline.decrement_pending_commit();
            self.pipeline.emit_overlay();
        }
    }
}

/// RAII 排空标志复位守卫：防止排空期间意外 panic 导致 `draining` 永久卡在 true
struct DrainReleaseGuard<'a> {
    queue: &'a Mutex<CommitQueueState<ReadyCommit>>,
    active: bool,
}

impl<'a> DrainReleaseGuard<'a> {
    fn disarm(&mut self) {
        self.active = false;
    }
}

impl Drop for DrainReleaseGuard<'_> {
    fn drop(&mut self) {
        if self.active {
            self.queue.lock().draining = false;
        }
    }
}

/// 全局共享听写后端控制器（供 GPUI 主窗口、顶部悬浮条与全局快捷键直接调用）
pub struct DictationPipeline {
    pub config: Arc<ConfigManager>,
    pub stt: Arc<LocalSttEngine>,
    pub gemini_stt: Arc<GeminiSttEngine>,
    pub audio: Arc<AudioRecorder>,
    pub injector: Arc<TextInjector>,
    pub llm: Arc<LlmPolisher>,
    pub tokio_rt: Arc<Runtime>,
    hotkeys: Mutex<Option<Arc<GlobalHotkeyManager>>>,
    state: Mutex<RuntimeState>,
    commit_queue: Mutex<CommitQueueState<ReadyCommit>>,
    session_counter: AtomicU64,
    commit_seq_counter: AtomicU64,
    pending_commits: AtomicUsize,
    record_counter: AtomicU64,
    shutting_down: AtomicBool,
    ui_tx: UnboundedSender<UiEvent>,
}

impl DictationPipeline {
    pub fn create() -> Result<(Arc<Self>, UnboundedReceiver<UiEvent>), String> {
        let (ui_tx, ui_rx) = mpsc::unbounded_channel();
        let config = Arc::new(ConfigManager::new(None));
        let cfg = config.get();

        let stt = Arc::new(LocalSttEngine::new(
            cfg.qwen_model_dir.clone(),
            &cfg.effective_qwen_hotwords(),
        ));
        let gemini_stt = Arc::new(GeminiSttEngine::new());

        let level_tx = ui_tx.clone();
        let audio = Arc::new(AudioRecorder::new(
            cfg.audio_input_device.clone(),
            cfg.keep_mic_warm,
            cfg.pre_roll_ms,
            Arc::new(move |lvl| {
                let _ = level_tx.send(UiEvent::AudioLevel(lvl));
            }),
        ));

        let tokio_rt = Arc::new(
            tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .enable_all()
                .thread_name("liuyu-async")
                .build()
                .map_err(|e| format!("初始化异步运行时失败：{}", e))?,
        );

        let pipeline = Arc::new(Self {
            config,
            stt,
            gemini_stt,
            audio,
            injector: Arc::new(TextInjector::new()),
            llm: Arc::new(LlmPolisher::new()),
            tokio_rt,
            hotkeys: Mutex::new(None),
            state: Mutex::new(RuntimeState::default()),
            commit_queue: Mutex::new(CommitQueueState::new()),
            session_counter: AtomicU64::new(0),
            commit_seq_counter: AtomicU64::new(0),
            pending_commits: AtomicUsize::new(0),
            record_counter: AtomicU64::new(0),
            shutting_down: AtomicBool::new(false),
            ui_tx,
        });

        // 安装全局低级键盘快捷键钩子
        let hk_cfg = HotkeyConfig {
            recording_mode: cfg.recording_mode.clone(),
            push_to_talk_key: cfg.push_to_talk_key.clone(),
            paste_last_key: cfg.paste_last_key.clone(),
            paste_last_raw_key: cfg.paste_last_raw_key.clone(),
        };
        let weak_self = Arc::downgrade(&pipeline);
        let hk_mgr = Arc::new(GlobalHotkeyManager::start(hk_cfg, move |ev| {
            if let Some(p) = weak_self.upgrade() {
                p.handle_hotkey_event(ev);
            }
        })?);
        *pipeline.hotkeys.lock() = Some(hk_mgr);

        // 后台预热本地千问 Qwen3-ASR 0.6B 模型
        pipeline.spawn_preload_stt();

        Ok((pipeline, ui_rx))
    }

    fn current_phase_locked(&self, st: &RuntimeState) -> PipelinePhase {
        if st.active.as_ref().is_some_and(|a| !a.stopping) {
            PipelinePhase::Recording
        } else if st.active.is_some() || self.pending_commits.load(Ordering::Acquire) > 0 {
            PipelinePhase::Processing
        } else {
            PipelinePhase::Idle
        }
    }

    fn current_user_keystroke_seq(&self) -> u64 {
        if let Some(hk) = self.hotkeys.lock().as_ref() {
            hk.user_keystroke_seq().load(Ordering::Acquire)
        } else {
            0
        }
    }

    pub fn spawn_preload_stt(self: &Arc<Self>) {
        if self.shutting_down.load(Ordering::Acquire) {
            return;
        }
        // 在 meta 锁内原子递增世代并置位 loading，先入队 pending 再派生后台线程；
        // 后台线程直接广播同锁构建的本世代状态，绝不再二次调 get_status()，彻底杜绝偷读新世代号
        let (lifecycle_gen, pending_status) = self.stt.begin_preload();
        let _ = self.ui_tx.send(UiEvent::SttStatusChanged(pending_status));

        let p = Arc::clone(self);
        let spawned = thread::Builder::new()
            .name("liuyu-stt-preload".into())
            .spawn(move || {
                match p.stt.ensure_loaded_for_gen(lifecycle_gen, || {
                    !p.shutting_down.load(Ordering::Acquire)
                }) {
                    LoadForGenOutcome::Loaded(st) | LoadForGenOutcome::Failed(_, st) => {
                        let _ = p.ui_tx.send(UiEvent::SttStatusChanged(st));
                    }
                    LoadForGenOutcome::Skipped => {}
                }
            });
        if spawned.is_err() {
            if let Some(st) = self.stt.abort_lifecycle_if_current(lifecycle_gen) {
                let _ = self.ui_tx.send(UiEvent::SttStatusChanged(st));
            }
        }
    }

    /// 当用户将自定义模型目录指向未就绪路径时，按原子世代同步广播 `loading = false` 并在后台安全卸载旧句柄释放内存
    fn spawn_unload_stt_if_not_ready(self: &Arc<Self>) {
        if self.shutting_down.load(Ordering::Acquire) {
            return;
        }
        let (lifecycle_gen, unloaded_pending_status) = self.stt.begin_unload();
        let _ = self
            .ui_tx
            .send(UiEvent::SttStatusChanged(unloaded_pending_status));
        let p = Arc::clone(self);
        let _ = thread::Builder::new()
            .name("liuyu-stt-unload".into())
            .spawn(move || {
                if let Some(st) = p.stt.unload_for_gen(lifecycle_gen, |model_ready| {
                    !p.shutting_down.load(Ordering::Acquire) && !model_ready
                }) {
                    let _ = p.ui_tx.send(UiEvent::SttStatusChanged(st));
                }
            });
    }

    /// 强制卸载现有识别器句柄并在后台重新加载本地千问 0.6B 模型（全链路受原子世代保护）
    pub fn spawn_force_reload_stt(self: &Arc<Self>) {
        if self.shutting_down.load(Ordering::Acquire) {
            return;
        }
        let (lifecycle_gen, pending_status) = self.stt.begin_force_reload();
        let _ = self.ui_tx.send(UiEvent::SttStatusChanged(pending_status));

        let p = Arc::clone(self);
        let spawned = thread::Builder::new()
            .name("liuyu-stt-reload".into())
            .spawn(move || {
                match p.stt.ensure_loaded_for_gen(lifecycle_gen, || {
                    !p.shutting_down.load(Ordering::Acquire)
                }) {
                    LoadForGenOutcome::Loaded(st) => {
                        let _ = p.ui_tx.send(UiEvent::SttStatusChanged(st));
                    }
                    LoadForGenOutcome::Failed(err, st) => {
                        let _ = p.ui_tx.send(UiEvent::SttStatusChanged(st));
                        if p.stt.is_lifecycle_current(lifecycle_gen) {
                            let _ = p.ui_tx.send(UiEvent::Notice {
                                message: err,
                                is_error: true,
                            });
                        }
                    }
                    LoadForGenOutcome::Skipped => {}
                }
            });
        if spawned.is_err() {
            if let Some(st) = self.stt.abort_lifecycle_if_current(lifecycle_gen) {
                let _ = self.ui_tx.send(UiEvent::SttStatusChanged(st));
            }
        }
    }

    pub fn get_overlay_snapshot(&self) -> OverlaySnapshot {
        let cfg = self.config.get();
        let st = self.state.lock();
        let phase = self.current_phase_locked(&st);
        if let Some(sess) = &st.active {
            let stop_hint = if sess.is_toggle {
                format!(
                    "按{}结束",
                    format_hotkey_label(&sess.config_snapshot.push_to_talk_key)
                )
            } else {
                format!(
                    "松开{}结束",
                    format_hotkey_label(&sess.config_snapshot.push_to_talk_key)
                )
            };
            OverlaySnapshot {
                phase,
                is_agent_context: sess.context.is_agent_context,
                app_name: sess.context.process_name.clone(),
                stop_hint,
                preview_text: sess.preview_text.clone(),
                show_overlay: cfg.show_overlay,
                overlay_show_preview: cfg.overlay_show_preview,
                overlay_position: cfg.overlay_position.clone(),
            }
        } else if phase == PipelinePhase::Processing {
            let (is_agent, app_name) = st
                .last_processing_context
                .clone()
                .unwrap_or((false, String::new()));
            OverlaySnapshot {
                phase,
                is_agent_context: is_agent,
                app_name,
                stop_hint: String::new(),
                preview_text: String::new(),
                show_overlay: cfg.show_overlay,
                overlay_show_preview: cfg.overlay_show_preview,
                overlay_position: cfg.overlay_position.clone(),
            }
        } else {
            OverlaySnapshot {
                phase: PipelinePhase::Idle,
                is_agent_context: false,
                app_name: String::new(),
                stop_hint: String::new(),
                preview_text: String::new(),
                show_overlay: cfg.show_overlay,
                overlay_show_preview: cfg.overlay_show_preview,
                overlay_position: cfg.overlay_position.clone(),
            }
        }
    }

    fn emit_overlay(&self) {
        let snap = self.get_overlay_snapshot();
        let _ = self.ui_tx.send(UiEvent::OverlayChanged(snap));
    }

    pub fn list_records(&self) -> Vec<DictationRecord> {
        self.state.lock().records.iter().cloned().collect()
    }

    pub fn list_audio_devices(&self) -> Vec<AudioDeviceInfo> {
        list_input_devices()
    }

    pub fn is_downloading_model(&self) -> bool {
        self.state.lock().downloading_model
    }

    pub fn set_mic_monitoring(&self, enabled: bool) -> Result<(), String> {
        self.audio.set_monitoring(enabled)?;
        self.state.lock().monitoring_mic = enabled;
        Ok(())
    }

    /// 原子更新配置，仅在相关配置确实变更时联动快捷键、麦克风或千问 0.6B 模型
    pub fn update_config<F>(self: &Arc<Self>, mutate: F) -> Result<LiuyuConfig, String>
    where
        F: FnOnce(&mut LiuyuConfig),
    {
        let prev = self.config.get();
        let next = self.config.update(mutate)?;

        // 1. 快捷键配置热更新：先更新钩子配置并递增世代，再平稳取消当前录音
        if prev.recording_mode != next.recording_mode
            || prev.push_to_talk_key != next.push_to_talk_key
            || prev.paste_last_key != next.paste_last_key
            || prev.paste_last_raw_key != next.paste_last_raw_key
        {
            if let Some(hk) = self.hotkeys.lock().as_ref() {
                hk.update_config(HotkeyConfig {
                    recording_mode: next.recording_mode.clone(),
                    push_to_talk_key: next.push_to_talk_key.clone(),
                    paste_last_key: next.paste_last_key.clone(),
                    paste_last_raw_key: next.paste_last_raw_key.clone(),
                });
            }
            let is_recording = self.state.lock().active.as_ref().is_some_and(|a| !a.stopping);
            if is_recording {
                self.cancel_recording_internal(0, false);
            }
        }

        // 2. 麦克风设备、预热或预卷变更时热重载音频配置，异常及时反馈给界面
        if prev.audio_input_device != next.audio_input_device
            || prev.keep_mic_warm != next.keep_mic_warm
            || prev.pre_roll_ms != next.pre_roll_ms
        {
            if let Err(err) = self.audio.reconfigure(
                next.audio_input_device.clone(),
                next.keep_mic_warm,
                next.pre_roll_ms,
            ) {
                self.state.lock().monitoring_mic = false;
                let _ = self.ui_tx.send(UiEvent::MicMonitoringChanged(false));
                let _ = self.ui_tx.send(UiEvent::Notice {
                    message: format!("更新麦克风失败：{}", err),
                    is_error: true,
                });
            }
        }

        // 3. 联动本地千问 0.6B 路径与热词热更新（由 spawn_preload_stt / spawn_unload_stt_if_not_ready 原子广播权威状态，避免前置中间态抖动）
        let qwen_hw = next.effective_qwen_hotwords();
        let stt_settings_changed = self.stt.update_settings(&next.qwen_model_dir, &qwen_hw);
        if stt_settings_changed {
            if self.stt.get_status().model_ready {
                self.spawn_preload_stt();
            } else {
                self.spawn_unload_stt_if_not_ready();
            }
        }

        let _ = self.ui_tx.send(UiEvent::ConfigChanged(next.clone()));
        self.emit_overlay();
        Ok(next)
    }

    /// 异步测试 Gemini 云端听音微校对接口连通性与耗时（不阻塞 GPUI 主线程）
    pub fn run_test_gemini_stt<F>(self: &Arc<Self>, on_done: F)
    where
        F: FnOnce(ConnectionTestResult) + Send + 'static,
    {
        let cfg = self.config.get();
        let gem = Arc::clone(&self.gemini_stt);
        self.tokio_rt.spawn(async move {
            let res = gem.test_connection(&cfg).await;
            on_done(res);
        });
    }

    /// 异步测试日常润色大模型连通性（不阻塞 GPUI 主线程）
    pub fn run_test_llm_connection<F>(self: &Arc<Self>, on_done: F)
    where
        F: FnOnce(ConnectionTestResult) + Send + 'static,
    {
        let cfg = self.config.get();
        let llm = Arc::clone(&self.llm);
        self.tokio_rt.spawn(async move {
            let res = llm.test_connection(&cfg).await;
            on_done(res);
        });
    }

    /// 启动本地千问 Qwen3-ASR 0.6B 模型下载并在完成后自动预热加载
    pub fn start_model_download(self: &Arc<Self>) -> Result<(), String> {
        {
            let mut st = self.state.lock();
            if st.downloading_model {
                return Err("千问模型正在下载中，请稍候".into());
            }
            st.downloading_model = true;
        }
        let p = Arc::clone(self);
        let tx = self.ui_tx.clone();
        self.tokio_rt.spawn(async move {
            let tx_prog = tx.clone();
            let res = download_qwen3_model(move |prog| {
                let _ = tx_prog.send(UiEvent::DownloadProgress(prog));
            })
            .await;

            p.state.lock().downloading_model = false;
            match res {
                Ok(_dir) => {
                    p.spawn_preload_stt();
                }
                Err(e) => {
                    let _ = tx.send(UiEvent::DownloadProgress(DownloadProgress {
                        phase: "error".into(),
                        downloaded_bytes: 0,
                        total_bytes: 0,
                        percent: 0.0,
                        message: e,
                    }));
                }
            }
        });
        Ok(())
    }

    fn handle_hotkey_event(self: &Arc<Self>, ev: HotkeyEvent) {
        if self.shutting_down.load(Ordering::Acquire) {
            return;
        }
        match ev {
            HotkeyEvent::StartRecording { is_toggle, hook_gen } => {
                self.start_recording(is_toggle, hook_gen)
            }
            HotkeyEvent::PromoteToToggle { hook_gen } => self.promote_to_toggle(hook_gen),
            HotkeyEvent::StopRecording { hook_gen } => {
                self.stop_recording_internal(hook_gen, false)
            }
            HotkeyEvent::CancelRecording { hook_gen } => {
                self.cancel_recording_internal(hook_gen, false)
            }
            HotkeyEvent::PasteLast => self.paste_last(false),
            HotkeyEvent::PasteLastRaw => self.paste_last(true),
        }
    }

    /// 智能单键模式下短按松手后自动升格为免手按切换态（激活最长录音保护）
    fn promote_to_toggle(&self, hook_gen: u64) {
        let mut st = self.state.lock();
        if let Some(sess) = &mut st.active {
            if !sess.stopping && sess.hook_gen == hook_gen {
                sess.is_toggle = true;
            }
        }
    }

    /// 极速启动听写：即使上一句仍在后台识别整理，也可在 < 0.1 ms 内点亮顶部浮条并立即开启下一句录音
    pub fn start_recording(self: &Arc<Self>, is_toggle: bool, hook_gen: u64) {
        if self.shutting_down.load(Ordering::Acquire) {
            return;
        }
        let cfg = self.config.get();
        let (target_hwnd, profile, context) = resolve_context_profile(&cfg);
        let init_keyseq = self.current_user_keystroke_seq();

        let start_slot = {
            let mut st = self.state.lock();
            if st.active.is_some() {
                None
            } else {
                let sid = self.session_counter.fetch_add(1, Ordering::AcqRel) + 1;
                let coord = Arc::new(Mutex::new(SessionInjectState {
                    injected_text: String::new(),
                    last_injected_keyseq: init_keyseq,
                    user_edited_manually: false,
                    cancelled: false,
                    streaming_unknown_target: false,
                }));
                st.active = Some(ActiveSession {
                    session_id: sid,
                    hook_gen,
                    is_toggle,
                    stopping: false,
                    target_hwnd,
                    profile,
                    context,
                    config_snapshot: cfg.clone(),
                    cursor_samples: 0,
                    committed_raw_segments: Vec::new(),
                    preview_text: String::new(),
                    inject_coord: Arc::clone(&coord),
                    started_at: Instant::now(),
                });
                Some((sid, coord))
            }
        };
        let Some((session_id, inject_coord)) = start_slot else {
            // 若旧会话正处于数十毫秒音频排空窗口期导致本次启动被拒，立即反向复位键盘钩子态，杜绝下次按键脱节卡死
            if hook_gen != 0 {
                if let Some(hk) = self.hotkeys.lock().as_ref() {
                    hk.sync_recording_active_if_gen(hook_gen, false);
                }
            }
            return;
        };

        // 1. 第一时间推送 Recording 状态给常驻 GPUI 浮条（0 ms 零轮询直接唤醒 GPU 渲染）
        self.emit_overlay();

        // 2. 仅当主人显式开启自身提示音时异步播轻微提示音，彻底不静音系统外放
        if cfg.audio_feedback {
            play_soft_chime(true, cfg.audio_feedback_volume);
        }

        // 3. 在专属会话线程中立刻打开麦克风并运行录音监控循环
        let p = Arc::clone(self);
        let max_toggle_sec = cfg.max_toggle_seconds.clamp(30, 1800);
        thread::Builder::new()
            .name(format!("liuyu-rec-{}", session_id))
            .spawn(move || {
                {
                    let st = p.state.lock();
                    if st
                        .active
                        .as_ref()
                        .is_none_or(|a| a.session_id != session_id || a.stopping)
                    {
                        return;
                    }
                }

                if let Err(err) = p.audio.start_recording(session_id) {
                    let still_same = {
                        let mut st = p.state.lock();
                        if st
                            .active
                            .as_ref()
                            .is_some_and(|a| a.session_id == session_id && !a.stopping)
                        {
                            st.active = None;
                            true
                        } else {
                            false
                        }
                    };
                    if still_same {
                        if let Some(hk) = p.hotkeys.lock().as_ref() {
                            hk.sync_recording_active_if_gen(hook_gen, false);
                        }
                        p.emit_overlay();
                        let _ = p.ui_tx.send(UiEvent::Notice {
                            message: err,
                            is_error: true,
                        });
                    }
                    return;
                }

                // 若开麦耗时期间用户已经松手结束或取消，仅取消本 session_id，绝不误杀新会话麦克风
                {
                    let st = p.state.lock();
                    if st
                        .active
                        .as_ref()
                        .is_none_or(|a| a.session_id != session_id || a.stopping)
                    {
                        drop(st);
                        p.audio.cancel_recording(session_id);
                        return;
                    }
                }

                p.streaming_worker_loop(session_id, max_toggle_sec, inject_coord);
            })
            .ok();
    }

    fn streaming_worker_loop(
        self: &Arc<Self>,
        session_id: u64,
        max_toggle_sec: u64,
        inject_coord: Arc<Mutex<SessionInjectState>>,
    ) {
        let mut last_audio_len: usize = 0;
        let mut streaming_target_probe: Option<TargetEditability> = None;

        loop {
            thread::sleep(Duration::from_millis(STREAMING_POLL_INTERVAL_MS));
            if self.shutting_down.load(Ordering::Acquire) {
                return;
            }

            let (cfg, cursor, is_toggle, hook_gen, target_hwnd, started_at) = {
                let st = self.state.lock();
                let Some(sess) = &st.active else {
                    return;
                };
                if sess.session_id != session_id || sess.stopping {
                    return;
                }
                (
                    sess.config_snapshot.clone(),
                    sess.cursor_samples,
                    sess.is_toggle,
                    sess.hook_gen,
                    sess.target_hwnd,
                    sess.started_at,
                )
            };

            // 免手按模式达到最大时长保护时自动平稳结束（按世代反向同步复位钩子态）
            if is_toggle && started_at.elapsed() >= Duration::from_secs(max_toggle_sec) {
                self.stop_recording_internal(hook_gen, true);
                return;
            }

            // 说完统一进框模式（默认）：录音期间不做中途转写，保持 0% 录音期推理开销
            if cfg.delivery_mode != "streaming" {
                continue;
            }

            let snapshot = self.audio.snapshot_audio();
            if snapshot.len() <= cursor + STREAMING_MIN_AUDIO_SAMPLES {
                continue;
            }
            if snapshot.len() == last_audio_len {
                continue;
            }
            last_audio_len = snapshot.len();

            let active_slice = &snapshot[cursor..];
            if !has_voice_activity(active_slice, TARGET_SAMPLE_RATE as i32) {
                if active_slice.len() >= STREAMING_ROLLOVER_SAMPLES {
                    let mut st = self.state.lock();
                    if let Some(sess) = &mut st.active {
                        if sess.session_id == session_id && !sess.stopping {
                            sess.cursor_samples = snapshot.len();
                        }
                    }
                }
                continue;
            }

            let mut rolled_chunk: Option<(usize, Vec<f32>)> = None;
            if active_slice.len() >= STREAMING_ROLLOVER_SAMPLES {
                let split_rel =
                    find_silence_split_point(active_slice, TARGET_SAMPLE_RATE as i32, 8.0, 14.0);
                if split_rel >= STREAMING_MIN_AUDIO_SAMPLES {
                    rolled_chunk = Some((cursor + split_rel, active_slice[..split_rel].to_vec()));
                }
            } else if active_slice.len() >= STREAMING_SOFT_PAUSE_SAMPLES {
                let tail_n = (TARGET_SAMPLE_RATE as usize) * 85 / 100;
                if active_slice.len() > tail_n + STREAMING_MIN_AUDIO_SAMPLES {
                    let tail = &active_slice[active_slice.len() - tail_n..];
                    if !has_voice_activity(tail, TARGET_SAMPLE_RATE as i32) {
                        let split_rel = active_slice.len() - tail_n / 2;
                        rolled_chunk =
                            Some((cursor + split_rel, active_slice[..split_rel].to_vec()));
                    }
                }
            }

            if let Some((new_cursor, locked_audio)) = rolled_chunk {
                if let Ok(res) = self.stt.transcribe(&locked_audio) {
                    let seg_text = res.text.trim().to_string();
                    let mut st = self.state.lock();
                    if let Some(sess) = &mut st.active {
                        if sess.session_id == session_id && !sess.stopping {
                            sess.cursor_samples = new_cursor;
                            if !seg_text.is_empty() {
                                sess.committed_raw_segments.push(seg_text);
                            }
                        } else {
                            return;
                        }
                    } else {
                        return;
                    }
                }
            }

            let (cur_cursor, committed_segs) = {
                let st = self.state.lock();
                let Some(sess) = &st.active else {
                    return;
                };
                if sess.session_id != session_id || sess.stopping {
                    return;
                }
                (sess.cursor_samples, sess.committed_raw_segments.clone())
            };

            let tail_audio = if snapshot.len() > cur_cursor {
                &snapshot[cur_cursor..]
            } else {
                &[]
            };
            let tail_text = if tail_audio.len() >= STREAMING_MIN_AUDIO_SAMPLES
                && has_voice_activity(tail_audio, TARGET_SAMPLE_RATE as i32)
            {
                match self.stt.transcribe(tail_audio) {
                    Ok(r) => r.text.trim().to_string(),
                    Err(_) => String::new(),
                }
            } else {
                String::new()
            };

            let mut all_segs = committed_segs;
            if !tail_text.is_empty() {
                all_segs.push(tail_text);
            }
            let raw_preview = join_segments_list(&all_segs);
            if raw_preview.is_empty() {
                continue;
            }

            let qwen_hw = cfg.effective_qwen_hotwords();
            let mut display_text =
                apply_offline_lexicon(&raw_preview, &qwen_hw, &cfg.word_replacements);
            if cfg.enable_local_number_norm {
                display_text = normalize_chinese_numbers(&display_text);
            }

            {
                let mut st = self.state.lock();
                let Some(sess) = &mut st.active else {
                    return;
                };
                if sess.session_id != session_id || sess.stopping {
                    return;
                }
                sess.preview_text = display_text.clone();
            }
            self.emit_overlay();

            if cfg.delivery_mode == "streaming" {
                let mut is_unknown_target = false;
                if cfg.save_to_clipboard_on_no_input {
                    let probe = *streaming_target_probe.get_or_insert_with(|| {
                        self.injector.probe_target_editability(target_hwnd)
                    });
                    match probe {
                        TargetEditability::NotEditable => continue,
                        TargetEditability::Unknown => is_unknown_target = true,
                        TargetEditability::Editable => {}
                    }
                }
                let mut coord = inject_coord.lock();
                if is_unknown_target {
                    coord.streaming_unknown_target = true;
                }
                let still_recording = {
                    let st = self.state.lock();
                    st.active
                        .as_ref()
                        .is_some_and(|a| a.session_id == session_id && !a.stopping)
                };
                if !still_recording || coord.cancelled || coord.user_edited_manually {
                    continue;
                }
                let cur_seq = self.current_user_keystroke_seq();
                if !coord.injected_text.is_empty() && cur_seq > coord.last_injected_keyseq {
                    coord.user_edited_manually = true;
                    continue;
                }
                if GlobalHotkeyManager::is_ctrl_or_alt_held()
                    || coord.injected_text == display_text
                {
                    continue;
                }
                let is_first_inject = coord.injected_text.is_empty();
                let (del_count, add_text) =
                    compute_incremental_diff(&coord.injected_text, &display_text);
                if self.injector.apply_incremental_diff(
                    del_count,
                    &add_text,
                    target_hwnd,
                    cfg.restore_clipboard,
                    cfg.clipboard_restore_delay_ms,
                ) {
                    if is_first_inject {
                        coord.last_injected_keyseq = cur_seq;
                    }
                    coord.injected_text = display_text;
                }
            }
        }
    }

    /// 结束本次录音并将音频立即移交后台并行识别线程，同时分配严格递增的 `commit_seq`；
    /// 排空本段 PCM 后立刻释放录音槽位，使主人 0 ms 即可再次按键开启下一句而不丢弃上一句。
    fn stop_recording_internal(self: &Arc<Self>, expected_hook_gen: u64, sync_hook: bool) {
        let stop_meta = {
            let mut st = self.state.lock();
            let Some(sess) = st.active.as_mut() else {
                return;
            };
            if sess.stopping {
                return;
            }
            if expected_hook_gen != 0 && sess.hook_gen != expected_hook_gen {
                return;
            }
            sess.stopping = true;
            (
                sess.session_id,
                sess.hook_gen,
                sess.config_snapshot.audio_feedback,
                sess.config_snapshot.audio_feedback_volume,
            )
        };
        let (session_id, hook_gen, audio_feedback, audio_feedback_volume) = stop_meta;

        if sync_hook {
            if let Some(hk) = self.hotkeys.lock().as_ref() {
                hk.sync_recording_active_if_gen(hook_gen, false);
            }
        }
        // 第一时间让浮条切入 Processing 态
        self.emit_overlay();

        if audio_feedback {
            play_soft_chime(false, audio_feedback_volume);
        }

        // 先在 `stopping = true` 保护下排空本会话音频，确保不会与下一句开麦竞态
        let audio_samples = self.audio.stop_recording(session_id);

        // 在同一把锁内原子取出活跃会话、登记后台待提交计数并分配单调提交序号，零空窗且无跳号
        let handoff = {
            let mut st = self.state.lock();
            if st
                .active
                .as_ref()
                .is_none_or(|a| a.session_id != session_id)
            {
                return;
            }
            let sess = st.active.take().unwrap();
            let commit_seq = self.commit_seq_counter.fetch_add(1, Ordering::AcqRel) + 1;
            self.pending_commits.fetch_add(1, Ordering::AcqRel);
            st.last_processing_context = Some((
                sess.context.is_agent_context,
                sess.context.process_name.clone(),
            ));
            (sess, commit_seq)
        };
        let (sess, commit_seq) = handoff;

        let p = Arc::clone(self);
        let spawn_res = thread::Builder::new()
            .name(format!("liuyu-fin-{}", session_id))
            .spawn(move || {
                let guard = CommitSlotGuard::new(Arc::clone(&p), commit_seq);
                p.run_finalize_worker(sess, audio_samples, guard);
            });

        if let Err(err) = spawn_res {
            self.submit_and_drain_commit(
                commit_seq,
                ReadyCommit::Skip {
                    notice_err: Some(format!("启动后台识别线程失败：{}", err)),
                },
            );
        }
    }

    /// 后台识别、云端听音微校对与日常润色并行工作线程；完成后统一交由有序进框队列按 `commit_seq` 落盘进框
    fn run_finalize_worker(
        self: &Arc<Self>,
        mut sess: ActiveSession,
        audio_samples: Vec<f32>,
        guard: CommitSlotGuard,
    ) {
        if self.shutting_down.load(Ordering::Acquire) || sess.inject_coord.lock().cancelled {
            guard.submit(ReadyCommit::Skip { notice_err: None });
            return;
        }

        let stt_started = Instant::now();
        let tail_slice = if audio_samples.len() > sess.cursor_samples {
            &audio_samples[sess.cursor_samples..]
        } else {
            &[]
        };

        let mut stt_error: Option<String> = None;
        if tail_slice.len() >= (TARGET_SAMPLE_RATE as usize) / 5
            && has_voice_activity(tail_slice, TARGET_SAMPLE_RATE as i32)
        {
            match self.stt.transcribe(tail_slice) {
                Ok(res) => {
                    let t = res.text.trim();
                    if !t.is_empty() {
                        sess.committed_raw_segments.push(t.to_string());
                    }
                }
                Err(e) => {
                    stt_error = Some(e);
                }
            }
        }
        let stt_ms = stt_started.elapsed().as_millis() as u64;
        let mut raw_text = join_segments_list(&sess.committed_raw_segments);

        // 若尾段转写偶发空结果但流式阶段已在框内打出有效草稿，用已注入草稿兜底入库
        if raw_text.trim().is_empty() {
            let fallback_draft = sess.inject_coord.lock().injected_text.trim().to_string();
            if !fallback_draft.is_empty() {
                raw_text = fallback_draft;
            }
        }

        if raw_text.trim().is_empty() {
            guard.submit(ReadyCommit::Skip {
                notice_err: stt_error,
            });
            return;
        }

        if self.shutting_down.load(Ordering::Acquire) || sess.inject_coord.lock().cancelled {
            guard.submit(ReadyCommit::Skip { notice_err: None });
            return;
        }

        let cfg = sess.config_snapshot;
        let context = sess.context;
        let profile = sess.profile;

        // 可选携原始 WAV 音频交由 Gemini 执行单次最小局部替换增强（听音微校对 + 语境单位 + 非终端 AI 环境语义 LaTeX + 轻量双轨标注）
        let allow_enhance_emotion = cfg.cloud_audio_emotion_tags
            && (context.is_agent_context || cfg.cloud_audio_emotion_in_daily);
        let allow_enhance_latex = cfg.cloud_audio_semantic_latex
            && context.is_agent_context
            && !context.is_terminal_app;
        let has_any_enhance_feature = cfg.cloud_audio_proofread
            || cfg.cloud_audio_semantic_units
            || allow_enhance_latex
            || allow_enhance_emotion;
        let can_try_audio_enhance = cfg.cloud_audio_enhance_enabled
            && has_any_enhance_feature
            && resolve_gemini_api_key(&cfg.gemini_stt_api_key).is_available();

        let mut working_text = raw_text.clone();
        let mut enhance_ms: u64 = 0;
        let mut enhance_emotion: Option<String> = None;
        let mut enhance_note: Option<String> = None;
        let mut cloud_did_proofread = false;
        let mut cloud_did_semantic_units = false;
        let mut cloud_enhanced_ok = false;

        if can_try_audio_enhance {
            match self.tokio_rt.block_on(self.gemini_stt.enhance_with_audio(
                &audio_samples,
                &raw_text,
                &cfg,
                context.is_agent_context,
                context.is_terminal_app,
            )) {
                Ok(enh) => {
                    working_text = enh.final_text;
                    enhance_ms = enh.elapsed_ms;
                    enhance_emotion = enh.emotion_summary;
                    cloud_did_proofread = enh.used_proofread;
                    cloud_did_semantic_units = enh.used_semantic_units;
                    cloud_enhanced_ok = true;
                    enhance_note = Some(if enh.applied_edits > 0 {
                        format!(
                            "听音增强已微调{}处（{} · {}）",
                            enh.applied_edits,
                            enh.model_used,
                            enh.key_source.label()
                        )
                    } else {
                        format!(
                            "听音增强已复核（{} · {}）",
                            enh.model_used,
                            enh.key_source.label()
                        )
                    });
                }
                Err(e) => {
                    let brief: String = e.chars().take(48).collect();
                    enhance_note = Some(format!("听音增强回退本地原稿（{}）", brief));
                }
            }
        }

        if self.shutting_down.load(Ordering::Acquire) || sess.inject_coord.lock().cancelled {
            guard.submit(ReadyCommit::Skip { notice_err: None });
            return;
        }

        // 若处于非原话保留路径的“轻度纠错”模式且云端听音微校对已基于音频完成，直接省去冗余二次纯文本纠错
        let skip_redundant_light_fix = cloud_enhanced_ok
            && cloud_did_proofread
            && !(context.is_agent_context && cfg.preserve_raw_in_agent)
            && cfg.output_mode == "light_fix";

        let (final_text, mode, llm_ms, base_note) = if skip_redundant_light_fix {
            let effective_hw = cfg.effective_qwen_hotwords();
            let mut final_out = map_text_outside_voice_tags(&working_text, |seg| {
                apply_offline_lexicon(seg, &effective_hw, &cfg.word_replacements)
            });
            if cfg.enable_local_number_norm {
                let convert_cn_units = !cloud_did_semantic_units;
                final_out = map_text_outside_voice_tags(&final_out, |seg| {
                    normalize_chinese_numbers_ex(seg, convert_cn_units)
                });
            }
            (
                final_out.trim().to_string(),
                "audio_enhance".to_string(),
                enhance_ms,
                enhance_note.unwrap_or_else(|| "听音微校对完成".into()),
            )
        } else {
            let polish = self.tokio_rt.block_on(self.llm.process_text_with_options(
                &working_text,
                &cfg,
                &profile,
                context.is_agent_context,
                cloud_did_proofread,
                cloud_did_semantic_units,
            ));
            let merged_mode = if cloud_enhanced_ok
                && matches!(polish.mode.as_str(), "agent_raw" | "verbatim" | "short_raw")
            {
                "audio_enhance".to_string()
            } else {
                polish.mode
            };
            let merged_note = match enhance_note {
                Some(en) if merged_mode == "audio_enhance" => en,
                Some(en) if !polish.used_llm => en,
                Some(en) => format!("{}；{}", en, polish.note),
                None => polish.note,
            };
            (
                polish.final_text.trim().to_string(),
                merged_mode,
                enhance_ms.saturating_add(polish.elapsed_ms),
                merged_note,
            )
        };

        if self.shutting_down.load(Ordering::Acquire) {
            guard.submit(ReadyCommit::Skip { notice_err: None });
            return;
        }

        guard.submit(ReadyCommit::Deliver(Box::new(ReadyCommitPayload {
            session_id: sess.session_id,
            target_hwnd: sess.target_hwnd,
            cfg,
            context,
            inject_coord: sess.inject_coord,
            raw_text,
            final_text,
            mode,
            emotion: enhance_emotion,
            stt_ms,
            llm_ms,
            base_note,
        })));
    }

    /// 投递一条已完成的后台整理成果，并按严格递增的 `commit_seq` 顺序排空全部连续就绪项
    fn submit_and_drain_commit(&self, commit_seq: u64, item: ReadyCommit) {
        let claimed = self
            .commit_queue
            .lock()
            .insert_and_try_claim_drain(commit_seq, item);
        if !claimed {
            return;
        }

        let mut release_guard = DrainReleaseGuard {
            queue: &self.commit_queue,
            active: true,
        };
        loop {
            let next_opt = self.commit_queue.lock().pop_next_or_release();
            let Some(next_item) = next_opt else {
                release_guard.disarm();
                break;
            };
            self.execute_ready_commit(next_item);
        }
    }

    /// 顺序执行单条已排队的进框、跨窗口安全护栏与历史入库（全程不持有 `commit_queue` 锁）
    fn execute_ready_commit(&self, item: ReadyCommit) {
        let mut pending_guard = PendingCommitGuard::new(self);
        match item {
            ReadyCommit::Skip { notice_err } => {
                pending_guard.disarm();
                self.decrement_pending_commit();
                self.emit_overlay();
                if let Some(err) = notice_err {
                    if !self.shutting_down.load(Ordering::Acquire) {
                        let _ = self.ui_tx.send(UiEvent::Notice {
                            message: err,
                            is_error: true,
                        });
                    }
                }
            }
            ReadyCommit::Deliver(payload) => {
                let ReadyCommitPayload {
                    session_id,
                    target_hwnd,
                    cfg,
                    context,
                    inject_coord,
                    raw_text,
                    final_text,
                    mode,
                    emotion,
                    stt_ms,
                    llm_ms,
                    base_note,
                } = *payload;

                if self.shutting_down.load(Ordering::Acquire) {
                    pending_guard.disarm();
                    self.decrement_pending_commit();
                    return;
                }

                let mut saved_to_clipboard_only = false;
                let mut kept_in_clipboard_fallback = false;
                let mut switched_window_clipboard = false;
                let mut streaming_superseded_clipboard = false;

                {
                    let mut coord = inject_coord.lock();
                    if coord.cancelled {
                        drop(coord);
                        pending_guard.disarm();
                        self.decrement_pending_commit();
                        self.emit_overlay();
                        return;
                    }
                    let cur_seq = self.current_user_keystroke_seq();
                    if !coord.injected_text.is_empty() && cur_seq > coord.last_injected_keyseq {
                        coord.user_edited_manually = true;
                    }

                    // 跨窗口防误注入护栏：若主人已明确切换到其他顶层窗口，绝不往错窗口强行打字，改为安全留存剪贴板
                    let cur_fg = get_foreground_window_hwnd();
                    let window_switched = cur_fg != 0 && target_hwnd != 0 && cur_fg != target_hwnd;
                    // 流式旧模式下只要后续已开启新会话，均改为安全存剪贴板，彻底防止前句延迟进框插进后句流式草稿末尾
                    let streaming_superseded = cfg.delivery_mode == "streaming"
                        && self.session_counter.load(Ordering::Acquire) != session_id;

                    if !final_text.is_empty() && !coord.user_edited_manually {
                        if window_switched {
                            if self.injector.save_to_clipboard_only(&final_text) {
                                switched_window_clipboard = true;
                            }
                        } else if streaming_superseded {
                            if self.injector.save_to_clipboard_only(&final_text) {
                                streaming_superseded_clipboard = true;
                            }
                        } else if cfg.delivery_mode == "streaming"
                            && !coord.injected_text.is_empty()
                        {
                            if coord.injected_text != final_text {
                                let (del_count, add_text) =
                                    compute_incremental_diff(&coord.injected_text, &final_text);
                                if self.injector.apply_incremental_diff(
                                    del_count,
                                    &add_text,
                                    target_hwnd,
                                    cfg.restore_clipboard,
                                    cfg.clipboard_restore_delay_ms,
                                ) {
                                    coord.injected_text = final_text.clone();
                                    if cfg.save_to_clipboard_on_no_input
                                        && coord.streaming_unknown_target
                                        && self.injector.save_to_clipboard_only(&final_text)
                                    {
                                        kept_in_clipboard_fallback = true;
                                    }
                                } else if cfg.save_to_clipboard_on_no_input
                                    && self.injector.save_to_clipboard_only(&final_text)
                                {
                                    saved_to_clipboard_only = true;
                                }
                            } else if cfg.save_to_clipboard_on_no_input
                                && coord.streaming_unknown_target
                                && self.injector.save_to_clipboard_only(&final_text)
                            {
                                kept_in_clipboard_fallback = true;
                            }
                        } else {
                            match self.injector.inject_smart(
                                &final_text,
                                &cfg.input_method,
                                cfg.restore_clipboard,
                                cfg.save_to_clipboard_on_no_input,
                                cfg.clipboard_restore_delay_ms,
                            ) {
                                InjectOutcome::Injected => {
                                    coord.injected_text = final_text.clone();
                                }
                                InjectOutcome::InjectedAndKeptInClipboard => {
                                    coord.injected_text = final_text.clone();
                                    kept_in_clipboard_fallback = true;
                                }
                                InjectOutcome::SavedToClipboardOnly => {
                                    saved_to_clipboard_only = true;
                                }
                                InjectOutcome::Failed => {}
                            }
                        }
                    }
                }

                let record_note = if switched_window_clipboard {
                    "已切换窗口，结果已安全留存剪贴板（按Ctrl + V粘贴）".to_string()
                } else if streaming_superseded_clipboard {
                    "已开始新一轮流式听写，上一句已安全留存剪贴板（按Ctrl + V粘贴）".to_string()
                } else if saved_to_clipboard_only {
                    "未检测到输入框，已留存剪贴板（按Ctrl + V粘贴）".to_string()
                } else if kept_in_clipboard_fallback {
                    "已尝试输入并同步留存剪贴板兜底".to_string()
                } else {
                    base_note
                };
                let rec = DictationRecord {
                    id: self.record_counter.fetch_add(1, Ordering::AcqRel) + 1,
                    timestamp: Local::now().format("%H:%M:%S").to_string(),
                    raw_text: raw_text.clone(),
                    final_text: final_text.clone(),
                    mode,
                    emotion,
                    app_name: context.process_name,
                    stt_ms,
                    llm_ms,
                    note: record_note,
                };

                {
                    let mut st = self.state.lock();
                    st.last_final_text = final_text;
                    st.last_raw_text = raw_text;
                    st.records.push_front(rec.clone());
                    while st.records.len() > MAX_RECORDS {
                        st.records.pop_back();
                    }
                    pending_guard.disarm();
                    let prev_pending = self.pending_commits.fetch_sub(1, Ordering::AcqRel);
                    if prev_pending <= 1 {
                        st.last_processing_context = None;
                    }
                }
                self.emit_overlay();
                let _ = self.ui_tx.send(UiEvent::RecordAdded(rec));
                if switched_window_clipboard {
                    let _ = self.ui_tx.send(UiEvent::Notice {
                        message: "检测到已切换窗口，上一句已安全保存到剪贴板，按Ctrl + V即可粘贴"
                            .into(),
                        is_error: false,
                    });
                } else if streaming_superseded_clipboard {
                    let _ = self.ui_tx.send(UiEvent::Notice {
                        message: "已开始新一轮流式听写，上一句已安全保存到剪贴板，按Ctrl + V即可粘贴"
                            .into(),
                        is_error: false,
                    });
                } else if saved_to_clipboard_only {
                    let _ = self.ui_tx.send(UiEvent::Notice {
                        message: "未检测到输入框，已保存到剪贴板，按Ctrl + V即可粘贴".into(),
                        is_error: false,
                    });
                }
            }
        }
    }

    fn decrement_pending_commit(&self) {
        let mut st = self.state.lock();
        let prev = self.pending_commits.fetch_sub(1, Ordering::AcqRel);
        if prev <= 1 {
            st.last_processing_context = None;
        }
    }

    /// 按 Esc 立即取消当前正在录制的会话（绝不中断已在后台有序排队的上一句识别成果）
    fn cancel_recording_internal(&self, expected_hook_gen: u64, sync_hook: bool) {
        let cancel_info = {
            let mut st = self.state.lock();
            let Some(sess) = st.active.as_ref() else {
                return;
            };
            if sess.stopping {
                return;
            }
            if expected_hook_gen != 0 && sess.hook_gen != expected_hook_gen {
                return;
            }
            st.active.take().map(|a| {
                (
                    a.session_id,
                    a.hook_gen,
                    a.target_hwnd,
                    a.inject_coord,
                    a.config_snapshot.restore_clipboard,
                    a.config_snapshot.clipboard_restore_delay_ms,
                )
            })
        };

        if let Some((sid, hook_gen, hwnd, inject_coord, restore, delay)) = cancel_info {
            if sync_hook {
                if let Some(hk) = self.hotkeys.lock().as_ref() {
                    hk.sync_recording_active_if_gen(hook_gen, false);
                }
            }
            self.audio.cancel_recording(sid);
            self.emit_overlay();

            let mut coord = inject_coord.lock();
            coord.cancelled = true;
            let cur_seq = self.current_user_keystroke_seq();
            if !coord.injected_text.is_empty() && cur_seq > coord.last_injected_keyseq {
                coord.user_edited_manually = true;
            }
            if !coord.injected_text.is_empty() && !coord.user_edited_manually {
                let del_count = coord.injected_text.chars().count();
                let _ = self
                    .injector
                    .apply_incremental_diff(del_count, "", hwnd, restore, delay);
                coord.injected_text.clear();
            }
        }
    }

    /// 快捷键粘贴最近一次最终文本或最近一次原始文本
    pub fn paste_last(&self, raw: bool) {
        let cfg = self.config.get();
        let text = {
            let st = self.state.lock();
            if raw {
                st.last_raw_text.clone()
            } else {
                st.last_final_text.clone()
            }
        };
        if text.trim().is_empty() {
            return;
        }
        let _ = self.injector.inject(
            &text,
            "clipboard",
            cfg.restore_clipboard,
            cfg.clipboard_restore_delay_ms,
        );
    }

    /// 安全两阶段停机：先摘除快捷键钩子，再释放音频流与后台状态，杜绝退出卡死
    pub fn shutdown(&self) {
        if self.shutting_down.swap(true, Ordering::AcqRel) {
            return;
        }
        self.session_counter.fetch_add(1, Ordering::AcqRel);
        if let Some(hk) = self.hotkeys.lock().take() {
            hk.shutdown();
        }
        self.audio.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_commit_queue_drains_strictly_in_order_and_recovers_on_skip() {
        let mut q: CommitQueueState<&'static str> = CommitQueueState::new();
        let mut drained: Vec<&'static str> = Vec::new();

        // 1. 较短的第 2 句与第 3 句先于第 1 句完成：暂存在队内等待，不抢跑进框
        assert!(!q.insert_and_try_claim_drain(2, "第二句"));
        assert!(!q.insert_and_try_claim_drain(3, "第三句"));
        assert!(!q.draining);

        // 2. 第 1 句完成后一次性按 1 -> 2 -> 3 严格顺次排空
        assert!(q.insert_and_try_claim_drain(1, "第一句"));
        while let Some(item) = q.pop_next_or_release() {
            drained.push(item);
        }
        assert_eq!(drained, vec!["第一句", "第二句", "第三句"]);
        assert!(!q.draining);
        assert_eq!(q.next_seq, 4);

        // 3. 第 5 句先就绪，第 4 句空录音/异常以 Skip 占位交还后立即解锁第 5 句，绝不卡死
        assert!(!q.insert_and_try_claim_drain(5, "第五句"));
        assert!(q.insert_and_try_claim_drain(4, "SKIP"));
        drained.clear();
        while let Some(item) = q.pop_next_or_release() {
            drained.push(item);
        }
        assert_eq!(drained, vec!["SKIP", "第五句"]);
        assert!(!q.draining);
        assert_eq!(q.next_seq, 6);
    }
}
