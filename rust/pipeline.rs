//! 流语纯 Rust 零延迟听写核心管线。
//!
//! 核心实时性与并发安全设计：
//! 1. 按下快捷键后 < 0.1 ms 内先切换状态并广播 UiEvent::OverlayChanged，零轮询唤醒常驻 GPU 的 GPUI 顶部浮条；
//! 2. 麦克风打开与流式千问转写完全在后台线程异步进行，携带 session_id 防止跨会话误关麦；
//! 3. 彻底不静音 Windows 系统外放音量（仅尊重用户可选的自身轻提示音）；
//! 4. 流式打字、最终收尾修正与 Esc 取消共享每会话专属注入协调锁，并在每次退格前实时复核人工按键序号，绝不误删手打文字；
//! 5. 区分 Esc 主动取消与 Processing 期间提前开启下句，绝不静默丢弃上一句听写成果。

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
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
use crate::config::{ConfigManager, LiuyuConfig, ProfileConfig};
use crate::context::{resolve_context_profile, ForegroundContext};
use crate::gemini_stt::GeminiSttEngine;
use crate::hotkeys::{format_hotkey_label, GlobalHotkeyManager, HotkeyConfig, HotkeyEvent};
use crate::injector::{
    compute_incremental_diff, InjectOutcome, TargetEditability, TextInjector,
};
use crate::llm::{download_qwen3_model, ConnectionTestResult, DownloadProgress, LlmPolisher};
use crate::sherpa::{
    find_silence_split_point, has_voice_activity, join_transcript_segments, LocalSttEngine,
    SttStatus,
};
use crate::text_norm::{apply_offline_lexicon, normalize_chinese_numbers};
use crate::windows_app::play_soft_chime;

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
    pub mode: String, // "gemini_agent" | "gemini_daily" | "agent_raw" | "llm" | "local_llm" | "verbatim" | "fallback_raw" | "short_raw"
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

/// 单次听写会话专属的注入协调状态，串行保护流式打字、最终收尾修正与 Esc 取消，彻底杜绝基线错位与重复打字
struct SessionInjectState {
    /// 已通过 SendInput 真实注入目标输入框的文本基线
    injected_text: String,
    /// 上一次自动注入完成后的真实用户按键序号；若此后出现人工编辑按键则禁止退格改写
    last_injected_keyseq: u64,
    /// 本次会话期间是否检测到主人手动敲击编辑键盘
    user_edited_manually: bool,
    /// 本次会话是否已被 Esc 显式取消（显式取消才丢弃最终结果）
    cancelled: bool,
    /// 流式模式在首次打字前探测到目标属于黑盒 Unknown 窗口，收尾时同步留存剪贴板兜底
    streaming_unknown_target: bool,
}

struct ActiveSession {
    session_id: u64,
    hook_gen: u64,
    is_toggle: bool,
    target_hwnd: isize,
    profile: ProfileConfig,
    context: ForegroundContext,
    config_snapshot: LiuyuConfig,
    /// 已锁定切分的音频样本偏移
    cursor_samples: usize,
    /// 已锁定切分的识别片段（供最终收尾零重算拼接）
    committed_raw_segments: Vec<String>,
    /// 供顶部浮条和主窗展示的实时文本（与实际注入基线严格解耦）
    preview_text: String,
    /// 本会话专属注入协调锁
    inject_coord: Arc<Mutex<SessionInjectState>>,
    started_at: Instant,
}

struct RuntimeState {
    phase: PipelinePhase,
    active: Option<ActiveSession>,
    records: VecDeque<DictationRecord>,
    last_final_text: String,
    last_raw_text: String,
    downloading_model: bool,
    monitoring_mic: bool,
}

impl Default for RuntimeState {
    fn default() -> Self {
        Self {
            phase: PipelinePhase::Idle,
            active: None,
            records: VecDeque::with_capacity(MAX_RECORDS),
            last_final_text: String::new(),
            last_raw_text: String::new(),
            downloading_model: false,
            monitoring_mic: false,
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
    session_counter: AtomicU64,
    record_counter: AtomicU64,
    stt_lifecycle_gen: AtomicU64,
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
            session_counter: AtomicU64::new(0),
            record_counter: AtomicU64::new(0),
            stt_lifecycle_gen: AtomicU64::new(0),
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

        // 仅当当前选用本地千问引擎时才在后台预热千问模型；选用 Gemini 原生听写时零模型内存开销启动
        if cfg.stt_engine != "gemini" {
            pipeline.spawn_preload_stt();
        }

        Ok((pipeline, ui_rx))
    }

    fn current_user_keystroke_seq(&self) -> u64 {
        if let Some(hk) = self.hotkeys.lock().as_ref() {
            hk.user_keystroke_seq().load(Ordering::Acquire)
        } else {
            0
        }
    }

    pub fn spawn_preload_stt(self: &Arc<Self>) {
        let lifecycle_gen = self.stt_lifecycle_gen.fetch_add(1, Ordering::AcqRel) + 1;
        let p = Arc::clone(self);
        thread::Builder::new()
            .name("liuyu-stt-preload".into())
            .spawn(move || {
                if p.shutting_down.load(Ordering::Acquire)
                    || p.stt_lifecycle_gen.load(Ordering::Acquire) != lifecycle_gen
                    || p.config.get().stt_engine == "gemini"
                {
                    return;
                }
                p.stt.mark_loading_pending();
                let _ = p.ui_tx.send(UiEvent::SttStatusChanged(p.stt.get_status()));
                let _ = p.stt.ensure_loaded_if(|| {
                    !p.shutting_down.load(Ordering::Acquire)
                        && p.stt_lifecycle_gen.load(Ordering::Acquire) == lifecycle_gen
                        && p.config.get().stt_engine != "gemini"
                });
                let _ = p.ui_tx.send(UiEvent::SttStatusChanged(p.stt.get_status()));
            })
            .ok();
    }

    /// 切换到 Gemini 原生听写（或完成临时回退）时在后台按世代安全卸载本地千问句柄释放约 1 GB 内存
    pub fn spawn_unload_stt(self: &Arc<Self>) {
        let lifecycle_gen = self.stt_lifecycle_gen.fetch_add(1, Ordering::AcqRel) + 1;
        let p = Arc::clone(self);
        thread::Builder::new()
            .name("liuyu-stt-unload".into())
            .spawn(move || {
                if p.shutting_down.load(Ordering::Acquire) {
                    return;
                }
                p.stt.unload_if(|| {
                    !p.shutting_down.load(Ordering::Acquire)
                        && p.stt_lifecycle_gen.load(Ordering::Acquire) == lifecycle_gen
                        && p.config.get().stt_engine == "gemini"
                });
                let _ = p.ui_tx.send(UiEvent::SttStatusChanged(p.stt.get_status()));
            })
            .ok();
    }

    /// 强制卸载现有识别器句柄并在后台重新加载（在 runtime 锁内二次校验世代与引擎，杜绝切往 Gemini 后仍驻留千问）
    pub fn spawn_force_reload_stt(self: &Arc<Self>) {
        let lifecycle_gen = self.stt_lifecycle_gen.fetch_add(1, Ordering::AcqRel) + 1;
        let p = Arc::clone(self);
        thread::Builder::new()
            .name("liuyu-stt-reload".into())
            .spawn(move || {
                if p.shutting_down.load(Ordering::Acquire)
                    || p.stt_lifecycle_gen.load(Ordering::Acquire) != lifecycle_gen
                    || p.config.get().stt_engine == "gemini"
                {
                    return;
                }
                p.stt.mark_force_reload_pending();
                let _ = p.ui_tx.send(UiEvent::SttStatusChanged(p.stt.get_status()));
                let res = p.stt.ensure_loaded_if(|| {
                    !p.shutting_down.load(Ordering::Acquire)
                        && p.stt_lifecycle_gen.load(Ordering::Acquire) == lifecycle_gen
                        && p.config.get().stt_engine != "gemini"
                });
                let _ = p.ui_tx.send(UiEvent::SttStatusChanged(p.stt.get_status()));
                if let Err(err) = res {
                    let _ = p.ui_tx.send(UiEvent::Notice {
                        message: err,
                        is_error: true,
                    });
                }
            })
            .ok();
    }

    pub fn get_overlay_snapshot(&self) -> OverlaySnapshot {
        let cfg = self.config.get();
        let st = self.state.lock();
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
                phase: st.phase,
                is_agent_context: sess.context.is_agent_context,
                app_name: sess.context.process_name.clone(),
                stop_hint,
                preview_text: sess.preview_text.clone(),
                show_overlay: cfg.show_overlay,
                overlay_show_preview: cfg.overlay_show_preview,
                overlay_position: cfg.overlay_position.clone(),
            }
        } else {
            OverlaySnapshot {
                phase: st.phase,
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

    /// 原子更新配置，仅在相关配置确实变更时联动快捷键、麦克风或千问模型
    pub fn update_config<F>(self: &Arc<Self>, mutate: F) -> Result<LiuyuConfig, String>
    where
        F: FnOnce(&mut LiuyuConfig),
    {
        let prev = self.config.get();
        let next = self.config.update(mutate)?;

        // 1. 快捷键配置热更新：先更新钩子配置并递增世代，再平稳取消当前录音，彻底杜绝切模式竞态与锁死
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
            if self.state.lock().phase == PipelinePhase::Recording {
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

        // 3. 联动听写引擎切换与本地千问按需加载/卸载（Gemini 模式下不占用本地千问常驻内存）
        let qwen_hw = next.effective_qwen_hotwords();
        let stt_settings_changed = self.stt.update_settings(&next.qwen_model_dir, &qwen_hw);
        if prev.stt_engine != next.stt_engine {
            if next.stt_engine == "gemini" {
                self.spawn_unload_stt();
            } else {
                self.spawn_preload_stt();
            }
        } else if stt_settings_changed && next.stt_engine != "gemini" {
            self.spawn_preload_stt();
        }

        let _ = self.ui_tx.send(UiEvent::ConfigChanged(next.clone()));
        self.emit_overlay();
        Ok(next)
    }

    /// 异步测试 Gemini 原生音频听写接口连通性与耗时（不阻塞 GPUI 主线程）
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

    /// 异步测试大模型连通性（不阻塞 GPUI 主线程）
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

    /// 启动千问模型下载并在完成后自动预热加载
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
                    if p.config.get().stt_engine != "gemini" {
                        p.spawn_preload_stt();
                    } else {
                        let _ = tx.send(UiEvent::SttStatusChanged(p.stt.get_status()));
                    }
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
            HotkeyEvent::StopRecording { hook_gen } => self.stop_recording_internal(hook_gen, false),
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
        if st.phase == PipelinePhase::Recording {
            if let Some(sess) = &mut st.active {
                if sess.hook_gen == hook_gen {
                    sess.is_toggle = true;
                }
            }
        }
    }

    /// 极速启动听写：先在 < 0.1 ms 内点亮常驻 GPU 的顶部浮条，再由后台线程并行为麦克风开流
    pub fn start_recording(self: &Arc<Self>, is_toggle: bool, hook_gen: u64) {
        if self.shutting_down.load(Ordering::Acquire) {
            return;
        }
        let cfg = self.config.get();
        let (target_hwnd, profile, context) = resolve_context_profile(&cfg);
        let init_keyseq = self.current_user_keystroke_seq();

        let (session_id, inject_coord) = {
            let mut st = self.state.lock();
            if st.phase == PipelinePhase::Recording {
                return;
            }
            let sid = self.session_counter.fetch_add(1, Ordering::AcqRel) + 1;
            let coord = Arc::new(Mutex::new(SessionInjectState {
                injected_text: String::new(),
                last_injected_keyseq: init_keyseq,
                user_edited_manually: false,
                cancelled: false,
                streaming_unknown_target: false,
            }));
            st.phase = PipelinePhase::Recording;
            st.active = Some(ActiveSession {
                session_id: sid,
                hook_gen,
                is_toggle,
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
            (sid, coord)
        };

        // 1. 第一时间推送 Recording 状态给常驻 GPUI 浮条（0 ms 零轮询直接唤醒 GPU 渲染）
        self.emit_overlay();

        // 2. 仅当主人显式开启自身提示音时异步播轻微提示音，彻底不静音系统外放
        if cfg.audio_feedback {
            play_soft_chime(true, cfg.audio_feedback_volume);
        }

        // 3. 在专属会话线程中立刻打开麦克风并运行边说边进框流式循环
        let p = Arc::clone(self);
        let max_toggle_sec = cfg.max_toggle_seconds.clamp(30, 1800);
        thread::Builder::new()
            .name(format!("liuyu-rec-{}", session_id))
            .spawn(move || {
                // 开麦前先快速核验本会话尚未被快速取消或取代
                {
                    let st = p.state.lock();
                    if st.phase != PipelinePhase::Recording
                        || st.active.as_ref().map(|a| a.session_id) != Some(session_id)
                    {
                        return;
                    }
                }

                if let Err(err) = p.audio.start_recording(session_id) {
                    let still_same = {
                        let mut st = p.state.lock();
                        if st.active.as_ref().map(|a| a.session_id) == Some(session_id) {
                            st.phase = PipelinePhase::Idle;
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
                    if st.phase != PipelinePhase::Recording
                        || st.active.as_ref().map(|a| a.session_id) != Some(session_id)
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
                if st.phase != PipelinePhase::Recording {
                    return;
                }
                let Some(sess) = &st.active else {
                    return;
                };
                if sess.session_id != session_id {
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

            // 免手按模式达到最大时长保护时自动平稳结束（需按世代反向同步复位钩子态）
            if is_toggle && started_at.elapsed() >= Duration::from_secs(max_toggle_sec) {
                self.stop_recording_internal(hook_gen, true);
                return;
            }

            // 说完统一进框模式（默认）或 Gemini 原生音频模式：录音期间不做任何中途本地转写，
            // 保持 0% 录音期推理开销，等用户按下停止键后再一次性精准识别并干干净净进框
            if cfg.delivery_mode != "streaming" || cfg.stt_engine == "gemini" {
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
                // 即使连续 14 秒静音也推进游标，避免长静音累积导致后续延迟
                if active_slice.len() >= STREAMING_ROLLOVER_SAMPLES {
                    let mut st = self.state.lock();
                    if let Some(sess) = &mut st.active {
                        if sess.session_id == session_id {
                            sess.cursor_samples = snapshot.len();
                        }
                    }
                }
                continue;
            }

            // 检查是否达到 14 秒滚动上限或 6 秒后的自然短停顿，进行前置切片锁定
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
                    let is_rec = st.phase == PipelinePhase::Recording;
                    if let Some(sess) = &mut st.active {
                        if sess.session_id == session_id && is_rec {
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

            // 重新获取当前活跃段进行增量预览与实时进框
            let (cur_cursor, committed_segs) = {
                let st = self.state.lock();
                if st.phase != PipelinePhase::Recording {
                    return;
                }
                let Some(sess) = &st.active else {
                    return;
                };
                if sess.session_id != session_id {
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

            // 预览与实时进框词表及可选数字规整（AI 环境同样遵循本地克制数字规范开关）
            let qwen_hw = cfg.effective_qwen_hotwords();
            let mut display_text =
                apply_offline_lexicon(&raw_preview, &qwen_hw, &cfg.word_replacements);
            if cfg.enable_local_number_norm {
                display_text = normalize_chinese_numbers(&display_text);
            }

            // 更新 preview 轨并刷新浮条
            {
                let mut st = self.state.lock();
                if st.phase != PipelinePhase::Recording {
                    return;
                }
                let Some(sess) = &mut st.active else {
                    return;
                };
                if sess.session_id != session_id {
                    return;
                }
                sess.preview_text = display_text.clone();
            }
            self.emit_overlay();

            // 在会话专属注入协调锁下执行流式原地打字，与收尾修正、Esc 取消严格串行互斥
            if cfg.delivery_mode == "streaming" {
                // 若开启了防丢字留存保护，首次尝试流式打字前先三档探测：明确非输入区直接拦截，黑盒 Unknown 标记待收尾留存剪贴板兜底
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
                // 再次确认会话仍处于活跃录音且未被取消
                let still_recording = {
                    let st = self.state.lock();
                    st.phase == PipelinePhase::Recording
                        && st.active.as_ref().map(|a| a.session_id) == Some(session_id)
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
                // 仅在首次由空注入为非空前记录 seq_before 基线；因 SendInput 合成按键不递增 user_keystroke_seq，
                // 后续增量修正绝不覆盖该基线，避免吞掉注入窗口内的人工插打按键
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

    /// 结束本次录音、执行尾部转写与智能分流润色，随后零硬直立即归位待机。
    /// `expected_hook_gen` 用于严格校验事件世代；`sync_hook` 仅在非钩子路径（免手按超时）置 true。
    fn stop_recording_internal(self: &Arc<Self>, expected_hook_gen: u64, sync_hook: bool) {
        let session_opt = {
            let mut st = self.state.lock();
            if st.phase != PipelinePhase::Recording {
                return;
            }
            if expected_hook_gen != 0
                && st.active.as_ref().map(|a| a.hook_gen) != Some(expected_hook_gen)
            {
                return;
            }
            st.phase = PipelinePhase::Processing;
            st.active.as_ref().map(|a| {
                (
                    a.session_id,
                    a.hook_gen,
                    a.target_hwnd,
                    a.profile.clone(),
                    a.context.clone(),
                    a.config_snapshot.clone(),
                    a.cursor_samples,
                    a.committed_raw_segments.clone(),
                    Arc::clone(&a.inject_coord),
                )
            })
        };

        let Some((
            session_id,
            hook_gen,
            target_hwnd,
            profile,
            context,
            cfg,
            cursor_samples,
            mut committed_segments,
            inject_coord,
        )) = session_opt
        else {
            return;
        };

        if sync_hook {
            if let Some(hk) = self.hotkeys.lock().as_ref() {
                hk.sync_recording_active_if_gen(hook_gen, false);
            }
        }
        self.emit_overlay();

        if cfg.audio_feedback {
            play_soft_chime(false, cfg.audio_feedback_volume);
        }

        let audio_samples = self.audio.stop_recording(session_id);

        let p = Arc::clone(self);
        thread::Builder::new()
            .name(format!("liuyu-fin-{}", session_id))
            .spawn(move || {
                // 统一产出 (raw_text, final_text, mode, emotion, stt_ms, llm_ms, base_note)
                let mut outcome: Option<(
                    String,
                    String,
                    String,
                    Option<String>,
                    u64,
                    u64,
                    String,
                )> = None;
                let mut gemini_fallback_note: Option<String> = None;

                // 路径 A：Gemini 原生音频一步听写（自带情绪标签，日常情景润色融进同一次音频请求）
                if cfg.stt_engine == "gemini" {
                    match p.tokio_rt.block_on(p.gemini_stt.transcribe_audio(
                        &audio_samples,
                        &cfg,
                        &profile,
                        context.is_agent_context,
                    )) {
                        Ok(gem_res) => {
                            if gem_res.final_text.trim().is_empty() {
                                let mut st = p.state.lock();
                                if st.active.as_ref().map(|a| a.session_id) == Some(session_id) {
                                    st.phase = PipelinePhase::Idle;
                                    st.active = None;
                                }
                                drop(st);
                                p.emit_overlay();
                                return;
                            }
                            let mode = if gem_res.one_shot_polished {
                                "gemini_daily".to_string()
                            } else {
                                "gemini_agent".to_string()
                            };
                            let note = format!(
                                "Gemini原生听写（{} · {}）",
                                gem_res.model_used,
                                gem_res.key_source.label()
                            );
                            outcome = Some((
                                gem_res.raw_body,
                                gem_res.final_text.trim().to_string(),
                                mode,
                                gem_res.emotion_tag,
                                gem_res.elapsed_ms,
                                0,
                                note,
                            ));
                        }
                        Err(gem_err) => {
                            if cfg.gemini_fallback_to_local && p.stt.get_status().model_ready {
                                let brief: String = gem_err.chars().take(60).collect();
                                gemini_fallback_note =
                                    Some(format!("Gemini异常（{}），已自动回退本地千问", brief));
                            } else {
                                let mut st = p.state.lock();
                                if st.active.as_ref().map(|a| a.session_id) == Some(session_id) {
                                    st.phase = PipelinePhase::Idle;
                                    st.active = None;
                                    let _ = p.ui_tx.send(UiEvent::Notice {
                                        message: format!("Gemini听写失败：{}", gem_err),
                                        is_error: true,
                                    });
                                }
                                drop(st);
                                p.emit_overlay();
                                return;
                            }
                        }
                    }
                }

                // 路径 B：本地千问 Qwen3-ASR 0.6B（或 Gemini 异常后的本地自动回退）
                if outcome.is_none() {
                    // 进入本地千问冷加载或回退前先核验是否已被 Esc 取消或正在关机，避免无效加载约 1 GB 本地模型
                    if p.shutting_down.load(Ordering::Acquire) || inject_coord.lock().cancelled {
                        return;
                    }
                    let used_local_fallback = gemini_fallback_note.is_some();
                    let stt_started = Instant::now();
                    let tail_slice = if audio_samples.len() > cursor_samples {
                        &audio_samples[cursor_samples..]
                    } else {
                        &[]
                    };

                    let mut stt_error: Option<String> = None;
                    if tail_slice.len() >= (TARGET_SAMPLE_RATE as usize) / 5
                        && has_voice_activity(tail_slice, TARGET_SAMPLE_RATE as i32)
                    {
                        match p.stt.transcribe(tail_slice) {
                            Ok(res) => {
                                let t = res.text.trim();
                                if !t.is_empty() {
                                    committed_segments.push(t.to_string());
                                }
                            }
                            Err(e) => {
                                stt_error = Some(e);
                            }
                        }
                        if used_local_fallback {
                            // 仅在 Gemini 异常临时借用本地千问后立即按世代安全异步卸载，归还约 1 GB 常驻内存
                            let _ = p.ui_tx.send(UiEvent::SttStatusChanged(p.stt.get_status()));
                            if p.config.get().stt_engine == "gemini" {
                                p.spawn_unload_stt();
                            }
                        }
                    }
                    let stt_ms = stt_started.elapsed().as_millis() as u64;
                    let mut raw_text = join_segments_list(&committed_segments);

                    // 若尾段转写偶发空结果但流式阶段已在框内打出有效草稿，用已注入草稿兜底入库，不留无记录孤稿
                    if raw_text.trim().is_empty() {
                        let fallback_draft = inject_coord.lock().injected_text.trim().to_string();
                        if !fallback_draft.is_empty() {
                            raw_text = fallback_draft;
                        }
                    }

                    if raw_text.trim().is_empty() {
                        let mut st = p.state.lock();
                        if st.active.as_ref().map(|a| a.session_id) == Some(session_id) {
                            st.phase = PipelinePhase::Idle;
                            st.active = None;
                            if let Some(err) = stt_error {
                                let _ = p.ui_tx.send(UiEvent::Notice {
                                    message: err,
                                    is_error: true,
                                });
                            }
                        }
                        drop(st);
                        p.emit_overlay();
                        return;
                    }

                    if p.shutting_down.load(Ordering::Acquire) || inject_coord.lock().cancelled {
                        return;
                    }

                    // 智能分流：AI 环境 100% 完整保留原话（仍遵循本地数字规范开关）；日常应用走外接或本地大模型润色
                    let polish = p.tokio_rt.block_on(p.llm.process_text(
                        &raw_text,
                        &cfg,
                        &profile,
                        context.is_agent_context,
                    ));
                    let merged_note = match gemini_fallback_note {
                        Some(fb) => fb,
                        None => polish.note,
                    };
                    outcome = Some((
                        raw_text,
                        polish.final_text.trim().to_string(),
                        polish.mode,
                        None,
                        stt_ms,
                        polish.elapsed_ms,
                        merged_note,
                    ));
                }

                if p.shutting_down.load(Ordering::Acquire) {
                    return;
                }

                let Some((raw_text, final_text, mode, emotion, stt_ms, llm_ms, base_note)) = outcome
                else {
                    return;
                };
                let mut saved_to_clipboard_only = false;
                let mut kept_in_clipboard_fallback = false;

                // 使用全局单调 session_counter 判定本会话是否已被任何更新会话取代：
                // 无论新会话正处于 Recording、Processing 还是已回到 Idle，只要已被取代就严禁向输入框退格或打字，
                // 彻底杜绝慢返回的旧会话退格误删新会话刚打出的文字或乱序污染输入框
                let superseded = p.session_counter.load(Ordering::Acquire) != session_id;
                {
                    let mut coord = inject_coord.lock();
                    if coord.cancelled {
                        return;
                    }
                    let cur_seq = p.current_user_keystroke_seq();
                    if !coord.injected_text.is_empty() && cur_seq > coord.last_injected_keyseq {
                        coord.user_edited_manually = true;
                    }

                    if !final_text.is_empty() && !coord.user_edited_manually && !superseded {
                        if cfg.delivery_mode == "streaming" && !coord.injected_text.is_empty() {
                            if coord.injected_text != final_text {
                                let (del_count, add_text) =
                                    compute_incremental_diff(&coord.injected_text, &final_text);
                                if p.injector.apply_incremental_diff(
                                    del_count,
                                    &add_text,
                                    target_hwnd,
                                    cfg.restore_clipboard,
                                    cfg.clipboard_restore_delay_ms,
                                ) {
                                    coord.injected_text = final_text.clone();
                                    if cfg.save_to_clipboard_on_no_input
                                        && coord.streaming_unknown_target
                                        && p.injector.save_to_clipboard_only(&final_text)
                                    {
                                        kept_in_clipboard_fallback = true;
                                    }
                                } else if cfg.save_to_clipboard_on_no_input
                                    && p.injector.save_to_clipboard_only(&final_text)
                                {
                                    saved_to_clipboard_only = true;
                                }
                            } else if cfg.save_to_clipboard_on_no_input
                                && coord.streaming_unknown_target
                                && p.injector.save_to_clipboard_only(&final_text)
                            {
                                kept_in_clipboard_fallback = true;
                            }
                        } else {
                            match p.injector.inject_smart(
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

                let record_note = if saved_to_clipboard_only {
                    "未检测到输入框，已留存剪贴板（按Ctrl + V粘贴）".to_string()
                } else if kept_in_clipboard_fallback {
                    "已尝试输入并同步留存剪贴板兜底".to_string()
                } else {
                    base_note
                };
                let rec = DictationRecord {
                    id: p.record_counter.fetch_add(1, Ordering::AcqRel) + 1,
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

                // 零硬直：仅当未被更新会话取代时更新最新重贴缓存并归位 Idle；已被取代的慢会话只入库并轻提示
                {
                    let mut st = p.state.lock();
                    if !superseded {
                        st.last_final_text = final_text;
                        st.last_raw_text = raw_text;
                    }
                    st.records.push_front(rec.clone());
                    while st.records.len() > MAX_RECORDS {
                        st.records.pop_back();
                    }
                    if st.active.as_ref().map(|a| a.session_id) == Some(session_id) {
                        st.phase = PipelinePhase::Idle;
                        st.active = None;
                    }
                }
                p.emit_overlay();
                let _ = p.ui_tx.send(UiEvent::RecordAdded(rec));
                if superseded {
                    let _ = p.ui_tx.send(UiEvent::Notice {
                        message: "上一句整理完成，已保存在最近听写记录中".into(),
                        is_error: false,
                    });
                } else if saved_to_clipboard_only {
                    let _ = p.ui_tx.send(UiEvent::Notice {
                        message: "未检测到输入框，已保存到剪贴板，按Ctrl + V即可粘贴".into(),
                        is_error: false,
                    });
                }
            })
            .ok();
    }

    /// 按 Esc 立即取消本次录音，并与流式打字共用会话协调锁，彻底清理已打出的半句草稿
    fn cancel_recording_internal(&self, expected_hook_gen: u64, sync_hook: bool) {
        let cancel_info = {
            let mut st = self.state.lock();
            if st.phase == PipelinePhase::Idle {
                return;
            }
            if expected_hook_gen != 0
                && st.active.as_ref().map(|a| a.hook_gen) != Some(expected_hook_gen)
            {
                return;
            }
            st.phase = PipelinePhase::Idle;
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
        } else {
            self.emit_overlay();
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
