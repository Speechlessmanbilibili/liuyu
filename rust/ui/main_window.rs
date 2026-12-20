//! 流语纯浅色苹果风 GPUI 主窗口（4 导航页：听写 / 输入与快捷键 / 模型与词库 / 高级设置）。

use std::collections::HashSet;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

use gpui::prelude::FluentBuilder as _;
use gpui::{
    div, point, px, rgb, AppContext, Context, Entity, FontWeight, Hsla, InteractiveElement,
    IntoElement, ParentElement, Render, ScrollDelta, ScrollHandle, ScrollWheelEvent, SharedString,
    StatefulInteractiveElement, Styled, Subscription, Task, Window,
};
use gpui_component::input::{Input, InputEvent, InputState};
use gpui_component::scroll::ScrollableElement;

use crate::audio::{AudioDeviceInfo, AudioLevel};
use crate::config::{
    detect_gemini_env_source, get_config_path, resolve_gemini_api_key, GeminiKeySource,
    LiuyuConfig, QWEN_BUILTIN_HOTWORDS,
};
use crate::gemini_stt::GEMINI_STT_MODEL_PRESETS;
use crate::hotkeys::format_hotkey_label;
use crate::llm::{ConnectionTestResult, DownloadProgress};
use crate::pipeline::{DictationPipeline, DictationRecord, OverlaySnapshot, PipelinePhase};
use crate::sherpa::SttStatus;
use crate::text_norm::builtin_lexicon_count;
use crate::ui::extract_hwnd;
use crate::ui::theme::{
    apple_switch, badge, card, card_header, hairline, option_chip, primary_button,
    secondary_button, segmented_group, segmented_option, setting_row, status_dot, ACCENT_BLUE,
    ACCENT_BLUE_BORDER, ACCENT_BLUE_SOFT, AGENT_INDIGO, AGENT_INDIGO_SOFT, BG_CANVAS, BG_CARD,
    BG_HOVER, BG_SIDEBAR, BG_SUBTLE, BORDER_LINE, FONT_UI, STATUS_AMBER, STATUS_AMBER_SOFT,
    STATUS_GREEN, STATUS_GREEN_SOFT, STATUS_RED, STATUS_RED_SOFT, TEXT_MUTED, TEXT_PRIMARY,
    TEXT_SECONDARY,
};
use crate::windows_app::{
    apply_autostart_enabled, apply_light_titlebar, query_autostart_enabled,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NavTab {
    Dictation,
    InputHotkeys,
    ModelLexicon,
    Advanced,
}

const PRIMARY_KEY_PRESETS: &[(&str, &str)] = &[
    ("right_shift", "右Shift"),
    ("left_shift", "左Shift"),
    ("right_ctrl", "右Ctrl"),
    ("right_alt", "右Alt"),
    ("capslock", "CapsLock"),
    ("f8", "F8"),
    ("f9", "F9"),
    ("f10", "F10"),
];

const PROVIDER_PRESETS: &[(&str, &str)] = &[
    ("openai_compatible", "OpenAI兼容"),
    ("deepseek", "DeepSeek"),
    ("gemini", "Google Gemini"),
    ("anthropic", "Anthropic Claude"),
    ("ollama", "本地Ollama"),
    ("local_llama", "本地llama-server"),
];

pub struct MainWindowView {
    hwnd: isize,
    pipeline: Arc<DictationPipeline>,
    active_tab: NavTab,

    // 实时同步状态
    config: LiuyuConfig,
    overlay: OverlaySnapshot,
    stt_status: SttStatus,
    audio_level: AudioLevel,
    audio_devices: Vec<AudioDeviceInfo>,
    records: Vec<DictationRecord>,
    expanded_raw_ids: HashSet<u64>,

    // 交互状态
    autostart_enabled: bool,
    mic_monitoring: bool,
    testing_llm: bool,
    llm_test_result: Option<ConnectionTestResult>,
    testing_gemini_stt: bool,
    gemini_stt_test_result: Option<ConnectionTestResult>,
    download_progress: Option<DownloadProgress>,
    selected_profile_id: String,
    advanced_agent_open: bool,
    advanced_prompt_open: bool,
    toast_text: String,
    toast_is_error: bool,
    toast_opacity: f32,
    toast_gen: u64,
    toast_task: Option<Task<()>>,
    /// 导航页面切换轻滑淡入进度（0.0 -> 1.0，由原生 VSync 逐帧回调驱动）
    page_enter: f32,
    page_anim_scheduled: bool,
    page_anim_gen: u64,
    page_anim_last_frame: Option<Instant>,
    /// 听写、整理或模型预热期间的状态呼吸相位（非活跃自动停表零 CPU 消耗）
    status_pulse_tick: f32,
    status_pulse_task: Option<Task<()>>,
    /// 主内容区平滑滚动句柄与原生 VSync 满帧阻尼状态（随显示器刷新率满帧运行，静止自动停表零 CPU 消耗）
    scroll_handle: ScrollHandle,
    scroll_target_y: f32,
    scroll_last_applied_y: f32,
    scroll_anim_scheduled: bool,
    scroll_anim_gen: u64,
    scroll_last_frame: Option<Instant>,

    // GPUI 原生文本输入框状态（槽位 1～9 均向焦点追踪器注册）
    llm_base_url_input: Entity<InputState>,
    llm_model_input: Entity<InputState>,
    llm_api_key_input: Entity<InputState>,
    hotword_add_input: Entity<InputState>,
    agent_apps_input: Entity<InputState>,
    agent_keywords_input: Entity<InputState>,
    profile_prompt_input: Entity<InputState>,
    gemini_stt_model_input: Entity<InputState>,
    gemini_stt_api_key_input: Entity<InputState>,
    _subscriptions: Vec<Subscription>,
}

impl MainWindowView {
    pub fn new(
        pipeline: Arc<DictationPipeline>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let hwnd = extract_hwnd(window);
        apply_light_titlebar(hwnd);

        let cfg = pipeline.config.get();
        let overlay = pipeline.get_overlay_snapshot();
        let stt_status = pipeline.stt.get_status();
        let audio_devices = pipeline.list_audio_devices();
        let records = pipeline.list_records();
        let autostart_enabled = query_autostart_enabled();
        let selected_profile_id = cfg.default_profile_id.clone();

        let is_local_provider = matches!(cfg.llm_provider.as_str(), "ollama" | "local_llama");
        let init_url = if is_local_provider {
            cfg.local_llm_endpoint.clone()
        } else {
            cfg.llm_base_url.clone()
        };
        let init_model = if is_local_provider {
            cfg.local_llm_model.clone()
        } else {
            cfg.llm_model.clone()
        };
        let init_api_key = cfg.llm_api_key.clone();
        let init_gemini_stt_model = cfg.gemini_stt_model.clone();
        // 仅载入配置文件里已保存的手动密钥，绝不把系统环境变量明文填入输入框
        let init_gemini_stt_key = cfg.gemini_stt_api_key.clone();
        let init_apps = cfg.agent_apps.join("\n");
        let init_kws = cfg.agent_title_keywords.join("\n");
        let init_prompt = cfg.get_profile(&selected_profile_id).prompt;

        let llm_base_url_input = cx.new(|cx| {
            let mut st = InputState::new(window, cx)
                .placeholder("例如 https://api.deepseek.com/v1");
            st.set_value(init_url, window, cx);
            st
        });
        let llm_model_input = cx.new(|cx| {
            let mut st = InputState::new(window, cx)
                .placeholder("例如 deepseek-chat 或 gpt-4o-mini");
            st.set_value(init_model, window, cx);
            st
        });
        let llm_api_key_input = cx.new(|cx| {
            let mut st = InputState::new(window, cx)
                .placeholder("填写接口API Key（留空则日常直接保留原话）")
                .masked(true);
            st.set_value(init_api_key, window, cx);
            st
        });
        let hotword_add_input = cx.new(|cx| {
            InputState::new(window, cx).placeholder("输入专有名词、项目名或常见术语，回车添加")
        });
        let agent_apps_input = cx.new(|cx| {
            let mut st = InputState::new(window, cx)
                .multi_line(true)
                .placeholder("每行一个进程名，例如 antigravity.exe");
            st.set_value(init_apps, window, cx);
            st
        });
        let agent_keywords_input = cx.new(|cx| {
            let mut st = InputState::new(window, cx)
                .multi_line(true)
                .placeholder("每行一个浏览器标题关键词，例如 chatgpt");
            st.set_value(init_kws, window, cx);
            st
        });
        let profile_prompt_input = cx.new(|cx| {
            let mut st = InputState::new(window, cx)
                .multi_line(true)
                .placeholder("编辑该情景的大模型润色指令");
            st.set_value(init_prompt, window, cx);
            st
        });
        let gemini_stt_model_input = cx.new(|cx| {
            let mut st = InputState::new(window, cx)
                .placeholder("例如 gemini-3.5-flash-lite");
            st.set_value(init_gemini_stt_model, window, cx);
            st
        });
        let gemini_stt_api_key_input = cx.new(|cx| {
            let mut st = InputState::new(window, cx)
                .placeholder("留空自动读取环境变量 GEMINI_API_KEY 或 GOOGLE_API_KEY（不落盘）")
                .masked(true);
            st.set_value(init_gemini_stt_key, window, cx);
            st
        });

        let sub_hw = cx.subscribe_in(&hotword_add_input, window, |this, _, ev: &InputEvent, window, cx| {
            if matches!(ev, InputEvent::PressEnter { .. }) {
                this.add_hotword_from_input(window, cx);
            }
        });
        let sub_gem_model = cx.subscribe_in(
            &gemini_stt_model_input,
            window,
            |this, _, ev: &InputEvent, window, cx| {
                if matches!(ev, InputEvent::Blur | InputEvent::PressEnter { .. }) {
                    this.save_gemini_stt_fields(false, Some(window), cx);
                }
            },
        );
        let sub_gem_key = cx.subscribe_in(
            &gemini_stt_api_key_input,
            window,
            |this, _, ev: &InputEvent, window, cx| match ev {
                InputEvent::Change => cx.notify(),
                InputEvent::Blur | InputEvent::PressEnter { .. } => {
                    this.save_gemini_stt_fields(false, Some(window), cx);
                }
                _ => {}
            },
        );

        let sub_llm_key = cx.subscribe_in(
            &llm_api_key_input,
            window,
            |this, _, ev: &InputEvent, _, cx| {
                if this.config.llm_provider == "gemini" {
                    match ev {
                        InputEvent::Change => cx.notify(),
                        InputEvent::Blur | InputEvent::PressEnter { .. } => {
                            let draft = this.llm_api_key_input.read(cx).value().trim().to_string();
                            if draft != this.config.llm_api_key {
                                this.save_llm_fields(false, cx);
                            }
                        }
                        _ => {}
                    }
                }
            },
        );

        // 订阅全部 9 个输入框的 Focus 与 Blur 事件，以独立槽位编号上报流语自身是否正聚焦输入框（免疫切换焦点乱序）
        let self_focus_slot = pipeline.injector.self_focused_input_slot();
        let all_inputs = [
            llm_base_url_input.clone(),
            llm_model_input.clone(),
            llm_api_key_input.clone(),
            hotword_add_input.clone(),
            agent_apps_input.clone(),
            agent_keywords_input.clone(),
            profile_prompt_input.clone(),
            gemini_stt_model_input.clone(),
            gemini_stt_api_key_input.clone(),
        ];
        let mut subs = vec![sub_hw, sub_gem_model, sub_gem_key, sub_llm_key];
        for (idx, inp) in all_inputs.into_iter().enumerate() {
            let slot_id = (idx + 1) as u64;
            let slot = Arc::clone(&self_focus_slot);
            subs.push(cx.subscribe_in(&inp, window, move |_, _, ev: &InputEvent, _, _| {
                match ev {
                    InputEvent::Focus => slot.store(slot_id, Ordering::Release),
                    InputEvent::Blur => {
                        let _ = slot.compare_exchange(
                            slot_id,
                            0,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        );
                    }
                    _ => {}
                }
            }));
        }

        let mut view = Self {
            hwnd,
            pipeline,
            active_tab: NavTab::Dictation,
            config: cfg,
            overlay,
            stt_status,
            audio_level: AudioLevel::default(),
            audio_devices,
            records,
            expanded_raw_ids: HashSet::new(),
            autostart_enabled,
            mic_monitoring: false,
            testing_llm: false,
            llm_test_result: None,
            testing_gemini_stt: false,
            gemini_stt_test_result: None,
            download_progress: None,
            selected_profile_id,
            advanced_agent_open: true,
            advanced_prompt_open: false,
            toast_text: String::new(),
            toast_is_error: false,
            toast_opacity: 0.0,
            toast_gen: 0,
            toast_task: None,
            page_enter: 1.0,
            page_anim_scheduled: false,
            page_anim_gen: 0,
            page_anim_last_frame: None,
            status_pulse_tick: 0.0,
            status_pulse_task: None,
            scroll_handle: ScrollHandle::new(),
            scroll_target_y: 0.0,
            scroll_last_applied_y: 0.0,
            scroll_anim_scheduled: false,
            scroll_anim_gen: 0,
            scroll_last_frame: None,
            llm_base_url_input,
            llm_model_input,
            llm_api_key_input,
            hotword_add_input,
            agent_apps_input,
            agent_keywords_input,
            profile_prompt_input,
            gemini_stt_model_input,
            gemini_stt_api_key_input,
            _subscriptions: subs,
        };
        view.sync_status_pulse_loop(cx);
        view
    }

    pub fn hwnd(&self) -> isize {
        self.hwnd
    }

    pub fn on_overlay_changed(&mut self, snap: OverlaySnapshot, cx: &mut Context<Self>) {
        self.overlay = snap;
        self.sync_status_pulse_loop(cx);
        cx.notify();
    }

    pub fn on_audio_level(&mut self, level: AudioLevel, cx: &mut Context<Self>) {
        if self.mic_monitoring || self.overlay.phase == PipelinePhase::Recording {
            self.audio_level = level;
            cx.notify();
        }
    }

    pub fn on_stt_status(&mut self, st: SttStatus, cx: &mut Context<Self>) {
        self.stt_status = st;
        self.sync_status_pulse_loop(cx);
        cx.notify();
    }

    pub fn on_download_progress(&mut self, prog: DownloadProgress, cx: &mut Context<Self>) {
        let is_done = prog.phase == "done";
        let is_err = prog.phase == "error";
        if is_done {
            self.show_toast(prog.message.clone(), false, cx);
        } else if is_err {
            self.show_toast(prog.message.clone(), true, cx);
        }
        self.download_progress = Some(prog);
        cx.notify();
    }

    pub fn on_record_added(&mut self, rec: DictationRecord, cx: &mut Context<Self>) {
        self.records.insert(0, rec);
        if self.records.len() > 20 {
            self.records.truncate(20);
        }
        cx.notify();
    }

    pub fn on_config_changed(&mut self, cfg: LiuyuConfig, cx: &mut Context<Self>) {
        self.config = cfg;
        cx.notify();
    }

    pub fn on_mic_monitoring_changed(&mut self, active: bool, cx: &mut Context<Self>) {
        self.mic_monitoring = active;
        if !active {
            self.audio_level = AudioLevel::default();
        }
        cx.notify();
    }

    pub fn on_notice(&mut self, msg: String, is_error: bool, cx: &mut Context<Self>) {
        self.show_toast(msg, is_error, cx);
        cx.notify();
    }

    pub fn stop_mic_monitor_if_running(&mut self, cx: &mut Context<Self>) {
        if self.mic_monitoring {
            let _ = self.pipeline.set_mic_monitoring(false);
            self.mic_monitoring = false;
            self.audio_level = AudioLevel::default();
            cx.notify();
        }
    }

    /// 窗口收起隐藏至托盘时清理焦点槽位、停止测音与全部逐帧动画
    pub fn on_window_hidden(&mut self, cx: &mut Context<Self>) {
        self.clear_self_input_focus_slot();
        self.scroll_anim_gen = self.scroll_anim_gen.wrapping_add(1);
        self.scroll_anim_scheduled = false;
        self.scroll_last_frame = None;
        self.page_anim_gen = self.page_anim_gen.wrapping_add(1);
        self.page_anim_scheduled = false;
        self.page_anim_last_frame = None;
        if self.page_enter < 1.0 {
            self.page_enter = 1.0;
            cx.notify();
        }
        self.stop_mic_monitor_if_running(cx);
    }

    fn clear_self_input_focus_slot(&self) {
        self.pipeline
            .injector
            .self_focused_input_slot()
            .store(0, Ordering::Release);
    }

    /// 若当前聚焦槽位命中即将隐藏的输入框集合，则安全清零并移除窗口焦点
    fn clear_hidden_input_slots(&self, slots: &[u64], window: &mut Window) {
        let cur = self
            .pipeline
            .injector
            .self_focused_input_slot()
            .load(Ordering::Acquire);
        if slots.contains(&cur) {
            let _ = self.pipeline.injector.self_focused_input_slot().compare_exchange(
                cur,
                0,
                Ordering::AcqRel,
                Ordering::Acquire,
            );
            window.blur();
        }
    }

    fn reset_scroll_to_top(&mut self) {
        self.scroll_anim_gen = self.scroll_anim_gen.wrapping_add(1);
        self.scroll_anim_scheduled = false;
        self.scroll_last_frame = None;
        self.scroll_target_y = 0.0;
        self.scroll_last_applied_y = 0.0;
        self.scroll_handle.set_offset(point(px(0.0), px(0.0)));
    }

    fn switch_tab(&mut self, tab: NavTab, window: &mut Window, cx: &mut Context<Self>) {
        if self.active_tab == tab {
            return;
        }
        if !matches!(tab, NavTab::Dictation | NavTab::InputHotkeys) {
            self.stop_mic_monitor_if_running(cx);
        }
        self.clear_self_input_focus_slot();
        window.blur();
        self.active_tab = tab;
        self.reset_scroll_to_top();
        self.start_page_transition(window, cx);
        cx.notify();
    }

    /// 拦截主内容区垂直滚轮事件，基于 GPUI 原生 VSync 逐帧回调驱动满刷新率平滑滚动（自动匹配显示器原生高刷，静止零占用）
    fn handle_smooth_wheel(
        &mut self,
        ev: &ScrollWheelEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if ev.modifiers.control || ev.modifiers.shift {
            return;
        }
        let max_y = f32::from(self.scroll_handle.max_offset().height).max(0.0);
        if max_y <= 0.5 {
            return;
        }
        let line_h = f32::from(window.line_height().max(px(22.0)));
        let raw_delta_y = match ev.delta {
            ScrollDelta::Lines(p) => p.y * line_h * 1.25,
            ScrollDelta::Pixels(p) => f32::from(p.y),
        };
        if raw_delta_y.abs() < 0.01 {
            return;
        }

        let cur_y = f32::from(self.scroll_handle.offset().y).clamp(-max_y, 0.0);
        if !self.scroll_anim_scheduled || (cur_y - self.scroll_last_applied_y).abs() > 0.5 {
            self.scroll_target_y = cur_y;
            self.scroll_last_applied_y = cur_y;
        }

        let next_target = (self.scroll_target_y + raw_delta_y).clamp(-max_y, 0.0);
        self.scroll_target_y = next_target;
        cx.stop_propagation();

        let diff = self.scroll_target_y - cur_y;
        if diff.abs() > 0.2 {
            self.schedule_smooth_scroll_frame(window, cx);
        } else if diff.abs() > 0.01 {
            // 高精度触控板极慢亚像素微滑直接贴合目标，避免被吞掉
            self.scroll_handle.set_offset(point(px(0.0), px(next_target)));
            self.scroll_last_applied_y = next_target;
            cx.notify();
        }
    }

    fn schedule_smooth_scroll_frame(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.scroll_anim_scheduled {
            return;
        }
        self.scroll_anim_scheduled = true;
        if self.scroll_last_frame.is_none() {
            self.scroll_last_frame = Some(Instant::now());
        }
        let epoch = self.scroll_anim_gen;
        cx.on_next_frame(window, move |view, window, cx| {
            view.step_smooth_scroll_frame(epoch, window, cx);
        });
    }

    fn step_smooth_scroll_frame(
        &mut self,
        epoch: u64,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if epoch != self.scroll_anim_gen {
            return;
        }
        self.scroll_anim_scheduled = false;

        let now = Instant::now();
        let dt = self
            .scroll_last_frame
            .replace(now)
            .map(|prev| now.saturating_duration_since(prev).as_secs_f32())
            .unwrap_or(1.0 / 120.0)
            .clamp(0.0005, 0.05);

        let max_y = f32::from(self.scroll_handle.max_offset().height).max(0.0);
        let cur_y = f32::from(self.scroll_handle.offset().y);

        // 若用户正在手动拖动右侧滚动条导致位移偏离插值轨迹（最小步进约 1 px），立即交出控制权并停表
        if (cur_y - self.scroll_last_applied_y).abs() > 0.5 {
            self.scroll_target_y = cur_y.clamp(-max_y, 0.0);
            self.scroll_last_applied_y = cur_y;
            self.scroll_last_frame = None;
            return;
        }

        let target = self.scroll_target_y.clamp(-max_y, 0.0);
        self.scroll_target_y = target;
        let diff = target - cur_y;
        if diff.abs() < 0.25 {
            self.scroll_handle.set_offset(point(px(0.0), px(target)));
            self.scroll_last_applied_y = target;
            self.scroll_last_frame = None;
            cx.notify();
            return;
        }

        // 帧率无关指数阻尼缓动（时间常数约 62 ms）：直接贴合显示器硬件垂直同步逐帧推进
        let factor = 1.0 - (-dt * 16.0).exp();
        let next_y = (cur_y + diff * factor).clamp(-max_y, 0.0);
        self.scroll_handle.set_offset(point(px(0.0), px(next_y)));
        self.scroll_last_applied_y = next_y;
        cx.notify();
        self.schedule_smooth_scroll_frame(window, cx);
    }

    /// 丝滑触发导航页淡入轻滑动画（约 160 ms，直连硬件 VSync 满刷新率逐帧推进）
    fn start_page_transition(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.page_anim_gen = self.page_anim_gen.wrapping_add(1);
        self.page_enter = 0.0;
        self.page_anim_scheduled = false;
        self.page_anim_last_frame = Some(Instant::now());
        self.schedule_page_transition_frame(window, cx);
    }

    fn schedule_page_transition_frame(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.page_anim_scheduled {
            return;
        }
        self.page_anim_scheduled = true;
        let epoch = self.page_anim_gen;
        cx.on_next_frame(window, move |view, window, cx| {
            view.step_page_transition_frame(epoch, window, cx);
        });
    }

    fn step_page_transition_frame(
        &mut self,
        epoch: u64,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if epoch != self.page_anim_gen {
            return;
        }
        self.page_anim_scheduled = false;
        let now = Instant::now();
        let dt = self
            .page_anim_last_frame
            .replace(now)
            .map(|prev| now.saturating_duration_since(prev).as_secs_f32())
            .unwrap_or(1.0 / 120.0)
            .clamp(0.0005, 0.05);

        self.page_enter = (self.page_enter + dt * 6.2).min(1.0);
        cx.notify();
        if self.page_enter >= 1.0 {
            self.page_anim_last_frame = None;
        } else {
            self.schedule_page_transition_frame(window, cx);
        }
    }

    /// 仅在听写、整理或本地模型预热期间驱动柔和呼吸动效（测音由独立电平流驱动，待机自动停表保持 0% 后台 CPU）
    fn sync_status_pulse_loop(&mut self, cx: &mut Context<Self>) {
        let need_pulse = self.overlay.phase != PipelinePhase::Idle
            || (self.config.stt_engine != "gemini" && self.stt_status.loading);
        if !need_pulse {
            self.status_pulse_task = None;
            self.status_pulse_tick = 0.0;
            return;
        }
        if self.status_pulse_task.is_some() {
            return;
        }
        self.status_pulse_task = Some(cx.spawn(async move |weak, cx| {
            loop {
                cx.background_executor()
                    .timer(Duration::from_millis(24))
                    .await;
                let keep = weak
                    .update(cx, |view, cx| {
                        let active = view.overlay.phase != PipelinePhase::Idle
                            || (view.config.stt_engine != "gemini" && view.stt_status.loading);
                        if !active {
                            view.status_pulse_task = None;
                            return false;
                        }
                        view.status_pulse_tick += 0.11;
                        cx.notify();
                        true
                    })
                    .unwrap_or(false);
                if !keep {
                    break;
                }
            }
        }));
    }

    /// 显示带淡入与 3.2 秒后自动轻柔淡出的顶部状态提示条
    fn show_toast(&mut self, msg: impl Into<String>, is_error: bool, cx: &mut Context<Self>) {
        self.toast_text = msg.into();
        self.toast_is_error = is_error;
        self.toast_opacity = 0.15;
        self.toast_gen = self.toast_gen.wrapping_add(1);
        let gen_id = self.toast_gen;

        #[derive(PartialEq, Eq)]
        enum FadeStep {
            Continue,
            Done,
            Aborted,
        }

        self.toast_task = Some(cx.spawn(async move |weak, cx| {
            // 淡入阶段（约 120 ms），若被新 toast 取代或视图销毁则立即提前退出
            for _ in 0..8 {
                cx.background_executor()
                    .timer(Duration::from_millis(14))
                    .await;
                let step = weak
                    .update(cx, |view, cx| {
                        if view.toast_gen != gen_id {
                            return FadeStep::Aborted;
                        }
                        view.toast_opacity = (view.toast_opacity + 0.14).min(1.0);
                        cx.notify();
                        if view.toast_opacity < 1.0 {
                            FadeStep::Continue
                        } else {
                            FadeStep::Done
                        }
                    })
                    .unwrap_or(FadeStep::Aborted);
                match step {
                    FadeStep::Continue => {}
                    FadeStep::Done => break,
                    FadeStep::Aborted => return,
                }
            }
            // 停留展示 3.2 秒
            cx.background_executor()
                .timer(Duration::from_millis(3200))
                .await;
            // 轻柔淡出阶段（约 180 ms）
            loop {
                cx.background_executor()
                    .timer(Duration::from_millis(16))
                    .await;
                let keep = weak
                    .update(cx, |view, cx| {
                        if view.toast_gen != gen_id {
                            return false;
                        }
                        view.toast_opacity = (view.toast_opacity - 0.10).max(0.0);
                        if view.toast_opacity <= 0.01 {
                            view.toast_text.clear();
                            view.toast_opacity = 0.0;
                            view.toast_task = None;
                            cx.notify();
                            return false;
                        }
                        cx.notify();
                        true
                    })
                    .unwrap_or(false);
                if !keep {
                    break;
                }
            }
        }));
    }

    fn set_toast(&mut self, msg: impl Into<String>, is_error: bool, cx: &mut Context<Self>) {
        self.show_toast(msg, is_error, cx);
    }

    fn mutate_config<F>(&mut self, mutate: F, toast: Option<&str>, cx: &mut Context<Self>)
    where
        F: FnOnce(&mut LiuyuConfig),
    {
        match self.pipeline.update_config(mutate) {
            Ok(next) => {
                self.config = next;
                if let Some(msg) = toast {
                    self.set_toast(msg, false, cx);
                }
            }
            Err(e) => {
                self.set_toast(format!("保存配置失败：{}", e), true, cx);
            }
        }
        cx.notify();
    }

    fn is_local_provider(provider: &str) -> bool {
        matches!(provider, "ollama" | "local_llama")
    }

    fn switch_provider(&mut self, provider: &str, window: &mut Window, cx: &mut Context<Self>) {
        let was_local = Self::is_local_provider(&self.config.llm_provider);
        let now_local = Self::is_local_provider(provider);

        // 先保留当前输入框的草稿再切换
        let cur_url = self.llm_base_url_input.read(cx).value().trim().to_string();
        let cur_model = self.llm_model_input.read(cx).value().trim().to_string();
        let cur_key = self.llm_api_key_input.read(cx).value().trim().to_string();
        let new_provider = provider.to_string();

        self.mutate_config(
            |c| {
                if was_local {
                    c.local_llm_endpoint = cur_url;
                    c.local_llm_model = cur_model;
                } else {
                    c.llm_base_url = cur_url;
                    c.llm_model = cur_model;
                    c.llm_api_key = cur_key;
                }
                c.llm_provider = new_provider.clone();
                // 若当前地址或模型仍属于内置默认值或为空，切换服务商时自动替换为目标服务商推荐配置
                const DEFAULT_MODELS: &[&str] = &[
                    "",
                    "gpt-4o-mini",
                    "deepseek-chat",
                    "gemini-2.5-flash",
                    "gemini-3.5-flash-lite",
                    "claude-3-5-haiku-latest",
                    "qwen2.5:7b",
                    "gemma3:4b",
                ];
                const DEFAULT_CLOUD_URLS: &[&str] = &[
                    "",
                    "https://api.openai.com/v1",
                    "https://api.deepseek.com/v1",
                ];
                const DEFAULT_LOCAL_URLS: &[&str] = &[
                    "",
                    "http://127.0.0.1:11434",
                    "http://127.0.0.1:11434/v1",
                    "http://127.0.0.1:8080/v1",
                ];
                match new_provider.as_str() {
                    "deepseek" => {
                        if DEFAULT_CLOUD_URLS.contains(&c.llm_base_url.as_str()) {
                            c.llm_base_url = "https://api.deepseek.com/v1".into();
                        }
                        if DEFAULT_MODELS.contains(&c.llm_model.as_str()) {
                            c.llm_model = "deepseek-chat".into();
                        }
                    }
                    "gemini" => {
                        if DEFAULT_MODELS.contains(&c.llm_model.as_str()) {
                            c.llm_model = "gemini-3.5-flash-lite".into();
                        }
                    }
                    "anthropic" => {
                        if DEFAULT_MODELS.contains(&c.llm_model.as_str()) {
                            c.llm_model = "claude-3-5-haiku-latest".into();
                        }
                    }
                    "ollama" => {
                        if DEFAULT_LOCAL_URLS.contains(&c.local_llm_endpoint.as_str()) {
                            c.local_llm_endpoint = "http://127.0.0.1:11434".into();
                        }
                        if DEFAULT_MODELS.contains(&c.local_llm_model.as_str()) {
                            c.local_llm_model = "qwen2.5:7b".into();
                        }
                    }
                    "local_llama" => {
                        if DEFAULT_LOCAL_URLS.contains(&c.local_llm_endpoint.as_str()) {
                            c.local_llm_endpoint = "http://127.0.0.1:8080/v1".into();
                        }
                    }
                    _ => {
                        if DEFAULT_CLOUD_URLS.contains(&c.llm_base_url.as_str()) {
                            c.llm_base_url = "https://api.openai.com/v1".into();
                        }
                        if DEFAULT_MODELS.contains(&c.llm_model.as_str()) {
                            c.llm_model = "gpt-4o-mini".into();
                        }
                    }
                }
            },
            None,
            cx,
        );

        if now_local && !was_local {
            // 切到本地服务商后隐藏 API Key 输入框（槽位 3），主动清零焦点防误判
            self.clear_hidden_input_slots(&[3], window);
        }
        if matches!(provider, "gemini" | "anthropic") {
            // 切到官方预设地址服务商后隐藏 Base URL 输入框（槽位 1），同步清零焦点防误判
            self.clear_hidden_input_slots(&[1], window);
        }
        let next_url = if now_local {
            self.config.local_llm_endpoint.clone()
        } else {
            self.config.llm_base_url.clone()
        };
        let next_model = if now_local {
            self.config.local_llm_model.clone()
        } else {
            self.config.llm_model.clone()
        };
        self.llm_base_url_input
            .update(cx, |s, cx| s.set_value(next_url, window, cx));
        self.llm_model_input
            .update(cx, |s, cx| s.set_value(next_model, window, cx));
        self.llm_test_result = None;
        cx.notify();
    }

    fn switch_stt_engine(&mut self, engine: &str, window: &mut Window, cx: &mut Context<Self>) {
        let target = if engine == "gemini" {
            "gemini"
        } else {
            "local_qwen"
        };
        if self.config.stt_engine == target && self.config.onboarding_completed {
            return;
        }
        // 离开 Gemini 引擎前先保存当前输入框草稿并清理即将隐藏的槽位焦点
        if self.config.stt_engine == "gemini" && target != "gemini" {
            self.save_gemini_stt_fields(false, Some(window), cx);
            self.clear_hidden_input_slots(&[8, 9], window);
        } else if self.config.stt_engine != "gemini" && target == "gemini" {
            self.clear_hidden_input_slots(&[1, 2, 3], window);
        }
        let toast = if target == "gemini" {
            "已切换为Gemini原生音频听写（支持情绪标签，本地千问将自动卸载省内存）"
        } else {
            "已切换为本地离线千问模型，正在后台预热……"
        };
        self.mutate_config(
            |c| {
                c.stt_engine = target.into();
                c.onboarding_completed = true;
            },
            Some(toast),
            cx,
        );
        self.sync_status_pulse_loop(cx);
    }

    fn select_gemini_stt_model(&mut self, model: &str, window: &mut Window, cx: &mut Context<Self>) {
        let m = model.trim().to_string();
        self.gemini_stt_model_input
            .update(cx, |s, cx| s.set_value(m.clone(), window, cx));
        self.mutate_config(
            |c| c.gemini_stt_model = m,
            Some("已更新Gemini听写模型"),
            cx,
        );
        self.gemini_stt_test_result = None;
    }

    fn save_gemini_stt_fields(
        &mut self,
        show_toast: bool,
        window: Option<&mut Window>,
        cx: &mut Context<Self>,
    ) {
        let raw_model = self
            .gemini_stt_model_input
            .read(cx)
            .value()
            .trim()
            .to_string();
        let fell_back_default = raw_model.is_empty();
        let model = if fell_back_default {
            "gemini-3.5-flash-lite".to_string()
        } else {
            raw_model
        };
        if fell_back_default {
            if let Some(win) = window {
                let fill = model.clone();
                self.gemini_stt_model_input
                    .update(cx, |s, cx| s.set_value(fill, win, cx));
            }
        }
        // 严格只保存输入框内的手动文本；留空即保存空字符串，绝不将环境变量值写入 config.toml
        let manual_key = self
            .gemini_stt_api_key_input
            .read(cx)
            .value()
            .trim()
            .to_string();

        let changed =
            self.config.gemini_stt_model != model || self.config.gemini_stt_api_key != manual_key;
        if !changed && !show_toast {
            return;
        }
        let toast = if show_toast {
            if manual_key.is_empty() {
                Some("已保存Gemini配置（留空将自动读取环境变量，绝不落盘保存）")
            } else {
                Some("已保存Gemini配置与手动密钥")
            }
        } else {
            None
        };
        self.mutate_config(
            |c| {
                c.gemini_stt_model = model;
                c.gemini_stt_api_key = manual_key;
            },
            toast,
            cx,
        );
    }

    fn trigger_test_gemini_stt(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.testing_gemini_stt {
            return;
        }
        self.save_gemini_stt_fields(false, Some(window), cx);
        self.testing_gemini_stt = true;
        self.gemini_stt_test_result = None;
        cx.notify();

        let (tx, rx) = tokio::sync::oneshot::channel::<ConnectionTestResult>();
        self.pipeline.run_test_gemini_stt(move |res| {
            let _ = tx.send(res);
        });

        cx.spawn(async move |weak, cx| {
            let res = rx.await;
            let _ = weak.update(cx, |view, cx| {
                view.testing_gemini_stt = false;
                match res {
                    Ok(r) => view.gemini_stt_test_result = Some(r),
                    Err(_) => {
                        view.set_toast("Gemini测速任务意外中止，请重试", true, cx);
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn gemini_key_status_info(manual_key: &str) -> (&'static str, &'static str, u32, u32) {
        match resolve_gemini_api_key(manual_key).source {
            GeminiKeySource::Manual => (
                "手动密钥生效",
                "当前使用上方手动填写的密钥；删空输入框后将自动改读环境变量",
                ACCENT_BLUE_SOFT,
                ACCENT_BLUE,
            ),
            GeminiKeySource::EnvGeminiApiKey => (
                "已命中 GEMINI_API_KEY",
                "输入框已留空，运行期自动读取系统环境变量 GEMINI_API_KEY（优先于 GOOGLE_API_KEY，不落盘）",
                STATUS_GREEN_SOFT,
                STATUS_GREEN,
            ),
            GeminiKeySource::EnvGoogleApiKey => (
                "已命中 GOOGLE_API_KEY",
                "输入框已留空且未检测到 GEMINI_API_KEY，已自动回退读取环境变量 GOOGLE_API_KEY（不落盘）",
                STATUS_GREEN_SOFT,
                STATUS_GREEN,
            ),
            GeminiKeySource::Missing => (
                "未检测到可用密钥",
                "输入框为空且未检测到环境变量 GEMINI_API_KEY 或 GOOGLE_API_KEY，请填写密钥或配置环境变量",
                STATUS_RED_SOFT,
                STATUS_RED,
            ),
        }
    }

    fn save_llm_fields(&mut self, show_toast: bool, cx: &mut Context<Self>) {
        let url = self.llm_base_url_input.read(cx).value().trim().to_string();
        let model = self.llm_model_input.read(cx).value().trim().to_string();
        let key = self.llm_api_key_input.read(cx).value().trim().to_string();
        let is_local = Self::is_local_provider(&self.config.llm_provider);

        self.mutate_config(
            |c| {
                if is_local {
                    c.local_llm_endpoint = url;
                    c.local_llm_model = model;
                } else {
                    c.llm_base_url = url;
                    c.llm_model = model;
                    c.llm_api_key = key;
                }
            },
            if show_toast {
                Some("已保存大模型润色配置")
            } else {
                None
            },
            cx,
        );
    }

    fn trigger_test_llm(&mut self, cx: &mut Context<Self>) {
        if self.testing_llm {
            return;
        }
        // 测试前先串行落盘最新输入框内容，确保测的是刚填的参数
        self.save_llm_fields(false, cx);
        self.testing_llm = true;
        self.llm_test_result = None;
        cx.notify();

        let (tx, rx) = tokio::sync::oneshot::channel::<ConnectionTestResult>();
        self.pipeline.run_test_llm_connection(move |res| {
            let _ = tx.send(res);
        });

        // 零轮询事件驱动等待，若测试任务异常中断也必然复位 testing_llm，绝不锁死按钮
        cx.spawn(async move |weak, cx| {
            let res = rx.await;
            let _ = weak.update(cx, |view, cx| {
                view.testing_llm = false;
                match res {
                    Ok(r) => view.llm_test_result = Some(r),
                    Err(_) => {
                        view.set_toast("连接测试任务意外中止，请重试", true, cx);
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn add_hotword_from_input(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let raw = self.hotword_add_input.read(cx).value().trim().to_string();
        if raw.is_empty() {
            return;
        }
        let parts: Vec<String> = raw
            .split(|c: char| matches!(c, ',' | '，' | '、' | ';' | '；' | '\n'))
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        if parts.is_empty() {
            return;
        }

        let is_gemini = self.config.stt_engine == "gemini";
        self.mutate_config(
            |c| {
                let target = if is_gemini {
                    &mut c.gemini_hotwords
                } else {
                    &mut c.hotwords
                };
                for word in parts {
                    if !target.iter().any(|w| w.eq_ignore_ascii_case(&word)) {
                        target.push(word);
                    }
                }
            },
            Some(if is_gemini {
                "已添加到Gemini专属热词表"
            } else {
                "已更新千问自定义热词并将在后台同步"
            }),
            cx,
        );
        self.hotword_add_input
            .update(cx, |s, cx| s.set_value("", window, cx));
    }

    fn remove_hotword(&mut self, word: String, cx: &mut Context<Self>) {
        let is_gemini = self.config.stt_engine == "gemini";
        self.mutate_config(
            |c| {
                if is_gemini {
                    c.gemini_hotwords.retain(|w| w != &word);
                } else {
                    c.hotwords.retain(|w| w != &word);
                }
            },
            Some(if is_gemini {
                "已移除该Gemini词条"
            } else {
                "已移除该千问自定义词条"
            }),
            cx,
        );
    }

    fn save_agent_lists(&mut self, cx: &mut Context<Self>) {
        let apps: Vec<String> = self
            .agent_apps_input
            .read(cx)
            .value()
            .lines()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from)
            .collect();
        let kws: Vec<String> = self
            .agent_keywords_input
            .read(cx)
            .value()
            .lines()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from)
            .collect();

        self.mutate_config(
            |c| {
                c.agent_apps = apps;
                c.agent_title_keywords = kws;
            },
            Some("已保存AI环境识别清单"),
            cx,
        );
    }

    fn select_profile_for_edit(&mut self, profile_id: String, window: &mut Window, cx: &mut Context<Self>) {
        self.selected_profile_id = profile_id.clone();
        let prompt = self.config.get_profile(&profile_id).prompt;
        self.profile_prompt_input
            .update(cx, |s, cx| s.set_value(prompt, window, cx));
        cx.notify();
    }

    fn save_selected_profile_prompt(&mut self, cx: &mut Context<Self>) {
        let pid = self.selected_profile_id.clone();
        let prompt_val = self.profile_prompt_input.read(cx).value().trim().to_string();
        if prompt_val.is_empty() {
            self.set_toast("情景提示词不可为空", true, cx);
            cx.notify();
            return;
        }
        self.mutate_config(
            |c| {
                if let Some(p) = c.profiles.iter_mut().find(|p| p.id == pid) {
                    p.prompt = prompt_val;
                }
            },
            Some("已保存当前情景模板提示词"),
            cx,
        );
    }

    fn toggle_mic_monitoring(&mut self, cx: &mut Context<Self>) {
        let want = !self.mic_monitoring;
        match self.pipeline.set_mic_monitoring(want) {
            Ok(()) => {
                self.mic_monitoring = want;
                if !want {
                    self.audio_level = AudioLevel::default();
                }
            }
            Err(e) => {
                self.set_toast(format!("无法启动麦克风测音：{}", e), true, cx);
            }
        }
        cx.notify();
    }

    fn toggle_autostart(&mut self, cx: &mut Context<Self>) {
        let next = !self.autostart_enabled;
        match apply_autostart_enabled(next) {
            Ok(()) => {
                self.autostart_enabled = query_autostart_enabled();
                self.set_toast(
                    if self.autostart_enabled {
                        "已开启开机自动启动（登录桌面后静默驻留托盘）"
                    } else {
                        "已关闭开机自动启动"
                    },
                    false,
                    cx,
                );
            }
            Err(e) => {
                self.set_toast(e, true, cx);
            }
        }
        cx.notify();
    }

    fn render_sidebar(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let nav_items = [
            (NavTab::Dictation, "听写", "实时状态与记录"),
            (NavTab::InputHotkeys, "输入与快捷键", "按键、麦克风与浮条"),
            (NavTab::ModelLexicon, "模型与词库", "听写引擎、润色与热词"),
            (NavTab::Advanced, "高级设置", "自启、AI清单与模板"),
        ];

        let mut nav_list = div().flex().flex_col().gap(px(4.0));
        for (tab, label, sub) in nav_items {
            let active = self.active_tab == tab;
            let row = div()
                .id(SharedString::from(format!("nav-{:?}", tab)))
                .w_full()
                .px(px(12.0))
                .py(px(9.0))
                .rounded(px(9.0))
                .cursor_pointer()
                .bg(if active {
                    rgb(ACCENT_BLUE_SOFT)
                } else {
                    rgb(BG_SIDEBAR)
                })
                .hover(move |s| {
                    if active {
                        s.bg(rgb(ACCENT_BLUE_SOFT))
                    } else {
                        s.bg(rgb(BG_HOVER))
                    }
                })
                .on_click(cx.listener(move |this, _, window, cx| {
                    this.switch_tab(tab, window, cx);
                }))
                .flex()
                .flex_col()
                .gap(px(2.0))
                .child(
                    div()
                        .text_size(px(13.5))
                        .font_weight(if active {
                            FontWeight::SEMIBOLD
                        } else {
                            FontWeight::MEDIUM
                        })
                        .text_color(rgb(if active { ACCENT_BLUE } else { TEXT_PRIMARY }))
                        .child(label),
                )
                .child(
                    div()
                        .text_size(px(11.0))
                        .text_color(rgb(if active { ACCENT_BLUE } else { TEXT_MUTED }))
                        .child(sub),
                );
            nav_list = nav_list.child(row);
        }

        // 左下角当前听写引擎常驻状态卡（随 Gemini / 本地千问自动切换）
        let is_gemini_engine = self.config.stt_engine == "gemini";
        let (dot_col, stt_title, stt_sub): (u32, String, String) = if is_gemini_engine {
            let resolved = resolve_gemini_api_key(&self.config.gemini_stt_api_key);
            let model_name = if self.config.gemini_stt_model.trim().is_empty() {
                "gemini-3.5-flash-lite"
            } else {
                self.config.gemini_stt_model.trim()
            };
            if resolved.is_available() {
                let src_short = match resolved.source {
                    GeminiKeySource::Manual => "手动密钥",
                    GeminiKeySource::EnvGeminiApiKey => "GEMINI_API_KEY",
                    GeminiKeySource::EnvGoogleApiKey => "GOOGLE_API_KEY",
                    GeminiKeySource::Missing => "未配置",
                };
                (
                    STATUS_GREEN,
                    "Gemini引擎已就绪".into(),
                    format!("{} · {}", model_name, src_short),
                )
            } else {
                (
                    STATUS_RED,
                    "Gemini密钥未就绪".into(),
                    "请配置环境变量或手动填写".into(),
                )
            }
        } else if self.stt_status.loaded {
            (
                STATUS_GREEN,
                "千问本地引擎已就绪".into(),
                "Qwen3-ASR 0.6B 直连".into(),
            )
        } else if self.stt_status.loading {
            (
                ACCENT_BLUE,
                "正在预热千问引擎……".into(),
                "后台加载不阻塞操作".into(),
            )
        } else if self.stt_status.model_ready {
            (
                STATUS_AMBER,
                "模型就绪待加载".into(),
                "首次说话自动唤醒".into(),
            )
        } else {
            (
                STATUS_RED,
                "未检测到本地模型".into(),
                "请在模型页一键下载".into(),
            )
        };

        let trigger_summary = match self.config.recording_mode.as_str() {
            "toggle" => format!("单击{}切换", format_hotkey_label(&self.config.push_to_talk_key)),
            "push_to_talk" => {
                format!("长按{}说话", format_hotkey_label(&self.config.push_to_talk_key))
            }
            _ => format!(
                "{}短按切换 / 长按说话",
                format_hotkey_label(&self.config.push_to_talk_key)
            ),
        };

        // 侧边栏状态点在本地模型预热或听写进行中呈现柔和脉冲呼吸晕环
        let pulse_alpha =
            if (!is_gemini_engine && self.stt_status.loading) || self.overlay.phase != PipelinePhase::Idle {
                0.18 + 0.30 * self.status_pulse_tick.sin().abs()
            } else {
                0.0
            };
        let status_indicator = div()
            .w(px(14.0))
            .h(px(14.0))
            .rounded(px(999.0))
            .bg(Hsla::from(rgb(dot_col)).opacity(pulse_alpha))
            .flex()
            .items_center()
            .justify_center()
            .flex_shrink_0()
            .child(status_dot(dot_col, 8.0));

        div()
            .w(px(210.0))
            .h_full()
            .flex_shrink_0()
            .bg(rgb(BG_SIDEBAR))
            .border_r_1()
            .border_color(rgb(BORDER_LINE))
            .p(px(14.0))
            .flex()
            .flex_col()
            .justify_between()
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(16.0))
                    // 品牌抬头
                    .child(
                        div()
                            .px(px(6.0))
                            .pt(px(4.0))
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap(px(10.0))
                            .child(
                                div()
                                    .w(px(32.0))
                                    .h(px(32.0))
                                    .rounded(px(9.0))
                                    .bg(rgb(ACCENT_BLUE))
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .text_color(rgb(0xFFFFFF))
                                    .text_size(px(15.0))
                                    .font_weight(FontWeight::BOLD)
                                    .child("语"),
                            )
                            .child(
                                div()
                                    .flex()
                                    .flex_col()
                                    .child(
                                        div()
                                            .text_size(px(15.5))
                                            .font_weight(FontWeight::BOLD)
                                            .text_color(rgb(TEXT_PRIMARY))
                                            .child("流语"),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(11.0))
                                            .text_color(rgb(TEXT_MUTED))
                                            .child("原生语音听写"),
                                    ),
                            ),
                    )
                    .child(nav_list),
            )
            .child(
                div()
                    .p(px(11.0))
                    .rounded(px(10.0))
                    .bg(rgb(BG_CARD))
                    .border_1()
                    .border_color(rgb(BORDER_LINE))
                    .flex()
                    .flex_col()
                    .gap(px(6.0))
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap(px(7.0))
                            .child(status_indicator)
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .overflow_hidden()
                                    .whitespace_nowrap()
                                    .text_size(px(12.0))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(rgb(TEXT_PRIMARY))
                                    .child(SharedString::from(stt_title)),
                            ),
                    )
                    .child(
                        div()
                            .w_full()
                            .min_w_0()
                            .overflow_hidden()
                            .whitespace_nowrap()
                            .text_size(px(11.0))
                            .text_color(rgb(TEXT_SECONDARY))
                            .child(SharedString::from(stt_sub)),
                    )
                    .child(hairline())
                    .child(
                        div()
                            .text_size(px(11.0))
                            .text_color(rgb(TEXT_MUTED))
                            .child(SharedString::from(format!("当前：{}", trigger_summary))),
                    ),
            )
    }

    fn render_meter_bars(&self, height_px: f32) -> impl IntoElement {
        let mut row = div()
            .flex()
            .flex_row()
            .items_end()
            .gap(px(3.0))
            .h(px(height_px));
        for &b in &self.audio_level.bands {
            let h = (3.0 + b.clamp(0.0, 1.0) * (height_px - 3.0)).clamp(3.0, height_px);
            row = row.child(
                div()
                    .w(px(4.0))
                    .h(px(h))
                    .rounded(px(999.0))
                    .bg(rgb(if b > 0.08 { ACCENT_BLUE } else { 0xD1D1D6 })),
            );
        }
        row
    }

    fn render_tab_dictation(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let is_rec = self.overlay.phase == PipelinePhase::Recording;
        let is_proc = self.overlay.phase == PipelinePhase::Processing;

        let primary_label = format_hotkey_label(&self.config.push_to_talk_key);

        let hero_title = if is_rec {
            "正在听写……".to_string()
        } else if is_proc {
            "正在识别并进框……".to_string()
        } else if self.config.recording_mode == "toggle" {
            format!("单击{}开始听写，再按结束", primary_label)
        } else if self.config.recording_mode == "push_to_talk" {
            format!("按住{}说话，松开自动结束", primary_label)
        } else {
            format!("短按{}切换，或长按说话松手即停", primary_label)
        };

        let clip_hint = if self.config.save_to_clipboard_on_no_input {
            "；未点输入框时自动留存剪贴板"
        } else {
            ""
        };
        let is_gemini_engine = self.config.stt_engine == "gemini";
        let gemini_key_ready = resolve_gemini_api_key(&self.config.gemini_stt_api_key).is_available();
        let hero_sub = if is_gemini_engine {
            let emo_desc = match self.config.gemini_emotion_mode.as_str() {
                "off" => "情绪标签已关闭",
                "always" => "AI环境每句附带【情绪】标签",
                _ => "AI环境明显语气自动附带【情绪】标签",
            };
            if self.config.preserve_raw_in_agent {
                format!("Gemini原生听写一步直出 · {}；日常应用一步润色{}", emo_desc, clip_hint)
            } else {
                format!("Gemini原生听写全局一步直出 · {}{}", emo_desc, clip_hint)
            }
        } else if self.config.preserve_raw_in_agent {
            format!("AI环境完整保留原话；日常应用走大模型润色{}", clip_hint)
        } else {
            format!("全局统一按所选润色模式输出{}", clip_hint)
        };

        let hero_dot = if is_rec {
            STATUS_RED
        } else if is_proc {
            ACCENT_BLUE
        } else if is_gemini_engine {
            if gemini_key_ready {
                STATUS_GREEN
            } else {
                STATUS_RED
            }
        } else if self.stt_status.loaded {
            STATUS_GREEN
        } else {
            STATUS_AMBER
        };

        let hero_halo_alpha = if is_rec || is_proc {
            0.18 + 0.30 * self.status_pulse_tick.sin().abs()
        } else {
            0.0
        };
        let hero_indicator = div()
            .w(px(18.0))
            .h(px(18.0))
            .rounded(px(999.0))
            .bg(Hsla::from(rgb(hero_dot)).opacity(hero_halo_alpha))
            .flex()
            .items_center()
            .justify_center()
            .flex_shrink_0()
            .child(status_dot(hero_dot, 10.0));

        // 顶部主就绪卡
        let delivery_mode = self.config.delivery_mode.clone();
        let hero_card = card().child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .justify_between()
                .gap(px(14.0))
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .flex()
                        .flex_col()
                        .gap(px(5.0))
                        .child(
                            div()
                                .flex()
                                .flex_row()
                                .items_center()
                                .gap(px(8.0))
                                .child(hero_indicator)
                                .child(
                                    div()
                                        .flex_1()
                                        .min_w_0()
                                        .text_size(px(16.0))
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(rgb(TEXT_PRIMARY))
                                        .child(SharedString::from(hero_title)),
                                ),
                        )
                        .child(
                            div()
                                .w_full()
                                .min_w_0()
                                .text_size(px(12.5))
                                .text_color(rgb(TEXT_SECONDARY))
                                .child(SharedString::from(hero_sub)),
                        ),
                )
                .child(
                    div()
                        .flex_shrink_0()
                        .flex()
                        .flex_row()
                        .items_center()
                        .gap(px(8.0))
                        .when(is_gemini_engine, |d| {
                            d.child(badge("Gemini原生音频", AGENT_INDIGO_SOFT, AGENT_INDIGO))
                                .child(secondary_button(
                                    "home-goto-model",
                                    "引擎设置",
                                    false,
                                    cx.listener(|this, _, window, cx| {
                                        this.switch_tab(NavTab::ModelLexicon, window, cx);
                                    }),
                                ))
                        })
                        .when(!is_gemini_engine, |d| {
                            d.child(
                                segmented_group()
                                    .child(segmented_option(
                                        "seg-del-batch",
                                        "说完统一进框",
                                        delivery_mode != "streaming",
                                        cx.listener(|this, _, _, cx| {
                                            this.mutate_config(
                                                |c| c.delivery_mode = "batch".into(),
                                                None,
                                                cx,
                                            );
                                        }),
                                    ))
                                    .child(segmented_option(
                                        "seg-del-stream",
                                        "边说边进框",
                                        delivery_mode == "streaming",
                                        cx.listener(|this, _, _, cx| {
                                            this.mutate_config(
                                                |c| c.delivery_mode = "streaming".into(),
                                                None,
                                                cx,
                                            );
                                        }),
                                    )),
                            )
                        }),
                ),
        );

        // 实时状态卡片（仅听写/收尾中显示）
        let live_card = if is_rec || is_proc {
            let preview_body = if !self.overlay.preview_text.trim().is_empty() {
                self.overlay.preview_text.clone()
            } else if is_proc {
                "正在识别并整理刚说的内容……".to_string()
            } else if self.config.delivery_mode != "streaming" || is_gemini_engine {
                "正在聆听，结束录音后将一次性识别并进框……".to_string()
            } else {
                "正在聆听人声……".to_string()
            };
            let ctx_badge = if self.overlay.is_agent_context {
                badge("AI原话直通", AGENT_INDIGO_SOFT, AGENT_INDIGO)
            } else {
                badge("日常大模型润色", ACCENT_BLUE_SOFT, ACCENT_BLUE)
            };
            Some(
                card()
                    .border_color(rgb(ACCENT_BLUE_BORDER))
                    .bg(rgb(0xF6F8FB))
                    .child(
                        div()
                            .w_full()
                            .min_w_0()
                            .flex()
                            .flex_row()
                            .items_center()
                            .justify_between()
                            .gap(px(12.0))
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .flex()
                                    .flex_row()
                                    .items_center()
                                    .gap(px(8.0))
                                    .child(div().flex_shrink_0().child(ctx_badge))
                                    .child(
                                        div()
                                            .flex_1()
                                            .min_w_0()
                                            .overflow_hidden()
                                            .whitespace_nowrap()
                                            .text_size(px(12.0))
                                            .text_color(rgb(TEXT_SECONDARY))
                                            .child(SharedString::from(if self.overlay.app_name.is_empty() {
                                                "当前前台窗口".to_string()
                                            } else {
                                                format!("目标应用：{}", self.overlay.app_name)
                                            })),
                                    ),
                            )
                            .child(div().flex_shrink_0().child(self.render_meter_bars(18.0))),
                    )
                    .child(
                        div()
                            .w_full()
                            .min_w_0()
                            .text_size(px(14.0))
                            .text_color(rgb(TEXT_PRIMARY))
                            .child(SharedString::from(preview_body)),
                    ),
            )
        } else {
            None
        };

        // 3 格快捷状态条
        let cur_mic_label = if self.config.audio_input_device.trim().is_empty() {
            "系统默认麦克风".to_string()
        } else {
            self.audio_devices
                .iter()
                .find(|d| d.raw_name == self.config.audio_input_device)
                .map(|d| d.display_name.clone())
                .unwrap_or_else(|| self.config.audio_input_device.clone())
        };

        let quick_strip = div()
            .w_full()
            .flex()
            .flex_row()
            .gap(px(12.0))
            // 格 1：麦克风与测音
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .bg(rgb(BG_CARD))
                    .border_1()
                    .border_color(rgb(BORDER_LINE))
                    .rounded(px(12.0))
                    .p(px(14.0))
                    .flex()
                    .flex_col()
                    .gap(px(8.0))
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .text_size(px(12.0))
                                    .text_color(rgb(TEXT_MUTED))
                                    .child(if self.config.keep_mic_warm {
                                        "麦克风（常驻待命）"
                                    } else {
                                        "麦克风（按需启用）"
                                    }),
                            )
                            .child(secondary_button(
                                "home-mic-test",
                                if self.mic_monitoring { "停止测音" } else { "测音" },
                                self.mic_monitoring,
                                cx.listener(|this, _, _, cx| this.toggle_mic_monitoring(cx)),
                            )),
                    )
                    .child(
                        div()
                            .text_size(px(13.0))
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(rgb(TEXT_PRIMARY))
                            .overflow_hidden()
                            .whitespace_nowrap()
                            .child(SharedString::from(cur_mic_label)),
                    )
                    .child(self.render_meter_bars(16.0)),
            )
            // 格 2：快捷键速览
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .bg(rgb(BG_CARD))
                    .border_1()
                    .border_color(rgb(BORDER_LINE))
                    .rounded(px(12.0))
                    .p(px(14.0))
                    .flex()
                    .flex_col()
                    .justify_between()
                    .gap(px(8.0))
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .text_size(px(12.0))
                                    .text_color(rgb(TEXT_MUTED))
                                    .child("全局快捷键"),
                            )
                            .child(secondary_button(
                                "home-goto-hk",
                                "调整",
                                false,
                                cx.listener(|this, _, window, cx| {
                                    this.switch_tab(NavTab::InputHotkeys, window, cx);
                                }),
                            )),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(4.0))
                            .child(
                                div()
                                    .text_size(px(13.0))
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(rgb(TEXT_PRIMARY))
                                    .child(SharedString::from(format!(
                                        "主键：{}（{}）",
                                        primary_label,
                                        match self.config.recording_mode.as_str() {
                                            "toggle" => "纯单击切换",
                                            "push_to_talk" => "纯长按说话",
                                            _ => "短按切换 / 长按说话",
                                        }
                                    ))),
                            )
                            .child(
                                div()
                                    .text_size(px(12.0))
                                    .text_color(rgb(TEXT_SECONDARY))
                                    .child(SharedString::from(
                                        if self.config.save_to_clipboard_on_no_input {
                                            "Esc取消 · 未进框自动留存剪贴板"
                                        } else if self.config.restore_clipboard {
                                            "Esc取消 · 粘贴后自动还原剪贴板"
                                        } else {
                                            "Esc取消 · 粘贴后保留剪贴板内容"
                                        },
                                    )),
                            ),
                    ),
            )
            // 格 3：顶部浮条开关
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .bg(rgb(BG_CARD))
                    .border_1()
                    .border_color(rgb(BORDER_LINE))
                    .rounded(px(12.0))
                    .p(px(14.0))
                    .flex()
                    .flex_col()
                    .justify_between()
                    .gap(px(8.0))
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .text_size(px(12.0))
                                    .text_color(rgb(TEXT_MUTED))
                                    .child("顶部听写浮条"),
                            )
                            .child(apple_switch(
                                "home-sw-overlay",
                                self.config.show_overlay,
                                cx.listener(|this, _, _, cx| {
                                    this.mutate_config(
                                        |c| c.show_overlay = !c.show_overlay,
                                        None,
                                        cx,
                                    );
                                }),
                            )),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(4.0))
                            .child(
                                div()
                                    .text_size(px(13.0))
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(rgb(TEXT_PRIMARY))
                                    .child(if self.config.show_overlay {
                                        "极简动态波浪浮条"
                                    } else {
                                        "已隐藏悬浮条"
                                    }),
                            )
                            .child(
                                div()
                                    .text_size(px(12.0))
                                    .text_color(rgb(TEXT_SECONDARY))
                                    .child(match self.config.overlay_position.as_str() {
                                        "top_right" => "位置：屏幕右上角",
                                        "bottom_center" => "位置：屏幕底部居中",
                                        _ => "位置：屏幕顶部居中",
                                    }),
                            ),
                    ),
            );

        // 最近听写记录列表
        let mut records_card = card().child(
            div()
                .w_full()
                .min_w_0()
                .flex()
                .flex_row()
                .items_center()
                .justify_between()
                .gap(px(12.0))
                .child(
                    div().flex_1().min_w_0().child(card_header(
                        "最近听写记录",
                        Some("本次运行期间保留最近20条，支持一键复制与原话对照"),
                    )),
                )
                .child(
                    div()
                        .flex_shrink_0()
                        .text_size(px(12.0))
                        .text_color(rgb(TEXT_MUTED))
                        .child(SharedString::from(format!("共{}条", self.records.len()))),
                ),
        );

        if self.records.is_empty() {
            records_card = records_card.child(
                div()
                    .w_full()
                    .py(px(28.0))
                    .rounded(px(10.0))
                    .bg(rgb(BG_SUBTLE))
                    .flex()
                    .flex_col()
                    .items_center()
                    .justify_center()
                    .gap(px(6.0))
                    .child(
                        div()
                            .text_size(px(13.5))
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(rgb(TEXT_SECONDARY))
                            .child("还没有听写记录"),
                    )
                    .child(
                        div()
                            .text_size(px(12.0))
                            .text_color(rgb(TEXT_MUTED))
                            .child(SharedString::from(format!(
                                "切到任意输入框，按{}开始说话即可自动进框",
                                primary_label
                            ))),
                    ),
            );
        } else {
            let mut list_col = div().w_full().min_w_0().flex().flex_col().gap(px(10.0));
            for rec in &self.records {
                let rec_id = rec.id;
                let final_copy = rec.final_text.clone();
                let raw_copy = rec.raw_text.clone();
                let has_diff = rec.raw_text.trim() != rec.final_text.trim();
                let expanded = self.expanded_raw_ids.contains(&rec_id);

                let (mode_label, m_bg, m_fg) = match rec.mode.as_str() {
                    "gemini_agent" => ("Gemini原话", AGENT_INDIGO_SOFT, AGENT_INDIGO),
                    "gemini_daily" => ("Gemini润色", ACCENT_BLUE_SOFT, ACCENT_BLUE),
                    "agent_raw" => ("AI原话", AGENT_INDIGO_SOFT, AGENT_INDIGO),
                    "llm" => ("大模型润色", ACCENT_BLUE_SOFT, ACCENT_BLUE),
                    "local_llm" => ("本地大模型", STATUS_GREEN_SOFT, STATUS_GREEN),
                    "fallback_raw" => ("已回退原话", STATUS_AMBER_SOFT, STATUS_AMBER),
                    _ => ("原话直出", BG_SUBTLE, TEXT_SECONDARY),
                };
                let emotion_badge_text = rec.emotion.as_ref().map(|e| format!("【{}】", e));

                let mut item = div()
                    .w_full()
                    .min_w_0()
                    .p(px(13.0))
                    .rounded(px(10.0))
                    .bg(rgb(0xFAFAFC))
                    .border_1()
                    .border_color(rgb(BORDER_LINE))
                    .flex()
                    .flex_col()
                    .gap(px(8.0))
                    .child(
                        div()
                            .w_full()
                            .min_w_0()
                            .flex()
                            .flex_row()
                            .items_center()
                            .justify_between()
                            .gap(px(8.0))
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .flex()
                                    .flex_row()
                                    .items_center()
                                    .gap(px(8.0))
                                    .child(div().flex_shrink_0().child(badge(mode_label, m_bg, m_fg)))
                                    .when_some(emotion_badge_text, |d, emo_txt| {
                                        d.child(div().flex_shrink_0().child(badge(
                                            emo_txt,
                                            STATUS_AMBER_SOFT,
                                            STATUS_AMBER,
                                        )))
                                    })
                                    .child(
                                        div()
                                            .flex_1()
                                            .min_w_0()
                                            .overflow_hidden()
                                            .whitespace_nowrap()
                                            .text_size(px(11.5))
                                            .text_color(rgb(TEXT_MUTED))
                                            .child(SharedString::from(format!(
                                                "{} · {} · 识别 {} ms{}",
                                                rec.timestamp,
                                                if rec.app_name.is_empty() {
                                                    "桌面窗口"
                                                } else {
                                                    rec.app_name.as_str()
                                                },
                                                rec.stt_ms,
                                                if rec.llm_ms > 0 {
                                                    let step = if matches!(
                                                        rec.mode.as_str(),
                                                        "agent_raw" | "verbatim" | "short_raw"
                                                    ) {
                                                        "校准"
                                                    } else {
                                                        "润色"
                                                    };
                                                    format!(" / {} {} ms", step, rec.llm_ms)
                                                } else {
                                                    String::new()
                                                }
                                            ))),
                                    ),
                            )
                            .child(
                                div()
                                    .flex_shrink_0()
                                    .flex()
                                    .flex_row()
                                    .items_center()
                                    .gap(px(6.0))
                                    .when(has_diff, |d| {
                                        d.child(secondary_button(
                                            SharedString::from(format!("rec-diff-{}", rec_id)),
                                            if expanded { "收起原话" } else { "对比原话" },
                                            expanded,
                                            cx.listener(move |this, _, _, cx| {
                                                if !this.expanded_raw_ids.remove(&rec_id) {
                                                    this.expanded_raw_ids.insert(rec_id);
                                                }
                                                cx.notify();
                                            }),
                                        ))
                                    })
                                    .child(secondary_button(
                                        SharedString::from(format!("rec-cp-{}", rec_id)),
                                        "复制",
                                        false,
                                        cx.listener(move |this, _, _, cx| {
                                            if this.pipeline.injector.save_to_clipboard_only(&final_copy) {
                                                this.set_toast("已复制结果到剪贴板", false, cx);
                                            } else {
                                                this.set_toast("写入剪贴板失败，请重试", true, cx);
                                            }
                                            cx.notify();
                                        }),
                                    )),
                            ),
                    )
                    .child(
                        div()
                            .w_full()
                            .min_w_0()
                            .text_size(px(13.5))
                            .text_color(rgb(TEXT_PRIMARY))
                            .child(SharedString::from(rec.final_text.clone())),
                    )
                    .when(
                        (rec.mode == "fallback_raw"
                            || rec.note.contains("剪贴板")
                            || rec.note.contains("校准")
                            || rec.note.contains("回退"))
                            && !rec.note.is_empty(),
                        |d| {
                            let note_color = if rec.note.contains("剪贴板") {
                                ACCENT_BLUE
                            } else if rec.note.contains("校准") {
                                AGENT_INDIGO
                            } else {
                                STATUS_AMBER
                            };
                            d.child(
                                div()
                                    .w_full()
                                    .min_w_0()
                                    .text_size(px(11.5))
                                    .text_color(rgb(note_color))
                                    .child(SharedString::from(rec.note.clone())),
                            )
                        },
                    );

                if expanded && has_diff {
                    item = item.child(
                        div()
                            .w_full()
                            .min_w_0()
                            .p(px(10.0))
                            .rounded(px(8.0))
                            .bg(rgb(BG_CARD))
                            .border_1()
                            .border_color(rgb(BORDER_LINE))
                            .flex()
                            .flex_col()
                            .gap(px(6.0))
                            .child(
                                div()
                                    .w_full()
                                    .min_w_0()
                                    .flex()
                                    .flex_row()
                                    .items_center()
                                    .justify_between()
                                    .child(
                                        div()
                                            .text_size(px(11.5))
                                            .font_weight(FontWeight::MEDIUM)
                                            .text_color(rgb(TEXT_MUTED))
                                            .child("原始口述识别"),
                                    )
                                    .child(secondary_button(
                                        SharedString::from(format!("rec-cpraw-{}", rec_id)),
                                        "复制原话",
                                        false,
                                        cx.listener(move |this, _, _, cx| {
                                            if this.pipeline.injector.save_to_clipboard_only(&raw_copy) {
                                                this.set_toast("已复制原始口述到剪贴板", false, cx);
                                            } else {
                                                this.set_toast("写入剪贴板失败，请重试", true, cx);
                                            }
                                            cx.notify();
                                        }),
                                    )),
                            )
                            .child(
                                div()
                                    .w_full()
                                    .min_w_0()
                                    .text_size(px(12.5))
                                    .text_color(rgb(TEXT_SECONDARY))
                                    .child(SharedString::from(rec.raw_text.clone())),
                            ),
                    );
                }

                list_col = list_col.child(item);
            }
            records_card = records_card.child(list_col);
        }

        // 首次启动且未通过安装向导预选引擎时，展示轻量化双引擎二选一引导卡
        let onboarding_card = if !self.config.onboarding_completed {
            let env_src = detect_gemini_env_source();
            let (env_tag, env_bg, env_fg) = match env_src {
                GeminiKeySource::EnvGeminiApiKey => {
                    ("已检测到 GEMINI_API_KEY", STATUS_GREEN_SOFT, STATUS_GREEN)
                }
                GeminiKeySource::EnvGoogleApiKey => {
                    ("已检测到 GOOGLE_API_KEY", STATUS_GREEN_SOFT, STATUS_GREEN)
                }
                _ => ("需配置环境变量或手动密钥", STATUS_AMBER_SOFT, STATUS_AMBER),
            };
            Some(
                card()
                    .border_color(rgb(ACCENT_BLUE_BORDER))
                    .bg(rgb(0xF6F8FB))
                    .child(card_header(
                        "欢迎使用流语 · 选择默认语音听写引擎",
                        Some("首次选择后立即生效，日后随时可在“模型与词库”页一键切换"),
                    ))
                    .child(
                        div()
                            .w_full()
                            .min_w_0()
                            .flex()
                            .flex_row()
                            .gap(px(12.0))
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .p(px(13.0))
                                    .rounded(px(10.0))
                                    .bg(rgb(BG_CARD))
                                    .border_1()
                                    .border_color(rgb(ACCENT_BLUE_BORDER))
                                    .flex()
                                    .flex_col()
                                    .justify_between()
                                    .gap(px(10.0))
                                    .child(
                                        div()
                                            .w_full()
                                            .min_w_0()
                                            .flex()
                                            .flex_col()
                                            .gap(px(6.0))
                                            .child(
                                                div()
                                                    .flex()
                                                    .flex_row()
                                                    .flex_wrap()
                                                    .items_center()
                                                    .gap(px(6.0))
                                                    .child(
                                                        div()
                                                            .text_size(px(13.5))
                                                            .font_weight(FontWeight::SEMIBOLD)
                                                            .text_color(rgb(TEXT_PRIMARY))
                                                            .child("Gemini原生音频听写"),
                                                    )
                                                    .child(badge(env_tag, env_bg, env_fg)),
                                            )
                                            .child(
                                                div()
                                                    .w_full()
                                                    .min_w_0()
                                                    .text_size(px(12.0))
                                                    .text_color(rgb(TEXT_SECONDARY))
                                                    .child("默认使用 gemini-3.5-flash-lite，约1秒一步出字并原生识别语气情绪，无需下载838 MB本地模型。"),
                                            ),
                                    )
                                    .child(primary_button(
                                        "onboard-pick-gemini",
                                        "选用Gemini原生听写",
                                        false,
                                        cx.listener(|this, _, window, cx| {
                                            this.switch_stt_engine("gemini", window, cx);
                                        }),
                                    )),
                            )
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .p(px(13.0))
                                    .rounded(px(10.0))
                                    .bg(rgb(BG_CARD))
                                    .border_1()
                                    .border_color(rgb(BORDER_LINE))
                                    .flex()
                                    .flex_col()
                                    .justify_between()
                                    .gap(px(10.0))
                                    .child(
                                        div()
                                            .w_full()
                                            .min_w_0()
                                            .flex()
                                            .flex_col()
                                            .gap(px(6.0))
                                            .child(
                                                div()
                                                    .flex()
                                                    .flex_row()
                                                    .flex_wrap()
                                                    .items_center()
                                                    .gap(px(6.0))
                                                    .child(
                                                        div()
                                                            .text_size(px(13.5))
                                                            .font_weight(FontWeight::SEMIBOLD)
                                                            .text_color(rgb(TEXT_PRIMARY))
                                                            .child("本地离线千问模型"),
                                                    )
                                                    .child(badge("纯本地离线", BG_SUBTLE, TEXT_SECONDARY)),
                                            )
                                            .child(
                                                div()
                                                    .w_full()
                                                    .min_w_0()
                                                    .text_size(px(12.0))
                                                    .text_color(rgb(TEXT_SECONDARY))
                                                    .child("采用本地千问Qwen3-ASR 0.6B，断网可用且不上传音频，首次使用需下载约838 MB模型文件。"),
                                            ),
                                    )
                                    .child(secondary_button(
                                        "onboard-pick-qwen",
                                        "选用本地离线千问",
                                        false,
                                        cx.listener(|this, _, window, cx| {
                                            this.switch_stt_engine("local_qwen", window, cx);
                                        }),
                                    )),
                            ),
                    ),
            )
        } else {
            None
        };

        let mut page = div()
            .w_full()
            .min_w_0()
            .flex()
            .flex_col()
            .gap(px(16.0));
        if let Some(ob) = onboarding_card {
            page = page.child(ob);
        }
        page = page.child(hero_card);
        if let Some(lc) = live_card {
            page = page.child(lc);
        }
        page.child(quick_strip).child(records_card)
    }

    fn render_tab_input_hotkeys(&self, cx: &mut Context<Self>) -> impl IntoElement {
        // 卡片 1：全局快捷键设定（单键自适应，无多余独立切换键）
        let mut primary_chips = div().flex().flex_row().flex_wrap().gap(px(8.0));
        for &(val, label) in PRIMARY_KEY_PRESETS {
            let selected = self.config.push_to_talk_key.eq_ignore_ascii_case(val);
            let key_val = val.to_string();
            primary_chips = primary_chips.child(option_chip(
                SharedString::from(format!("pk-{}", val)),
                label,
                selected,
                cx.listener(move |this, _, _, cx| {
                    let v = key_val.clone();
                    this.mutate_config(
                        |c| c.push_to_talk_key = v.clone(),
                        Some("已更新主听写快捷键"),
                        cx,
                    );
                }),
            ));
        }

        let rec_mode = self.config.recording_mode.clone();
        let hotkey_card = card()
            .child(card_header(
                "全局快捷键",
                Some("一键双用：短按松手保持录音、再按即停，长按说话松手即停，全系统即时响应"),
            ))
            .child(setting_row(
                "主快捷键触发方式",
                "推荐“智能双用”：380 ms内松手保持录音，按住满380 ms松手直接结束",
                segmented_group()
                    .child(segmented_option(
                        "hk-mode-hybrid",
                        "智能双用",
                        rec_mode != "push_to_talk" && rec_mode != "toggle",
                        cx.listener(|this, _, _, cx| {
                            this.mutate_config(
                                |c| c.recording_mode = "hybrid".into(),
                                Some("已切换为智能双用模式（短按切换 / 长按说话）"),
                                cx,
                            );
                        }),
                    ))
                    .child(segmented_option(
                        "hk-mode-ptt",
                        "纯长按",
                        rec_mode == "push_to_talk",
                        cx.listener(|this, _, _, cx| {
                            this.mutate_config(
                                |c| c.recording_mode = "push_to_talk".into(),
                                Some("已切换为纯长按说话模式"),
                                cx,
                            );
                        }),
                    ))
                    .child(segmented_option(
                        "hk-mode-toggle",
                        "纯单击",
                        rec_mode == "toggle",
                        cx.listener(|this, _, _, cx| {
                            this.mutate_config(
                                |c| c.recording_mode = "toggle".into(),
                                Some("已切换为纯单击切换模式"),
                                cx,
                            );
                        }),
                    )),
            ))
            .child(hairline())
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(8.0))
                    .child(
                        div()
                            .text_size(px(13.0))
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(rgb(TEXT_PRIMARY))
                            .child("主听写快捷键"),
                    )
                    .child(primary_chips),
            )
            .child(hairline())
            .child(
                div()
                    .flex()
                    .flex_row()
                    .flex_wrap()
                    .gap(px(16.0))
                    .text_size(px(12.0))
                    .text_color(rgb(TEXT_SECONDARY))
                    .child("取消录音：Esc")
                    .child(SharedString::from(format!(
                        "重贴上次结果：{}",
                        format_hotkey_label(&self.config.paste_last_key)
                    )))
                    .child(SharedString::from(format!(
                        "重贴上次原话：{}",
                        format_hotkey_label(&self.config.paste_last_raw_key)
                    ))),
            );

        // 卡片 2：进框与智能场景分流
        let delivery_mode = self.config.delivery_mode.clone();
        let input_card = card()
            .child(card_header(
                "进框节奏与智能分流",
                Some("区分AI编程对话与日常打字场景，兼顾原始思维链与日常书面流畅度"),
            ))
            .child(setting_row(
                "文字进框方式",
                if self.config.stt_engine == "gemini" {
                    "仅本地千问支持边说边进框，当前Gemini模式固定采用说完统一进框"
                } else {
                    "推荐“说完统一进框”：结束录音后一次性识别进框，不中途来回删改"
                },
                segmented_group()
                    .child(segmented_option(
                        "in-del-batch",
                        "说完统一进框",
                        delivery_mode != "streaming",
                        cx.listener(|this, _, _, cx| {
                            this.mutate_config(|c| c.delivery_mode = "batch".into(), None, cx);
                        }),
                    ))
                    .child(segmented_option(
                        "in-del-stream",
                        "边说边进框",
                        delivery_mode == "streaming",
                        cx.listener(|this, _, _, cx| {
                            this.mutate_config(|c| c.delivery_mode = "streaming".into(), None, cx);
                        }),
                    )),
            ))
            .child(hairline())
            .child(setting_row(
                "AI环境完整保留原话",
                "在Antigravity、Cursor、VS Code、终端及网页AI对话中跳过整段润色，保留原始表达",
                apple_switch(
                    "sw-agent-raw",
                    self.config.preserve_raw_in_agent,
                    cx.listener(|this, _, _, cx| {
                        this.mutate_config(
                            |c| c.preserve_raw_in_agent = !c.preserve_raw_in_agent,
                            None,
                            cx,
                        );
                    }),
                ),
            ))
            .child(hairline())
            .child(setting_row(
                "原话精准校准“的、地、得”",
                if self.config.stt_engine == "gemini" {
                    "仅用于本地千问模式；Gemini原生听写已一步识别“的、地、得”无需二次请求"
                } else {
                    "保留原话时借助已配置的大模型按编号定位仅替换用错的“的、地、得”，不增删改写其他字（无相关字时跳过请求）"
                },
                apple_switch(
                    "sw-fix-de-particles",
                    self.config.fix_de_particles_with_llm,
                    cx.listener(|this, _, _, cx| {
                        this.mutate_config(
                            |c| c.fix_de_particles_with_llm = !c.fix_de_particles_with_llm,
                            None,
                            cx,
                        );
                    }),
                ),
            ))
            .child(hairline())
            .child(setting_row(
                "粘贴上屏后自动还原原剪贴板",
                "仅当成功进框且剪贴板未被新内容覆盖时还原，不破坏日常复制记录",
                apple_switch(
                    "sw-restore-clip",
                    self.config.restore_clipboard,
                    cx.listener(|this, _, _, cx| {
                        this.mutate_config(
                            |c| c.restore_clipboard = !c.restore_clipboard,
                            None,
                            cx,
                        );
                    }),
                ),
            ))
            .child(hairline())
            .child(setting_row(
                "未确认进框时保留到剪贴板",
                "常见输入框上屏后自动还原原剪贴板；未点输入框或特殊窗口无法确认时，保留结果在剪贴板兜底不丢字",
                apple_switch(
                    "sw-save-clip-fallback",
                    self.config.save_to_clipboard_on_no_input,
                    cx.listener(|this, _, _, cx| {
                        this.mutate_config(
                            |c| c.save_to_clipboard_on_no_input = !c.save_to_clipboard_on_no_input,
                            None,
                            cx,
                        );
                    }),
                ),
            ));

        // 卡片 3：顶部听写浮条
        let pos = self.config.overlay_position.clone();
        let overlay_card = card()
            .child(card_header(
                "顶部声纹浮条",
                Some("极简陶瓷白动态音量波浪胶囊，无多余文字预览与提示，说完轻柔淡出隐身"),
            ))
            .child(setting_row(
                "显示声纹浮条",
                "关闭后静默听写，仅在托盘与主界面展示状态",
                apple_switch(
                    "sw-show-overlay",
                    self.config.show_overlay,
                    cx.listener(|this, _, _, cx| {
                        this.mutate_config(|c| c.show_overlay = !c.show_overlay, None, cx);
                    }),
                ),
            ))
            .child(hairline())
            .child(setting_row(
                "浮条摆放位置",
                "默认置于屏幕顶部居中，完全避开下方常见聊天与代码输入框",
                segmented_group()
                    .child(segmented_option(
                        "pos-top-center",
                        "顶部居中",
                        pos == "top_center",
                        cx.listener(|this, _, _, cx| {
                            this.mutate_config(
                                |c| c.overlay_position = "top_center".into(),
                                None,
                                cx,
                            );
                        }),
                    ))
                    .child(segmented_option(
                        "pos-top-right",
                        "右上角",
                        pos == "top_right",
                        cx.listener(|this, _, _, cx| {
                            this.mutate_config(
                                |c| c.overlay_position = "top_right".into(),
                                None,
                                cx,
                            );
                        }),
                    ))
                    .child(segmented_option(
                        "pos-bottom-center",
                        "底部居中",
                        pos == "bottom_center",
                        cx.listener(|this, _, _, cx| {
                            this.mutate_config(
                                |c| c.overlay_position = "bottom_center".into(),
                                None,
                                cx,
                            );
                        }),
                    )),
            ));

        // 卡片 4：麦克风设备与声音反馈
        let mut mic_list = div().flex().flex_row().flex_wrap().gap(px(8.0));
        mic_list = mic_list.child(option_chip(
            "mic-default",
            "跟随系统默认麦克风",
            self.config.audio_input_device.trim().is_empty(),
            cx.listener(|this, _, _, cx| {
                this.mutate_config(
                    |c| c.audio_input_device.clear(),
                    Some("已切换为跟随系统默认麦克风"),
                    cx,
                );
            }),
        ));
        for (idx, dev) in self.audio_devices.iter().enumerate() {
            let selected = self.config.audio_input_device == dev.raw_name;
            let raw_name = dev.raw_name.clone();
            let label = if dev.is_default {
                format!("{}（默认）", dev.display_name)
            } else {
                dev.display_name.clone()
            };
            mic_list = mic_list.child(option_chip(
                SharedString::from(format!("mic-dev-{}", idx)),
                label,
                selected,
                cx.listener(move |this, _, _, cx| {
                    let rn = raw_name.clone();
                    this.mutate_config(
                        |c| c.audio_input_device = rn,
                        Some("已切换录音麦克风设备"),
                        cx,
                    );
                }),
            ));
        }

        let mic_card = card()
            .child(
                div()
                    .w_full()
                    .min_w_0()
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .gap(px(12.0))
                    .child(div().flex_1().min_w_0().child(card_header(
                        "麦克风与声音反馈",
                        Some(if self.config.keep_mic_warm {
                            "常驻保持麦克风待命，开口响应更快"
                        } else {
                            "仅在听写时开启麦克风，平时自动释放"
                        }),
                    )))
                    .child(
                        div()
                            .flex_shrink_0()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap(px(8.0))
                            .child(secondary_button(
                                "mic-refresh",
                                "刷新设备",
                                false,
                                cx.listener(|this, _, _, cx| {
                                    this.audio_devices = this.pipeline.list_audio_devices();
                                    this.set_toast(
                                        format!("已刷新，发现{}台麦克风设备", this.audio_devices.len()),
                                        false,
                                        cx,
                                    );
                                    cx.notify();
                                }),
                            ))
                            .child(secondary_button(
                                "mic-monitor-btn",
                                if self.mic_monitoring { "停止测音" } else { "实时测音" },
                                self.mic_monitoring,
                                cx.listener(|this, _, _, cx| this.toggle_mic_monitoring(cx)),
                            )),
                    ),
            )
            .child(mic_list)
            .child(
                div()
                    .w_full()
                    .min_w_0()
                    .p(px(10.0))
                    .rounded(px(9.0))
                    .bg(rgb(BG_SUBTLE))
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .gap(px(12.0))
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .text_size(px(12.0))
                            .text_color(rgb(TEXT_SECONDARY))
                            .child(if self.mic_monitoring {
                                "正在实时采音，请正常说话观察右侧电平跳动"
                            } else if self.config.keep_mic_warm {
                                "麦克风当前保持常驻待命，点击“实时测音”可测试收音电平"
                            } else {
                                "麦克风当前已释放，点击“实时测音”可测试收音电平"
                            }),
                    )
                    .child(div().flex_shrink_0().child(self.render_meter_bars(20.0))),
            )
            .child(hairline())
            .child(setting_row(
                "起止柔和提示音",
                "开启或结束听写时播放轻微提示音",
                apple_switch(
                    "sw-audio-fb",
                    self.config.audio_feedback,
                    cx.listener(|this, _, _, cx| {
                        this.mutate_config(|c| c.audio_feedback = !c.audio_feedback, None, cx);
                    }),
                ),
            ));

        div()
            .w_full()
            .min_w_0()
            .flex()
            .flex_col()
            .gap(px(16.0))
            .child(hotkey_card)
            .child(input_card)
            .child(overlay_card)
            .child(mic_card)
    }

    fn render_tab_model_lexicon(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let is_gemini = self.config.stt_engine == "gemini";
        let is_downloading = self.pipeline.is_downloading_model();
        let (stt_badge_label, stt_bg, stt_fg) = if self.stt_status.loaded {
            ("已加载就绪", STATUS_GREEN_SOFT, STATUS_GREEN)
        } else if self.stt_status.loading {
            ("正在加载……", ACCENT_BLUE_SOFT, ACCENT_BLUE)
        } else if self.stt_status.model_ready {
            ("文件已就绪", STATUS_AMBER_SOFT, STATUS_AMBER)
        } else {
            ("尚未下载", STATUS_RED_SOFT, STATUS_RED)
        };

        // 卡片 1：语音听写引擎（顶部一键切换 Gemini 原生音频 / 本地离线千问）
        let mut stt_card = card().child(
            div()
                .w_full()
                .min_w_0()
                .flex()
                .flex_row()
                .items_center()
                .justify_between()
                .gap(px(12.0))
                .child(div().flex_1().min_w_0().child(card_header(
                    "语音听写引擎",
                    Some(if is_gemini {
                        "由Gemini直接听音频一步转写，支持语气情绪标签且不占用本地千问内存"
                    } else {
                        "纯本地离线千问Qwen3-ASR 0.6B识别，断网可用且不上传音频"
                    }),
                )))
                .child(
                    div().flex_shrink_0().child(
                        segmented_group()
                            .child(segmented_option(
                                "eng-gemini",
                                "Gemini原生音频",
                                is_gemini,
                                cx.listener(|this, _, window, cx| {
                                    this.switch_stt_engine("gemini", window, cx);
                                }),
                            ))
                            .child(segmented_option(
                                "eng-local-qwen",
                                "本地离线千问",
                                !is_gemini,
                                cx.listener(|this, _, window, cx| {
                                    this.switch_stt_engine("local_qwen", window, cx);
                                }),
                            )),
                    ),
                ),
        );

        if is_gemini {
            let cur_model = self.gemini_stt_model_input.read(cx).value().trim().to_string();
            let live_key_draft = self
                .gemini_stt_api_key_input
                .read(cx)
                .value()
                .trim()
                .to_string();
            let (ks_label, ks_detail, ks_bg, ks_fg) = Self::gemini_key_status_info(&live_key_draft);

            let mut model_chips = div().flex().flex_row().flex_wrap().gap(px(8.0));
            for &(model_id, label) in GEMINI_STT_MODEL_PRESETS {
                let selected = cur_model.eq_ignore_ascii_case(model_id);
                let mid = model_id.to_string();
                model_chips = model_chips.child(option_chip(
                    SharedString::from(format!("gem-m-{}", model_id)),
                    label,
                    selected,
                    cx.listener(move |this, _, window, cx| {
                        this.select_gemini_stt_model(&mid, window, cx);
                    }),
                ));
            }

            let emo_mode = self.config.gemini_emotion_mode.clone();
            let out_mode = self.config.output_mode.clone();

            stt_card = stt_card
                .child(hairline())
                .child(
                    div()
                        .w_full()
                        .min_w_0()
                        .flex()
                        .flex_col()
                        .gap(px(8.0))
                        .child(
                            div()
                                .text_size(px(13.0))
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(rgb(TEXT_PRIMARY))
                                .child("推荐模型预设"),
                        )
                        .child(model_chips),
                )
                .child(
                    div()
                        .w_full()
                        .min_w_0()
                        .flex()
                        .flex_row()
                        .gap(px(12.0))
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .flex()
                                .flex_col()
                                .gap(px(6.0))
                                .child(
                                    div()
                                        .text_size(px(12.5))
                                        .font_weight(FontWeight::MEDIUM)
                                        .text_color(rgb(TEXT_PRIMARY))
                                        .child("模型名称"),
                                )
                                .child(Input::new(&self.gemini_stt_model_input)),
                        )
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .flex()
                                .flex_col()
                                .gap(px(6.0))
                                .child(
                                    div()
                                        .text_size(px(12.5))
                                        .font_weight(FontWeight::MEDIUM)
                                        .text_color(rgb(TEXT_PRIMARY))
                                        .child("API Key（留空自动读取环境变量）"),
                                )
                                .child(Input::new(&self.gemini_stt_api_key_input).mask_toggle()),
                        ),
                )
                .child(
                    div()
                        .w_full()
                        .min_w_0()
                        .p(px(10.0))
                        .rounded(px(9.0))
                        .bg(rgb(BG_SUBTLE))
                        .flex()
                        .flex_row()
                        .items_center()
                        .gap(px(8.0))
                        .child(div().flex_shrink_0().child(badge(ks_label, ks_bg, ks_fg)))
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .text_size(px(12.0))
                                .text_color(rgb(TEXT_SECONDARY))
                                .child(ks_detail),
                        ),
                )
                .child(hairline())
                .child(setting_row(
                    "AI环境情绪与语气标签",
                    "句首使用中文全角方括号标注（如“【无奈】”），推荐仅在明显情绪或语气时标注",
                    segmented_group()
                        .child(segmented_option(
                            "emo-non-neutral",
                            "仅明显情绪",
                            emo_mode != "always" && emo_mode != "off",
                            cx.listener(|this, _, _, cx| {
                                this.mutate_config(
                                    |c| c.gemini_emotion_mode = "non_neutral".into(),
                                    None,
                                    cx,
                                );
                            }),
                        ))
                        .child(segmented_option(
                            "emo-always",
                            "每句都标",
                            emo_mode == "always",
                            cx.listener(|this, _, _, cx| {
                                this.mutate_config(
                                    |c| c.gemini_emotion_mode = "always".into(),
                                    None,
                                    cx,
                                );
                            }),
                        ))
                        .child(segmented_option(
                            "emo-off",
                            "关闭",
                            emo_mode == "off",
                            cx.listener(|this, _, _, cx| {
                                this.mutate_config(
                                    |c| c.gemini_emotion_mode = "off".into(),
                                    None,
                                    cx,
                                );
                            }),
                        )),
                ))
                .child(hairline())
                .child(setting_row(
                    "日常环境也附带情绪标签",
                    "默认关闭，避免微信、文档等日常正文里出现方括号标签",
                    apple_switch(
                        "sw-gem-emo-daily",
                        self.config.gemini_emotion_in_daily,
                        cx.listener(|this, _, _, cx| {
                            this.mutate_config(
                                |c| c.gemini_emotion_in_daily = !c.gemini_emotion_in_daily,
                                None,
                                cx,
                            );
                        }),
                    ),
                ))
                .child(hairline())
                .child(setting_row(
                    "日常环境一步输出风格",
                    "将日常情景模板融进同一次Gemini音频请求一步出稿，AI环境仍完整保留原话",
                    segmented_group()
                        .child(segmented_option(
                            "gem-om-polish",
                            "一步润色",
                            out_mode == "polish",
                            cx.listener(|this, _, _, cx| {
                                this.mutate_config(|c| c.output_mode = "polish".into(), None, cx);
                            }),
                        ))
                        .child(segmented_option(
                            "gem-om-light",
                            "轻度纠错",
                            out_mode == "light_fix",
                            cx.listener(|this, _, _, cx| {
                                this.mutate_config(
                                    |c| c.output_mode = "light_fix".into(),
                                    None,
                                    cx,
                                );
                            }),
                        ))
                        .child(segmented_option(
                            "gem-om-verbatim",
                            "纯原话",
                            out_mode == "verbatim",
                            cx.listener(|this, _, _, cx| {
                                this.mutate_config(|c| c.output_mode = "verbatim".into(), None, cx);
                            }),
                        )),
                ))
                .child(hairline())
                .child(setting_row(
                    "异常或断网时自动回退本地千问",
                    if self.stt_status.model_ready {
                        "本机已存在千问离线模型（平时不占内存，仅在Gemini异常时按需接管）"
                    } else {
                        "尚未下载本地千问模型；开启后可按需下载作为离线兜底"
                    },
                    div()
                        .flex_shrink_0()
                        .flex()
                        .flex_row()
                        .items_center()
                        .gap(px(8.0))
                        .when(!self.stt_status.model_ready, |d| {
                            d.child(secondary_button(
                                "btn-dl-fallback-qwen",
                                if is_downloading { "下载中……" } else { "下载兜底模型" },
                                is_downloading,
                                cx.listener(|this, _, _, cx| {
                                    if let Err(e) = this.pipeline.start_model_download() {
                                        this.set_toast(e, true, cx);
                                        cx.notify();
                                    }
                                }),
                            ))
                        })
                        .child(apple_switch(
                            "sw-gem-fb-local",
                            self.config.gemini_fallback_to_local,
                            cx.listener(|this, _, _, cx| {
                                this.mutate_config(
                                    |c| c.gemini_fallback_to_local = !c.gemini_fallback_to_local,
                                    None,
                                    cx,
                                );
                            }),
                        )),
                ))
                .child(
                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .gap(px(10.0))
                        .child(primary_button(
                            "btn-save-gem-stt",
                            "保存配置",
                            false,
                            cx.listener(|this, _, window, cx| {
                                this.save_gemini_stt_fields(true, Some(window), cx)
                            }),
                        ))
                        .child(secondary_button(
                            "btn-test-gem-stt",
                            if self.testing_gemini_stt {
                                "正在测速……"
                            } else {
                                "测速与连通测试"
                            },
                            self.testing_gemini_stt,
                            cx.listener(|this, _, window, cx| {
                                this.trigger_test_gemini_stt(window, cx)
                            }),
                        )),
                );

            if let Some(res) = &self.gemini_stt_test_result {
                let (bg, fg, title) = if res.ok {
                    (
                        STATUS_GREEN_SOFT,
                        STATUS_GREEN,
                        format!("音频接口连通成功（{} ms）", res.elapsed_ms),
                    )
                } else {
                    (
                        STATUS_RED_SOFT,
                        STATUS_RED,
                        format!("连通失败（{} ms）：{}", res.elapsed_ms, res.error),
                    )
                };
                let mut banner = div()
                    .w_full()
                    .min_w_0()
                    .p(px(11.0))
                    .rounded(px(9.0))
                    .bg(rgb(bg))
                    .flex()
                    .flex_col()
                    .gap(px(4.0))
                    .child(
                        div()
                            .text_size(px(12.5))
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(rgb(fg))
                            .child(SharedString::from(title)),
                    );
                if !res.sample_output.is_empty() {
                    banner = banner.child(
                        div()
                            .text_size(px(12.0))
                            .text_color(rgb(TEXT_PRIMARY))
                            .child(SharedString::from(res.sample_output.clone())),
                    );
                }
                stt_card = stt_card.child(banner);
            }
        } else {
            // 本地千问 Qwen3-ASR 0.6B 状态与控制
            stt_card = stt_card.child(hairline()).child(
                div()
                    .w_full()
                    .min_w_0()
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .gap(px(12.0))
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .flex()
                            .flex_col()
                            .gap(px(4.0))
                            .child(
                                div()
                                    .flex()
                                    .flex_row()
                                    .items_center()
                                    .gap(px(8.0))
                                    .child(
                                        div()
                                            .text_size(px(13.5))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(rgb(TEXT_PRIMARY))
                                            .child("千问Qwen3-ASR 0.6B"),
                                    )
                                    .child(
                                        div().flex_shrink_0().child(badge(
                                            stt_badge_label,
                                            stt_bg,
                                            stt_fg,
                                        )),
                                    ),
                            )
                            .child(
                                div()
                                    .w_full()
                                    .min_w_0()
                                    .text_size(px(12.0))
                                    .text_color(rgb(TEXT_SECONDARY))
                                    .child(SharedString::from(
                                        if self.stt_status.model_dir.is_empty() {
                                            "纯本地离线识别，中英混说与标点表现优异".to_string()
                                        } else {
                                            format!("模型路径：{}", self.stt_status.model_dir)
                                        },
                                    )),
                            ),
                    )
                    .child(
                        div()
                            .flex_shrink_0()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap(px(8.0))
                            .when(!self.stt_status.model_ready, |d| {
                                d.child(primary_button(
                                    "btn-dl-model",
                                    if is_downloading { "下载中……" } else { "下载模型" },
                                    is_downloading,
                                    cx.listener(|this, _, _, cx| {
                                        if let Err(e) = this.pipeline.start_model_download() {
                                            this.set_toast(e, true, cx);
                                            cx.notify();
                                        }
                                    }),
                                ))
                            })
                            .child(secondary_button(
                                "btn-reload-stt",
                                "重新加载",
                                false,
                                cx.listener(|this, _, _, cx| {
                                    this.pipeline.spawn_force_reload_stt();
                                    this.set_toast("正在后台卸载并重新加载千问本地模型……", false, cx);
                                    cx.notify();
                                }),
                            )),
                    ),
            );

            if !self.stt_status.last_error.is_empty() {
                stt_card = stt_card.child(
                    div()
                        .w_full()
                        .min_w_0()
                        .p(px(10.0))
                        .rounded(px(9.0))
                        .bg(rgb(STATUS_RED_SOFT))
                        .text_size(px(12.0))
                        .text_color(rgb(STATUS_RED))
                        .child(SharedString::from(format!(
                            "加载提示：{}",
                            self.stt_status.last_error
                        ))),
                );
            }
        }

        if let Some(prog) = &self.download_progress {
            let pct = prog.percent.clamp(0.0, 100.0);
            stt_card = stt_card.child(
                div()
                    .w_full()
                    .min_w_0()
                    .p(px(10.0))
                    .rounded(px(9.0))
                    .bg(rgb(BG_SUBTLE))
                    .flex()
                    .flex_col()
                    .gap(px(6.0))
                    .child(
                        div()
                            .w_full()
                            .min_w_0()
                            .flex()
                            .flex_row()
                            .items_center()
                            .justify_between()
                            .gap(px(8.0))
                            .text_size(px(12.0))
                            .text_color(rgb(TEXT_SECONDARY))
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .overflow_hidden()
                                    .whitespace_nowrap()
                                    .child(SharedString::from(prog.message.clone())),
                            )
                            .child(
                                div()
                                    .flex_shrink_0()
                                    .child(SharedString::from(format!("{:.0}%", pct))),
                            ),
                    )
                    .child(
                        div()
                            .w_full()
                            .h(px(6.0))
                            .rounded(px(999.0))
                            .bg(rgb(BORDER_LINE))
                            .overflow_hidden()
                            .child(
                                div()
                                    .h_full()
                                    .w(gpui::relative(pct / 100.0))
                                    .bg(rgb(if prog.phase == "error" {
                                        STATUS_RED
                                    } else {
                                        ACCENT_BLUE
                                    })),
                            ),
                    ),
            );
        }

        // 卡片 2：日常场景大模型润色（仅本地千问模式独立配置；Gemini 模式已将日常润色融进同一次音频请求）
        let llm_card_opt = if !is_gemini {
            let out_mode = self.config.output_mode.clone();
            let cur_provider = self.config.llm_provider.clone();
            let hide_base_url = matches!(cur_provider.as_str(), "gemini" | "anthropic");
            let is_local = Self::is_local_provider(&cur_provider);

            let mut provider_chips = div().flex().flex_row().flex_wrap().gap(px(8.0));
            for &(val, label) in PROVIDER_PRESETS {
                let selected = cur_provider == val;
                let pv = val.to_string();
                provider_chips = provider_chips.child(option_chip(
                    SharedString::from(format!("prov-{}", val)),
                    label,
                    selected,
                    cx.listener(move |this, _, window, cx| {
                        this.switch_provider(&pv, window, cx);
                    }),
                ));
            }

            let mut llm_card = card()
                .child(card_header(
                    "日常场景大模型润色",
                    Some("日常应用由大模型顺句润色与修正错字；AI环境默认完整保留原话"),
                ))
                .child(setting_row(
                    "日常输出模式",
                    "未配置API Key或离线时自动保留原话",
                    segmented_group()
                        .child(segmented_option(
                            "om-polish",
                            "大模型润色",
                            out_mode == "polish",
                            cx.listener(|this, _, _, cx| {
                                this.mutate_config(|c| c.output_mode = "polish".into(), None, cx);
                            }),
                        ))
                        .child(segmented_option(
                            "om-light",
                            "轻度纠错",
                            out_mode == "light_fix",
                            cx.listener(|this, _, _, cx| {
                                this.mutate_config(
                                    |c| c.output_mode = "light_fix".into(),
                                    None,
                                    cx,
                                );
                            }),
                        ))
                        .child(segmented_option(
                            "om-verbatim",
                            "纯原话",
                            out_mode == "verbatim",
                            cx.listener(|this, _, window, cx| {
                                // 切换到纯原话隐藏大模型配置输入框（槽位 1～3），主动清零焦点防误判
                                this.clear_hidden_input_slots(&[1, 2, 3], window);
                                this.mutate_config(|c| c.output_mode = "verbatim".into(), None, cx);
                            }),
                        )),
                ));

            if out_mode != "verbatim" {
                let llm_gem_hint = if cur_provider == "gemini" {
                    let draft = self.llm_api_key_input.read(cx).value().trim().to_string();
                    Some(Self::gemini_key_status_info(&draft))
                } else {
                    None
                };

                llm_card = llm_card
                    .child(hairline())
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(8.0))
                            .child(
                                div()
                                    .text_size(px(13.0))
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(rgb(TEXT_PRIMARY))
                                    .child("模型服务商"),
                            )
                            .child(provider_chips),
                    )
                    .when(!hide_base_url, |c| {
                        c.child(
                            div()
                                .flex()
                                .flex_col()
                                .gap(px(6.0))
                                .child(
                                    div()
                                        .text_size(px(12.5))
                                        .font_weight(FontWeight::MEDIUM)
                                        .text_color(rgb(TEXT_PRIMARY))
                                        .child(if is_local {
                                            "本地服务地址"
                                        } else {
                                            "接口Base URL（兼容/v1、/v3、/v4等路径）"
                                        }),
                                )
                                .child(Input::new(&self.llm_base_url_input)),
                        )
                    })
                    .child(
                        div()
                            .w_full()
                            .min_w_0()
                            .flex()
                            .flex_row()
                            .gap(px(12.0))
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .flex()
                                    .flex_col()
                                    .gap(px(6.0))
                                    .child(
                                        div()
                                            .text_size(px(12.5))
                                            .font_weight(FontWeight::MEDIUM)
                                            .text_color(rgb(TEXT_PRIMARY))
                                            .child("模型名称"),
                                    )
                                    .child(Input::new(&self.llm_model_input)),
                            )
                            .when(!is_local, |r| {
                                r.child(
                                    div()
                                        .flex_1()
                                        .min_w_0()
                                        .flex()
                                        .flex_col()
                                        .gap(px(6.0))
                                        .child(
                                            div()
                                                .text_size(px(12.5))
                                                .font_weight(FontWeight::MEDIUM)
                                                .text_color(rgb(TEXT_PRIMARY))
                                                .child(if cur_provider == "gemini" {
                                                    "API Key（留空自动读环境变量）"
                                                } else {
                                                    "API Key"
                                                }),
                                        )
                                        .child(Input::new(&self.llm_api_key_input).mask_toggle()),
                                )
                            }),
                    )
                    .when_some(llm_gem_hint, |c, (lbl, detail, bg, fg)| {
                        c.child(
                            div()
                                .w_full()
                                .min_w_0()
                                .p(px(9.0))
                                .rounded(px(9.0))
                                .bg(rgb(BG_SUBTLE))
                                .flex()
                                .flex_row()
                                .items_center()
                                .gap(px(8.0))
                                .child(div().flex_shrink_0().child(badge(lbl, bg, fg)))
                                .child(
                                    div()
                                        .flex_1()
                                        .min_w_0()
                                        .text_size(px(11.5))
                                        .text_color(rgb(TEXT_SECONDARY))
                                        .child(detail),
                                ),
                        )
                    })
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap(px(10.0))
                            .child(primary_button(
                                "btn-save-llm",
                                "保存配置",
                                false,
                                cx.listener(|this, _, _, cx| this.save_llm_fields(true, cx)),
                            ))
                            .child(secondary_button(
                                "btn-test-llm",
                                if self.testing_llm { "正在测试……" } else { "测试连接" },
                                self.testing_llm,
                                cx.listener(|this, _, _, cx| this.trigger_test_llm(cx)),
                            )),
                    );

                if let Some(res) = &self.llm_test_result {
                    let (bg, fg, title) = if res.ok {
                        (
                            STATUS_GREEN_SOFT,
                            STATUS_GREEN,
                            format!("连接成功（{} ms）", res.elapsed_ms),
                        )
                    } else {
                        (
                            STATUS_RED_SOFT,
                            STATUS_RED,
                            format!("连接失败（{} ms）：{}", res.elapsed_ms, res.error),
                        )
                    };
                    let mut banner = div()
                        .w_full()
                        .min_w_0()
                        .p(px(11.0))
                        .rounded(px(9.0))
                        .bg(rgb(bg))
                        .flex()
                        .flex_col()
                        .gap(px(4.0))
                        .child(
                            div()
                                .text_size(px(12.5))
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(rgb(fg))
                                .child(SharedString::from(title)),
                        );
                    if !res.sample_output.is_empty() {
                        banner = banner.child(
                            div()
                                .text_size(px(12.0))
                                .text_color(rgb(TEXT_PRIMARY))
                                .child(SharedString::from(format!("润色示例：{}", res.sample_output))),
                        );
                    }
                    llm_card = llm_card.child(banner);
                }
            }
            Some(llm_card)
        } else {
            None
        };

        // 卡片 3：专有热词词库（严格分离 Gemini 与千问，并把千问的内置精选词与自定义添加词分层展示）
        let active_custom_hotwords = if is_gemini {
            &self.config.gemini_hotwords
        } else {
            &self.config.hotwords
        };
        let mut custom_hw_chips = div().flex().flex_row().flex_wrap().gap(px(8.0));
        for (idx, word) in active_custom_hotwords.iter().enumerate() {
            let w_del = word.clone();
            custom_hw_chips = custom_hw_chips.child(
                div()
                    .px(px(10.0))
                    .py(px(5.0))
                    .rounded(px(999.0))
                    .bg(rgb(ACCENT_BLUE_SOFT))
                    .border_1()
                    .border_color(rgb(ACCENT_BLUE_BORDER))
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(6.0))
                    .child(
                        div()
                            .text_size(px(12.5))
                            .text_color(rgb(ACCENT_BLUE))
                            .child(SharedString::from(word.clone())),
                    )
                    .child(
                        div()
                            .id(SharedString::from(format!("hw-del-{}", idx)))
                            .px(px(3.0))
                            .rounded(px(999.0))
                            .cursor_pointer()
                            .text_size(px(12.0))
                            .text_color(rgb(TEXT_MUTED))
                            .hover(|s| s.text_color(rgb(STATUS_RED)))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.remove_hotword(w_del.clone(), cx);
                            }))
                            .child("×"),
                    ),
            );
        }

        let hotword_card = if is_gemini {
            let sub = format!(
                "Gemini原生已能准确识别常见英文与技术词汇，默认零内置热词负担；仅按需添加自造词、项目名或冷僻人名（同时静默生效{}条离线大小写校对规则）",
                builtin_lexicon_count()
            );
            let mut c = card()
                .child(card_header("Gemini专属热词（自定义）", Some(&sub)))
                .child(
                    div()
                        .w_full()
                        .min_w_0()
                        .flex()
                        .flex_row()
                        .items_center()
                        .gap(px(8.0))
                        .child(div().flex_1().min_w_0().child(Input::new(&self.hotword_add_input)))
                        .child(div().flex_shrink_0().child(primary_button(
                            "btn-add-hw",
                            "添加",
                            false,
                            cx.listener(|this, _, window, cx| this.add_hotword_from_input(window, cx)),
                        ))),
                );
            if active_custom_hotwords.is_empty() {
                c = c.child(
                    div()
                        .w_full()
                        .min_w_0()
                        .p(px(10.0))
                        .rounded(px(9.0))
                        .bg(rgb(BG_SUBTLE))
                        .text_size(px(12.0))
                        .text_color(rgb(TEXT_MUTED))
                        .child("当前未添加Gemini专属热词——常规对话与主流技术词直接说话即可，遇到自造词或冷僻名再按需补充。"),
                );
            } else {
                c = c.child(custom_hw_chips);
            }
            c
        } else {
            let sub = format!(
                "内置推荐词与自定义词分开管理，互不混淆（同时静默生效{}条离线大小写校对规则）",
                builtin_lexicon_count()
            );
            let mut builtin_chips = div().flex().flex_row().flex_wrap().gap(px(7.0));
            for &word in QWEN_BUILTIN_HOTWORDS {
                builtin_chips = builtin_chips.child(
                    div()
                        .px(px(9.0))
                        .py(px(4.0))
                        .rounded(px(999.0))
                        .bg(rgb(BG_SUBTLE))
                        .border_1()
                        .border_color(rgb(BORDER_LINE))
                        .text_size(px(12.0))
                        .text_color(rgb(TEXT_SECONDARY))
                        .child(word),
                );
            }

            let mut c = card()
                .child(card_header("千问专有热词", Some(&sub)))
                .child(setting_row(
                    "内置精选技术热词（11条）",
                    "面向本地千问模型预置的常用开发与AI术语，与下方自定义添加词分开管理",
                    apple_switch(
                        "sw-qwen-builtin-hw",
                        self.config.qwen_use_builtin_hotwords,
                        cx.listener(|this, _, _, cx| {
                            this.mutate_config(
                                |c| c.qwen_use_builtin_hotwords = !c.qwen_use_builtin_hotwords,
                                Some("已更新千问内置热词开关并将在后台同步"),
                                cx,
                            );
                        }),
                    ),
                ))
                .when(self.config.qwen_use_builtin_hotwords, |card_el| {
                    card_el.child(builtin_chips)
                })
                .child(hairline())
                .child(
                    div()
                        .text_size(px(13.0))
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(rgb(TEXT_PRIMARY))
                        .child("自定义添加热词"),
                )
                .child(
                    div()
                        .w_full()
                        .min_w_0()
                        .flex()
                        .flex_row()
                        .items_center()
                        .gap(px(8.0))
                        .child(div().flex_1().min_w_0().child(Input::new(&self.hotword_add_input)))
                        .child(div().flex_shrink_0().child(primary_button(
                            "btn-add-hw",
                            "添加",
                            false,
                            cx.listener(|this, _, window, cx| this.add_hotword_from_input(window, cx)),
                        ))),
                );
            if active_custom_hotwords.is_empty() {
                c = c.child(
                    div()
                        .w_full()
                        .min_w_0()
                        .p(px(10.0))
                        .rounded(px(9.0))
                        .bg(rgb(BG_SUBTLE))
                        .text_size(px(12.0))
                        .text_color(rgb(TEXT_MUTED))
                        .child("尚未添加自定义千问热词，可在上方输入项目名、人名或专有术语回车添加。"),
                );
            } else {
                c = c.child(custom_hw_chips);
            }
            c
        };

        let mut page = div()
            .w_full()
            .min_w_0()
            .flex()
            .flex_col()
            .gap(px(16.0))
            .child(stt_card);
        if let Some(llm_card) = llm_card_opt {
            page = page.child(llm_card);
        }
        page.child(hotword_card)
    }

    fn render_tab_advanced(&self, cx: &mut Context<Self>) -> impl IntoElement {
        // 卡片 1：开机自动启动（顶部常驻直达）
        let autostart_card = card().child(setting_row(
            "开机自动启动",
            "登录Windows后静默驻留系统托盘，不弹出主窗口，随时按快捷键即说",
            apple_switch(
                "sw-autostart",
                self.autostart_enabled,
                cx.listener(|this, _, _, cx| this.toggle_autostart(cx)),
            ),
        ));

        // 卡片 2：AI 环境清单与录音细节
        let mut agent_card = card().child(
            div()
                .id("adv-toggle-agent")
                .w_full()
                .min_w_0()
                .cursor_pointer()
                .flex()
                .flex_row()
                .items_center()
                .justify_between()
                .gap(px(12.0))
                .on_click(cx.listener(|this, _, window, cx| {
                    this.advanced_agent_open = !this.advanced_agent_open;
                    if !this.advanced_agent_open {
                        // 折叠清单面板隐藏槽位 5 与 6 输入框，主动清零对应焦点槽位
                        this.clear_hidden_input_slots(&[5, 6], window);
                    }
                    cx.notify();
                }))
                .child(div().flex_1().min_w_0().child(card_header(
                    "AI环境清单与录音细节",
                    Some("自定义触发原话直通的桌面应用与浏览器AI标题关键词"),
                )))
                .child(
                    div()
                        .flex_shrink_0()
                        .text_size(px(12.0))
                        .text_color(rgb(ACCENT_BLUE))
                        .child(if self.advanced_agent_open { "收起" } else { "展开" }),
                ),
        );

        if self.advanced_agent_open {
            agent_card = agent_card
                .child(hairline())
                .child(
                    div()
                        .w_full()
                        .min_w_0()
                        .flex()
                        .flex_row()
                        .gap(px(12.0))
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .flex()
                                .flex_col()
                                .gap(px(6.0))
                                .child(
                                    div()
                                        .text_size(px(12.5))
                                        .font_weight(FontWeight::MEDIUM)
                                        .text_color(rgb(TEXT_PRIMARY))
                                        .child("AI桌面应用进程名（每行一个）"),
                                )
                                .child(Input::new(&self.agent_apps_input).h(px(120.0))),
                        )
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .flex()
                                .flex_col()
                                .gap(px(6.0))
                                .child(
                                    div()
                                        .text_size(px(12.5))
                                        .font_weight(FontWeight::MEDIUM)
                                        .text_color(rgb(TEXT_PRIMARY))
                                        .child("浏览器AI标签关键词（每行一个）"),
                                )
                                .child(Input::new(&self.agent_keywords_input).h(px(120.0))),
                        ),
                )
                .child(
                    div().child(primary_button(
                        "btn-save-agents",
                        "保存AI清单",
                        false,
                        cx.listener(|this, _, _, cx| this.save_agent_lists(cx)),
                    )),
                )
                .child(hairline())
                .child(setting_row(
                    "本地克制数字与单位规整",
                    "将“一点五GB”“二百四十赫兹”“八点二十五分”等明确数值、科技单位与精确时刻规整为“1.5 GB”“240 Hz”“8:25”，保留自然中文表达（日常与AI环境均生效）",
                    apple_switch(
                        "sw-num-norm",
                        self.config.enable_local_number_norm,
                        cx.listener(|this, _, _, cx| {
                            this.mutate_config(
                                |c| c.enable_local_number_norm = !c.enable_local_number_norm,
                                None,
                                cx,
                            );
                        }),
                    ),
                ))
                .child(hairline())
                .child(setting_row(
                    "常驻保持麦克风待命",
                    "开启后持续保持麦克风待命，可进一步缩短起音延迟",
                    apple_switch(
                        "sw-keep-warm",
                        self.config.keep_mic_warm,
                        cx.listener(|this, _, _, cx| {
                            this.mutate_config(
                                |c| c.keep_mic_warm = !c.keep_mic_warm,
                                None,
                                cx,
                            );
                        }),
                    ),
                ));
        }

        // 卡片 3：润色情景模板与安全护栏
        let mut prompt_card = card().child(
            div()
                .id("adv-toggle-prompt")
                .w_full()
                .min_w_0()
                .cursor_pointer()
                .flex()
                .flex_row()
                .items_center()
                .justify_between()
                .gap(px(12.0))
                .on_click(cx.listener(|this, _, window, cx| {
                    this.advanced_prompt_open = !this.advanced_prompt_open;
                    if !this.advanced_prompt_open {
                        // 折叠提示词面板隐藏槽位 7 输入框，主动清零对应焦点槽位
                        this.clear_hidden_input_slots(&[7], window);
                    }
                    cx.notify();
                }))
                .child(div().flex_1().min_w_0().child(card_header(
                    "润色情景模板与安全护栏",
                    Some("调节防截断护栏、离线回退策略以及各日常场景的大模型提示词"),
                )))
                .child(
                    div()
                        .flex_shrink_0()
                        .text_size(px(12.0))
                        .text_color(rgb(ACCENT_BLUE))
                        .child(if self.advanced_prompt_open { "收起" } else { "展开" }),
                ),
        );

        if self.advanced_prompt_open {
            let fallback_mode = self.config.offline_fallback_mode.clone();
            let mut prof_chips = div().flex().flex_row().flex_wrap().gap(px(8.0));
            for p in &self.config.profiles {
                let selected = self.selected_profile_id == p.id;
                let pid = p.id.clone();
                prof_chips = prof_chips.child(option_chip(
                    SharedString::from(format!("prof-{}", p.id)),
                    p.name.clone(),
                    selected,
                    cx.listener(move |this, _, window, cx| {
                        this.select_profile_for_edit(pid.clone(), window, cx);
                    }),
                ));
            }

            prompt_card = prompt_card
                .child(hairline())
                .child(setting_row(
                    "输出安全护栏",
                    "拦截模型异常截断、过度扩写或把口述当提问作答的结果并自动回退原话",
                    apple_switch(
                        "sw-guard",
                        self.config.enable_output_guard,
                        cx.listener(|this, _, _, cx| {
                            this.mutate_config(
                                |c| c.enable_output_guard = !c.enable_output_guard,
                                None,
                                cx,
                            );
                        }),
                    ),
                ))
                .child(hairline())
                .child(setting_row(
                    "严禁过度书面语改写",
                    "附加反驯化约束，保持原本语气、人称与信息密度",
                    apple_switch(
                        "sw-antidom",
                        self.config.anti_domestication_strict,
                        cx.listener(|this, _, _, cx| {
                            this.mutate_config(
                                |c| c.anti_domestication_strict = !c.anti_domestication_strict,
                                None,
                                cx,
                            );
                        }),
                    ),
                ))
                .child(hairline())
                .child(setting_row(
                    "按前台应用自动切换情景",
                    "聊天、邮件与技术写作自动匹配对应提示词模板",
                    apple_switch(
                        "sw-autoswitch",
                        self.config.auto_switch_profile,
                        cx.listener(|this, _, _, cx| {
                            this.mutate_config(
                                |c| c.auto_switch_profile = !c.auto_switch_profile,
                                None,
                                cx,
                            );
                        }),
                    ),
                ))
                .child(hairline())
                .child(setting_row(
                    "云端离线回退策略",
                    "云端接口不可用或未填密钥时的兜底方式",
                    segmented_group()
                        .child(segmented_option(
                            "fb-raw",
                            "直接保留原话",
                            fallback_mode != "local_llm_then_raw",
                            cx.listener(|this, _, _, cx| {
                                this.mutate_config(
                                    |c| c.offline_fallback_mode = "raw_only".into(),
                                    None,
                                    cx,
                                );
                            }),
                        ))
                        .child(segmented_option(
                            "fb-local",
                            "尝试本地Ollama",
                            fallback_mode == "local_llm_then_raw",
                            cx.listener(|this, _, _, cx| {
                                this.mutate_config(
                                    |c| c.offline_fallback_mode = "local_llm_then_raw".into(),
                                    None,
                                    cx,
                                );
                            }),
                        )),
                ))
                .child(hairline())
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(8.0))
                        .child(
                            div()
                                .text_size(px(13.0))
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(rgb(TEXT_PRIMARY))
                                .child("编辑情景提示词模板"),
                        )
                        .child(prof_chips)
                        .child(Input::new(&self.profile_prompt_input).h(px(110.0)))
                        .child(div().child(primary_button(
                            "btn-save-prof",
                            "保存当前模板",
                            false,
                            cx.listener(|this, _, _, cx| this.save_selected_profile_prompt(cx)),
                        ))),
                );
        }

        // 卡片 4：关于与状态
        let cfg_path = get_config_path().to_string_lossy().to_string();
        let about_card = card()
            .child(card_header("关于流语", None))
            .child(
                div()
                    .w_full()
                    .min_w_0()
                    .flex()
                    .flex_col()
                    .gap(px(5.0))
                    .text_size(px(12.5))
                    .text_color(rgb(TEXT_SECONDARY))
                    .child(concat!("版本：流语", env!("CARGO_PKG_VERSION")))
                    .child("运行方式：纯Rust原生桌面端，支持Gemini原生音频与本地离线千问双引擎")
                    .child(SharedString::from(format!("配置文件：{}", cfg_path))),
            );

        div()
            .w_full()
            .min_w_0()
            .flex()
            .flex_col()
            .gap(px(16.0))
            .child(autostart_card)
            .child(agent_card)
            .child(prompt_card)
            .child(about_card)
    }
}

impl Render for MainWindowView {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let page_title = match self.active_tab {
            NavTab::Dictation => "听写",
            NavTab::InputHotkeys => "输入与快捷键",
            NavTab::ModelLexicon => "模型与词库",
            NavTab::Advanced => "高级设置",
        };

        let content = match self.active_tab {
            NavTab::Dictation => self.render_tab_dictation(cx).into_any_element(),
            NavTab::InputHotkeys => self.render_tab_input_hotkeys(cx).into_any_element(),
            NavTab::ModelLexicon => self.render_tab_model_lexicon(cx).into_any_element(),
            NavTab::Advanced => self.render_tab_advanced(cx).into_any_element(),
        };

        // 导航页面切换三次缓出轻滑曲线
        let t = self.page_enter.clamp(0.0, 1.0);
        let ease = 1.0 - (1.0 - t).powi(3);
        let page_top_offset = (1.0 - ease) * 8.0;

        let mut right_content = div()
            .id("main-scroll-content")
            .w_full()
            .min_w_0()
            .overflow_x_hidden()
            .p(px(24.0))
            .flex()
            .flex_col()
            .gap(px(16.0))
            .on_scroll_wheel(cx.listener(|this, ev: &ScrollWheelEvent, window, cx| {
                this.handle_smooth_wheel(ev, window, cx);
            }))
            .child(
                div()
                    .w_full()
                    .min_w_0()
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .gap(px(12.0))
                    .child(
                        div()
                            .flex_shrink_0()
                            .text_size(px(20.0))
                            .font_weight(FontWeight::BOLD)
                            .text_color(rgb(TEXT_PRIMARY))
                            .child(page_title),
                    )
                    .when(!self.toast_text.is_empty() && self.toast_opacity > 0.01, |row| {
                        let (bg, fg) = if self.toast_is_error {
                            (STATUS_RED_SOFT, STATUS_RED)
                        } else {
                            (STATUS_GREEN_SOFT, STATUS_GREEN)
                        };
                        let ta = self.toast_opacity.clamp(0.0, 1.0);
                        row.child(
                            div()
                                .min_w_0()
                                .max_w(px(460.0))
                                .overflow_hidden()
                                .whitespace_nowrap()
                                .px(px(10.0))
                                .py(px(4.5))
                                .rounded(px(999.0))
                                .bg(Hsla::from(rgb(bg)).opacity(ta))
                                .text_color(Hsla::from(rgb(fg)).opacity(ta))
                                .text_size(px(12.0))
                                .font_weight(FontWeight::MEDIUM)
                                .child(SharedString::from(self.toast_text.clone())),
                        )
                    }),
            )
            .child(
                div()
                    .w_full()
                    .min_w_0()
                    .pt(px(page_top_offset))
                    .opacity(0.35 + 0.65 * ease)
                    .child(content),
            );

        // 底部留出舒展呼吸空间
        right_content = right_content.child(div().h(px(12.0)).flex_shrink_0());

        let right_pane = div()
            .relative()
            .flex_1()
            .min_w_0()
            .h_full()
            .overflow_hidden()
            .bg(rgb(BG_CANVAS))
            .child(
                div()
                    .id("main-scroll")
                    .size_full()
                    .min_w_0()
                    .overflow_x_hidden()
                    .overflow_y_scroll()
                    .track_scroll(&self.scroll_handle)
                    .child(right_content),
            )
            .vertical_scrollbar(&self.scroll_handle);

        div()
            .size_full()
            .bg(rgb(BG_CANVAS))
            .text_color(rgb(TEXT_PRIMARY))
            .font_family(FONT_UI)
            .flex()
            .flex_row()
            .child(self.render_sidebar(cx))
            .child(right_pane)
    }
}
