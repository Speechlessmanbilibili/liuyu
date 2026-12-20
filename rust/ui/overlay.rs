//! 极简纯净大声纹波浪顶部悬浮条（GPUI DirectComposition 直出）。
//!
//! 视觉与性能设计：
//! 1. 零文字噪音：不显示预览文本、不显示模式标签、不显示结束提示，仅呈现一颗精致陶瓷白胶囊与 13 根饱满对称的大号动态音量波浪；
//! 2. 真实音量紧跟响应：13 根圆润声纹柱实时跟随 9 频段人声与音量能量大幅起伏（6 px ～ 34 px），静默轻呼吸、开口即跃动；
//! 3. 全生命周期原生硬件 VSync 满刷新率 GPU 物理动效：二阶弹簧丝滑滑落入场、整理识别中无缝化作柔和流动行波、
//!    结束时约 130 ms 轻柔淡出上收，并确认全透明帧渲染覆过 36 ms（兼容 60～360 Hz 任意刷新率，含锁屏兜底）后彻底隐藏停表，零残影、零硬直！

use std::time::{Duration, Instant};

use gpui::{
    div, px, rgb, rgba, BoxShadow, Context, Hsla, IntoElement, ParentElement, Render, Rgba, Styled,
    Task, Window,
};

use crate::audio::AudioLevel;
use crate::pipeline::{OverlaySnapshot, PipelinePhase};
use crate::ui::extract_hwnd;
use crate::ui::theme::{ACCENT_BLUE, BORDER_LINE};
use crate::windows_app::{apply_overlay_hwnd_style, position_overlay_hwnd, set_overlay_visible};

/// 极简声纹胶囊画布逻辑尺寸（胶囊本体约 159×50，四周留足柔和双层阴影与进退场滑移空间）
pub const OVERLAY_LOGICAL_WIDTH: f32 = 244.0;
pub const OVERLAY_LOGICAL_HEIGHT: f32 = 90.0;

const WAVE_BAR_COUNT: usize = 13;
/// 13 根波浪柱对称包络权重：中央最高最饱满，向两侧自然舒展收束
const WAVE_SYMMETRY: [f32; WAVE_BAR_COUNT] = [
    0.34, 0.48, 0.64, 0.78, 0.90, 0.97, 1.00, 0.97, 0.90, 0.78, 0.64, 0.48, 0.34,
];
/// 13 根柱体与 9 频段人声能量的对称交错映射，让波形呈自然灵动起伏而非整齐划一
const WAVE_BAND_MAP: [usize; WAVE_BAR_COUNT] = [0, 1, 3, 5, 2, 4, 3, 6, 4, 7, 5, 8, 2];

/// 必须在释放 GPUI AppCell 借用后执行的轻量 Win32 悬浮窗指令
#[derive(Clone, Debug)]
pub enum OverlayWinCmd {
    ShowAndPosition { hwnd: isize, position: String },
    HideNow { hwnd: isize },
}

impl OverlayWinCmd {
    pub fn execute(self) {
        match self {
            OverlayWinCmd::ShowAndPosition { hwnd, position } => {
                apply_overlay_hwnd_style(hwnd);
                position_overlay_hwnd(
                    hwnd,
                    &position,
                    OVERLAY_LOGICAL_WIDTH,
                    OVERLAY_LOGICAL_HEIGHT,
                );
                set_overlay_visible(hwnd, true);
            }
            OverlayWinCmd::HideNow { hwnd } => {
                set_overlay_visible(hwnd, false);
            }
        }
    }
}

/// 在两个 24-bit RGB 颜色间平滑插值（录音柔石板蓝与识别整理雾浅蓝）
fn lerp_rgb(c0: u32, c1: u32, t: f32) -> Rgba {
    let k = t.clamp(0.0, 1.0);
    let r0 = ((c0 >> 16) & 0xFF) as f32 / 255.0;
    let g0 = ((c0 >> 8) & 0xFF) as f32 / 255.0;
    let b0 = (c0 & 0xFF) as f32 / 255.0;
    let r1 = ((c1 >> 16) & 0xFF) as f32 / 255.0;
    let g1 = ((c1 >> 8) & 0xFF) as f32 / 255.0;
    let b1 = (c1 & 0xFF) as f32 / 255.0;
    Rgba {
        r: r0 + (r1 - r0) * k,
        g: g0 + (g1 - g0) * k,
        b: b0 + (b1 - b0) * k,
        a: 1.0,
    }
}

pub struct OverlayView {
    hwnd: isize,
    snapshot: OverlaySnapshot,
    last_active_position: String,
    window_visible: bool,
    /// 退场归零后确认全透明清屏帧已渲染并覆过 36 ms（兼容 60～360 Hz 任意高刷屏）再隐藏
    pending_hide_active: bool,
    pending_hide_elapsed: f32,
    cleared_frame_rendered: bool,
    /// 进退场弹簧进度：0.0 = 收起隐藏，1.0 = 完全就位
    presence: f32,
    presence_vel: f32,
    target_presence: f32,
    /// 录音态（0.0）与识别整理态（1.0）平滑过渡因子
    proc_blend: f32,
    target_bars: [f32; WAVE_BAR_COUNT],
    bar_heights: [f32; WAVE_BAR_COUNT],
    bar_velocities: [f32; WAVE_BAR_COUNT],
    wave_tick: f32,
    /// 原生 VSync 逐帧驱动控制态与锁屏单次兜底任务（不限帧率，待机自动停表零 CPU 占用）
    anim_running: bool,
    frame_scheduled: bool,
    anim_gen: u64,
    hide_fallback_gen: u64,
    anim_last_frame: Option<Instant>,
    hide_fallback_task: Option<Task<()>>,
}

impl OverlayView {
    pub fn new(initial: OverlaySnapshot, window: &mut Window, _cx: &mut Context<Self>) -> Self {
        let hwnd = extract_hwnd(window);
        Self {
            hwnd,
            last_active_position: initial.overlay_position.clone(),
            snapshot: initial,
            window_visible: false,
            pending_hide_active: false,
            pending_hide_elapsed: 0.0,
            cleared_frame_rendered: false,
            presence: 0.0,
            presence_vel: 0.0,
            target_presence: 0.0,
            proc_blend: 0.0,
            target_bars: [0.0; WAVE_BAR_COUNT],
            bar_heights: [0.14; WAVE_BAR_COUNT],
            bar_velocities: [0.0; WAVE_BAR_COUNT],
            wave_tick: 0.0,
            anim_running: false,
            frame_scheduled: false,
            anim_gen: 0,
            hide_fallback_gen: 0,
            anim_last_frame: None,
            hide_fallback_task: None,
        }
    }

    pub fn hwnd(&self) -> isize {
        self.hwnd
    }

    /// 更新浮条状态并返回待执行的 Win32 指令（由调用方在释放 GPUI AppCell 借用后立即执行）
    pub fn apply_snapshot(
        &mut self,
        next: OverlaySnapshot,
        cx: &mut Context<Self>,
    ) -> Option<OverlayWinCmd> {
        let prev_phase = self.snapshot.phase;
        let was_visible_target = self.target_presence > 0.5;
        let pos_changed = self.snapshot.overlay_position != next.overlay_position;
        self.snapshot = next;

        if prev_phase != self.snapshot.phase {
            // 阶段切换（含 Processing 直接切入新一轮 Recording 快速连说）立即清零残留声纹目标，避免首帧错跳
            self.target_bars = [0.0; WAVE_BAR_COUNT];
        }

        let want_show = self.snapshot.show_overlay && self.snapshot.phase != PipelinePhase::Idle;
        let mut cmd = None;

        if want_show {
            self.last_active_position = self.snapshot.overlay_position.clone();
            self.target_presence = 1.0;
            self.pending_hide_active = false;
            self.pending_hide_elapsed = 0.0;
            self.cleared_frame_rendered = false;
            self.hide_fallback_gen = self.hide_fallback_gen.wrapping_add(1);
            self.hide_fallback_task = None;

            // 从隐藏态或归零清屏态全新弹入时按新阶段初始化颜色状态（退场中途被打断则平滑过渡）
            if !self.window_visible || self.presence <= 0.005 {
                self.proc_blend = if self.snapshot.phase == PipelinePhase::Processing {
                    1.0
                } else {
                    0.0
                };
            }

            if !self.window_visible || !was_visible_target || pos_changed {
                self.window_visible = true;
                cmd = Some(OverlayWinCmd::ShowAndPosition {
                    hwnd: self.hwnd,
                    position: self.snapshot.overlay_position.clone(),
                });
            }
            if !self.anim_running {
                self.anim_running = true;
                self.anim_last_frame = Some(Instant::now());
            }
        } else {
            self.target_presence = 0.0;
            self.target_bars = [0.0; WAVE_BAR_COUNT];
            if !self.snapshot.show_overlay {
                // 手动关掉悬浮条开关：立即复位并隐藏
                self.anim_gen = self.anim_gen.wrapping_add(1);
                self.hide_fallback_gen = self.hide_fallback_gen.wrapping_add(1);
                self.anim_running = false;
                self.frame_scheduled = false;
                self.anim_last_frame = None;
                self.hide_fallback_task = None;
                self.presence = 0.0;
                self.presence_vel = 0.0;
                self.pending_hide_active = false;
                self.pending_hide_elapsed = 0.0;
                self.cleared_frame_rendered = false;
                self.proc_blend = 0.0;
                self.wave_tick = 0.0;
                self.bar_heights = [0.14; WAVE_BAR_COUNT];
                self.bar_velocities = [0.0; WAVE_BAR_COUNT];
                if self.window_visible {
                    self.window_visible = false;
                    cmd = Some(OverlayWinCmd::HideNow { hwnd: self.hwnd });
                }
            } else if self.window_visible {
                // 正常结束：走约 130 ms 轻柔淡出上收动画，清屏确认后彻底隐藏停表，并挂锁屏单次兜底防空挂
                if !self.anim_running {
                    self.anim_running = true;
                    self.anim_last_frame = Some(Instant::now());
                }
                self.arm_hide_fallback(cx);
            }
        }

        cx.notify();
        cmd
    }

    /// 接收实时麦克风 9 频段与 RMS 音量能量，映射到 13 根饱满对称的大波浪目标高度
    pub fn push_audio_level(&mut self, level: AudioLevel) {
        if self.snapshot.phase != PipelinePhase::Recording {
            return;
        }
        let rms = level.rms.clamp(0.0, 1.0);
        for i in 0..WAVE_BAR_COUNT {
            let band = level.bands[WAVE_BAND_MAP[i]].clamp(0.0, 1.0);
            // 结合全局响度（让说话强弱直观体现）与各自频段细节（让波浪富有流动性）
            let combined = (rms * 0.62 + band * 0.58) * WAVE_SYMMETRY[i];
            self.target_bars[i] = combined.clamp(0.08, 1.0);
        }
    }

    /// 锁屏等 WM_PAINT 暂歇场景的单次退场兜底（使用独立世代号，不打断正在运行的 VSync 淡出帧链）
    fn arm_hide_fallback(&mut self, cx: &mut Context<Self>) {
        self.hide_fallback_gen = self.hide_fallback_gen.wrapping_add(1);
        let epoch = self.hide_fallback_gen;
        self.hide_fallback_task = Some(cx.spawn(async move |weak, cx| {
            cx.background_executor()
                .timer(Duration::from_millis(420))
                .await;
            let hide_hwnd = weak
                .update(cx, |view, cx| {
                    if view.hide_fallback_gen != epoch || view.target_presence > 0.5 {
                        return None;
                    }
                    view.finish_and_reset_hidden(cx)
                })
                .ok()
                .flatten();
            if let Some(hwnd) = hide_hwnd {
                set_overlay_visible(hwnd, false);
            }
        }));
    }

    fn finish_and_reset_hidden(&mut self, cx: &mut Context<Self>) -> Option<isize> {
        // 递增双世代号彻底隔离任何滞留的 VSync 回调与兜底定时器，避免锁屏或快速连说复现幽灵帧
        self.anim_gen = self.anim_gen.wrapping_add(1);
        self.hide_fallback_gen = self.hide_fallback_gen.wrapping_add(1);
        self.anim_running = false;
        self.frame_scheduled = false;
        self.anim_last_frame = None;
        self.hide_fallback_task = None;
        self.pending_hide_active = false;
        self.pending_hide_elapsed = 0.0;
        self.cleared_frame_rendered = false;
        self.presence = 0.0;
        self.presence_vel = 0.0;
        self.wave_tick = 0.0;
        self.proc_blend = 0.0;
        self.bar_heights = [0.14; WAVE_BAR_COUNT];
        self.bar_velocities = [0.0; WAVE_BAR_COUNT];
        cx.notify();
        if self.window_visible {
            self.window_visible = false;
            Some(self.hwnd)
        } else {
            None
        }
    }

    fn schedule_vsync_frame(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if !self.anim_running || self.frame_scheduled {
            return;
        }
        self.frame_scheduled = true;
        if self.anim_last_frame.is_none() {
            self.anim_last_frame = Some(Instant::now());
        }
        let epoch = self.anim_gen;
        cx.on_next_frame(window, move |view, window, cx| {
            view.on_vsync_frame(epoch, window, cx);
        });
    }

    fn on_vsync_frame(&mut self, epoch: u64, window: &mut Window, cx: &mut Context<Self>) {
        if epoch != self.anim_gen {
            return;
        }
        self.frame_scheduled = false;
        if !self.anim_running {
            return;
        }

        let now = Instant::now();
        let dt = self
            .anim_last_frame
            .replace(now)
            .map(|prev| now.saturating_duration_since(prev).as_secs_f32())
            .unwrap_or(1.0 / 120.0)
            .clamp(0.0005, 0.04);

        let (keep, hide_hwnd) = self.step_physics(dt, cx);
        if let Some(hwnd) = hide_hwnd {
            // 在释放 GPUI AppCell 借用后执行隐藏前二次核验世代与可见态，杜绝快速连说 FIFO 误杀新浮条
            let hide_epoch = self.anim_gen;
            cx.spawn(async move |weak, cx| {
                let should_hide = weak
                    .read_with(cx, |view, _| {
                        view.anim_gen == hide_epoch
                            && !view.window_visible
                            && view.target_presence <= 0.5
                    })
                    .unwrap_or(false);
                if should_hide {
                    set_overlay_visible(hwnd, false);
                }
            })
            .detach();
        }
        cx.notify();
        if keep && self.anim_running {
            self.schedule_vsync_frame(window, cx);
        }
    }

    fn step_physics(&mut self, dt: f32, cx: &mut Context<Self>) -> (bool, Option<isize>) {
        self.wave_tick += dt * 4.8;

        // 退场清屏确认阶段：至少等待全透明帧实际渲染并覆过 36 ms（兼容 60～360 Hz 任意高刷屏）
        if self.pending_hide_active {
            if self.target_presence > 0.5 {
                self.pending_hide_active = false;
                self.pending_hide_elapsed = 0.0;
                self.cleared_frame_rendered = false;
            } else {
                if self.cleared_frame_rendered {
                    self.pending_hide_elapsed += dt;
                }
                if self.pending_hide_elapsed >= 0.036 {
                    let hide_hwnd = self.finish_and_reset_hidden(cx);
                    return (false, hide_hwnd);
                }
                return (true, None);
            }
        }

        // 1. 胶囊进退场动力学：入场为清脆二阶弹簧，退场为约 130 ms 轻柔淡收
        if self.target_presence > 0.5 {
            let k = 340.0f32;
            let d = 27.0f32;
            let force = (1.0 - self.presence) * k - self.presence_vel * d;
            self.presence_vel += force * dt;
            self.presence = (self.presence + self.presence_vel * dt).clamp(0.0, 1.06);
        } else {
            self.presence_vel = 0.0;
            self.presence = (self.presence - dt * 7.8).max(0.0);
            if self.presence <= 0.005 {
                self.presence = 0.0;
                self.cleared_frame_rendered = false;
                self.pending_hide_active = true;
                self.pending_hide_elapsed = 0.0;
                return (true, None);
            }
        }

        // 2. 录音态（0.0）与识别整理态（1.0）平滑过渡（退场期间冻结色相防闪烁）
        if self.target_presence > 0.5 {
            let target_proc = if self.snapshot.phase == PipelinePhase::Processing {
                1.0f32
            } else {
                0.0f32
            };
            self.proc_blend += (target_proc - self.proc_blend) * (dt * 12.0).min(1.0);
        }

        // 3. 13 根大波浪柱二阶弹簧物理动力学
        let stiffness = 280.0f32;
        let damping = 18.0f32;
        for i in 0..WAVE_BAR_COUNT {
            let sym = WAVE_SYMMETRY[i];
            // 录音静默时的极轻柔水面呼吸微澜
            let quiet_ripple =
                (0.11 + 0.06 * (self.wave_tick * 0.9 + i as f32 * 0.48).sin().abs()) * sym;
            // 按下停止识别时的连绵优雅行波涌动（从左向右流动）
            let proc_wave = (0.20 + 0.56 * (self.wave_tick * 1.45 - i as f32 * 0.45).sin().abs()) * sym;

            let target = if self.target_presence < 0.5 {
                0.08
            } else if self.snapshot.phase == PipelinePhase::Recording {
                self.target_bars[i].max(quiet_ripple)
            } else {
                proc_wave
            };
            let force =
                (target - self.bar_heights[i]) * stiffness - self.bar_velocities[i] * damping;
            self.bar_velocities[i] += force * dt;
            self.bar_heights[i] =
                (self.bar_heights[i] + self.bar_velocities[i] * dt).clamp(0.08, 1.0);
        }

        (true, None)
    }
}

impl Render for OverlayView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        if self.anim_running && !self.frame_scheduled {
            self.schedule_vsync_frame(window, cx);
        }
        if self.presence <= 0.005 || !self.window_visible {
            if self.pending_hide_active {
                self.cleared_frame_rendered = true;
            }
            return div().size_full().bg(rgba(0x00000000));
        }

        let pos = if self.snapshot.phase != PipelinePhase::Idle {
            self.snapshot.overlay_position.as_str()
        } else {
            self.last_active_position.as_str()
        };

        let alpha = self.presence.clamp(0.0, 1.0);
        let is_bottom = pos == "bottom_center";
        let slide_delta = (1.0 - self.presence) * 14.0;
        let top_pad = if is_bottom {
            (12.0 + slide_delta).clamp(4.0, 26.0)
        } else {
            (12.0 - slide_delta).clamp(2.0, 24.0)
        };

        // 13 根饱满大号圆润声纹波浪柱（高度 6 px ～ 34 px，随真实音量大幅丝滑起伏）
        let mut wave_row = div()
            .flex()
            .flex_row()
            .items_center()
            .justify_center()
            .gap(px(4.5))
            .h(px(36.0));

        for (idx, &h) in self.bar_heights.iter().enumerate() {
            let bar_px = 6.0 + h * 28.0;
            // 中央波峰略深更锐利，两侧略柔更通透，营造低饱和克制声纹层次
            let center_tint = 1.0 - ((idx as f32 - 6.0).abs() / 6.0) * 0.28;
            let bar_rgb = lerp_rgb(ACCENT_BLUE, 0x7FA1C3, self.proc_blend * 0.85);
            let bar_color = Hsla::from(bar_rgb).opacity(alpha * (0.76 + 0.24 * center_tint));
            wave_row = wave_row.child(
                div()
                    .w(px(4.5))
                    .h(px(bar_px))
                    .rounded(px(999.0))
                    .bg(bar_color),
            );
        }

        // 纯陶瓷白大胶囊：只承载动态声纹波浪，零多余文字与装饰
        let pill = div()
            .h(px(50.0))
            .px(px(22.0))
            .rounded(px(999.0))
            .bg(Hsla::from(rgb(0xFFFFFF)).opacity(0.97 * alpha))
            .border_1()
            .border_color(Hsla::from(rgb(BORDER_LINE)).opacity(alpha))
            .shadow(vec![
                BoxShadow {
                    color: Hsla::from(rgba(0x00000018)).opacity(alpha),
                    offset: gpui::point(px(0.0), px(6.0)),
                    blur_radius: px(16.0),
                    spread_radius: px(-2.0),
                },
                BoxShadow {
                    color: Hsla::from(rgba(0x0000000D)).opacity(alpha),
                    offset: gpui::point(px(0.0), px(2.0)),
                    blur_radius: px(6.0),
                    spread_radius: px(0.0),
                },
            ])
            .flex()
            .items_center()
            .justify_center()
            .child(wave_row);

        div()
            .size_full()
            .bg(rgba(0x00000000))
            .pt(px(top_pad))
            .flex()
            .items_start()
            .justify_center()
            .child(pill)
    }
}
