//! Windows 全局低级键盘钩子快捷键管理器（纯 Win32 WH_KEYBOARD_LL）。
//!
//! 关键正确性与单键自适应设计：
//! 1. 默认“智能模式（hybrid）”实现一键双用：短按（< 380 ms 松手）自动转入免手按切换态、再按一次立即结束；
//!    长按（>= 380 ms）则自动按长按说话处理、松手瞬间结束；彻底告别多余的独立切换键；
//! 2. 仍保留纯“长按说话（push_to_talk）”与纯“单击切换（toggle）”可选模式；
//! 3. 低级钩子回调仅做微秒级轻量判定并投递到串行工作线程，绝不阻塞 Windows 键盘消息链；
//! 4. 忽略 LLKHF_INJECTED 合成按键；结合 GetAsyncKeyState 清理锁屏残留修饰键；
//!    引入 ptt_suppressed_until_up 与单调世代号 hotkey_session_gen，彻底杜绝自动连发重开与快速连说击穿；
//! 5. 暴露 user_keystroke_seq 供流式增量注入感知人工键盘编辑，防止误删主人刚手打的文字。

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, Sender};
use parking_lot::Mutex;

#[cfg(windows)]
use windows_sys::Win32::Foundation::{LPARAM, LRESULT, WPARAM};
#[cfg(windows)]
use windows_sys::Win32::System::Threading::GetCurrentThreadId;
#[cfg(windows)]
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, VK_CAPITAL, VK_CONTROL, VK_ESCAPE, VK_F1, VK_LCONTROL, VK_LMENU, VK_LSHIFT,
    VK_LWIN, VK_MENU, VK_PAUSE, VK_RCONTROL, VK_RMENU, VK_RSHIFT, VK_RWIN, VK_SCROLL, VK_SHIFT,
    VK_SPACE, VK_TAB,
};
#[cfg(windows)]
use windows_sys::Win32::UI::WindowsAndMessaging::{
    CallNextHookEx, DispatchMessageW, GetMessageW, PeekMessageW, PostThreadMessageW,
    SetWindowsHookExW, TranslateMessage, UnhookWindowsHookEx, HHOOK, KBDLLHOOKSTRUCT, MSG,
    PM_NOREMOVE, WH_KEYBOARD_LL, WM_KEYDOWN, WM_KEYUP, WM_QUIT, WM_SYSKEYDOWN, WM_SYSKEYUP,
};

const LLKHF_INJECTED: u32 = 0x10;
const SINGLE_TAP_MAX_MS: u64 = 650;
/// 智能二合一模式（hybrid）下短按切换与长按说话的分界阈值（毫秒）
const HYBRID_HOLD_THRESHOLD_MS: u64 = 380;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HotkeyEvent {
    StartRecording { is_toggle: bool, hook_gen: u64 },
    /// 智能模式下短按松手后自动升格为免手按切换态（激活最长录音保护）
    PromoteToToggle { hook_gen: u64 },
    StopRecording { hook_gen: u64 },
    CancelRecording { hook_gen: u64 },
    PasteLast,
    PasteLastRaw,
}

#[derive(Clone, Debug)]
pub struct HotkeyConfig {
    pub recording_mode: String, // "hybrid" | "push_to_talk" | "toggle"
    pub push_to_talk_key: String,
    pub paste_last_key: String,
    pub paste_last_raw_key: String,
}

#[derive(Clone, Debug, Default)]
struct KeySpec {
    /// 通用修饰键要求：ctrl / alt / shift / win
    modifiers: Vec<&'static str>,
    /// 主键允许匹配的 VK 列表
    trigger_vks: Vec<u16>,
    /// 主键本身是否为修饰键（用于辨别组合键打字干扰）
    is_modifier_only: bool,
}

impl KeySpec {
    fn is_empty(&self) -> bool {
        self.trigger_vks.is_empty()
    }
}

/// 将用户配置的快捷键字符串解析为 Win32 虚拟键码规格
fn parse_key_spec(spec: &str) -> KeySpec {
    let cleaned = spec.trim().to_ascii_lowercase();
    if cleaned.is_empty() || cleaned == "none" || cleaned == "disabled" {
        return KeySpec::default();
    }

    let parts: Vec<&str> = cleaned
        .split('+')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if parts.is_empty() {
        return KeySpec::default();
    }

    if parts.len() == 1 {
        let token = parts[0];
        let (vks, is_mod) = token_to_vks(token);
        return KeySpec {
            modifiers: Vec::new(),
            trigger_vks: vks,
            is_modifier_only: is_mod,
        };
    }

    let mut modifiers = Vec::new();
    for &p in &parts[..parts.len() - 1] {
        match p {
            "ctrl" | "control" | "lctrl" | "rctrl" => modifiers.push("ctrl"),
            "alt" | "menu" | "lalt" | "ralt" => modifiers.push("alt"),
            "shift" | "lshift" | "rshift" => modifiers.push("shift"),
            "win" | "meta" | "super" | "lwin" | "rwin" => modifiers.push("win"),
            _ => {}
        }
    }
    let last = parts[parts.len() - 1];
    let (vks, is_mod) = token_to_vks(last);
    KeySpec {
        modifiers,
        trigger_vks: vks,
        is_modifier_only: is_mod,
    }
}

fn token_to_vks(token: &str) -> (Vec<u16>, bool) {
    match token {
        "right_shift" | "rshift" => (vec![VK_RSHIFT], true),
        "left_shift" | "lshift" => (vec![VK_LSHIFT], true),
        "shift" => (vec![VK_LSHIFT, VK_RSHIFT, VK_SHIFT], true),
        "right_ctrl" | "rctrl" => (vec![VK_RCONTROL], true),
        "left_ctrl" | "lctrl" => (vec![VK_LCONTROL], true),
        "ctrl" | "control" => (vec![VK_LCONTROL, VK_RCONTROL, VK_CONTROL], true),
        "right_alt" | "ralt" => (vec![VK_RMENU], true),
        "left_alt" | "lalt" => (vec![VK_LMENU], true),
        "alt" | "menu" => (vec![VK_LMENU, VK_RMENU, VK_MENU], true),
        "win" | "meta" => (vec![VK_LWIN, VK_RWIN], true),
        "lwin" => (vec![VK_LWIN], true),
        "rwin" => (vec![VK_RWIN], true),
        "capslock" | "caps_lock" => (vec![VK_CAPITAL], false),
        "space" => (vec![VK_SPACE], false),
        "tab" => (vec![VK_TAB], false),
        "esc" | "escape" => (vec![VK_ESCAPE], false),
        "pause" => (vec![VK_PAUSE], false),
        "scroll_lock" | "scrolllock" => (vec![VK_SCROLL], false),
        t if t.starts_with('f') && t.len() <= 3 => {
            if let Ok(num) = t[1..].parse::<u16>() {
                if (1..=24).contains(&num) {
                    return (vec![VK_F1 + num - 1], false);
                }
            }
            (Vec::new(), false)
        }
        t if t.len() == 1 => {
            let b = t.as_bytes()[0];
            if b.is_ascii_lowercase() {
                (vec![(b - b'a' + b'A') as u16], false)
            } else if b.is_ascii_digit() {
                (vec![b as u16], false)
            } else {
                (Vec::new(), false)
            }
        }
        _ => (Vec::new(), false),
    }
}

/// 将内部快捷键标识转换为界面易读中文标签
pub fn format_hotkey_label(spec: &str) -> String {
    let cleaned = spec.trim();
    if cleaned.is_empty() || cleaned.eq_ignore_ascii_case("none") {
        return "已关闭".to_string();
    }
    let map: HashMap<&str, &str> = [
        ("right_shift", "右Shift"),
        ("left_shift", "左Shift"),
        ("right_ctrl", "右Ctrl"),
        ("left_ctrl", "左Ctrl"),
        ("right_alt", "右Alt"),
        ("left_alt", "左Alt"),
        ("ctrl", "Ctrl"),
        ("alt", "Alt"),
        ("shift", "Shift"),
        ("win", "Win"),
        ("space", "Space"),
        ("capslock", "CapsLock"),
        ("caps_lock", "CapsLock"),
        ("pause", "Pause"),
        ("scroll_lock", "ScrollLock"),
    ]
    .into_iter()
    .collect();

    cleaned
        .split('+')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|part| {
            let lower = part.to_ascii_lowercase();
            if let Some(label) = map.get(lower.as_str()) {
                (*label).to_string()
            } else {
                part.to_ascii_uppercase()
            }
        })
        .collect::<Vec<_>>()
        .join(" + ")
}

#[derive(Clone, Debug)]
struct CompiledHotkeys {
    recording_mode: String,
    primary: KeySpec,
    paste_last: KeySpec,
    paste_last_raw: KeySpec,
}

impl CompiledHotkeys {
    fn from_config(cfg: &HotkeyConfig) -> Self {
        Self {
            recording_mode: cfg.recording_mode.clone(),
            primary: parse_key_spec(&cfg.push_to_talk_key),
            paste_last: parse_key_spec(&cfg.paste_last_key),
            paste_last_raw: parse_key_spec(&cfg.paste_last_raw_key),
        }
    }
}

struct HookState {
    compiled: CompiledHotkeys,
    pressed_vks: HashSet<u16>,
    /// 当前是否处于听写录音状态
    recording_active: bool,
    /// 当前录音是否仍由正在按住的主快捷键触发（hybrid 初始按住期与 push_to_talk 按住期均为 true）
    primary_held_session: bool,
    /// 主键在按住启动时的时间戳（用于 hybrid 模式区分短按切换与长按松手停）
    primary_held_since: Option<Instant>,
    /// 抑制主键的键盘自动连发直到物理松开（用于组合键打字取消、Esc 取消、切换态再按停录与开麦失败防风暴）
    ptt_suppressed_until_up: bool,
    /// 纯 toggle 模式下修饰单键按下时间戳与是否被其他按键打断
    primary_tap_down_at: Option<Instant>,
    primary_tap_dirty: bool,
    /// 纯 toggle 模式下非修饰键按住防连发
    primary_nonmod_held: bool,
    /// 记录最近一次进入或维持主键抑制态的时间，用于锁屏或 UAC 丢失松键事件后的自动自愈
    suppressed_last_down_at: Option<Instant>,
    /// 单调递增的钩子会话世代号，防止上一句的延迟回调击穿快速连说新会话的状态
    hotkey_session_gen: u64,
    last_paste_at: Instant,
    event_tx: Sender<HotkeyEvent>,
}

impl HookState {
    fn new(cfg: HotkeyConfig, event_tx: Sender<HotkeyEvent>) -> Self {
        Self {
            compiled: CompiledHotkeys::from_config(&cfg),
            pressed_vks: HashSet::new(),
            recording_active: false,
            primary_held_session: false,
            primary_held_since: None,
            ptt_suppressed_until_up: false,
            primary_tap_down_at: None,
            primary_tap_dirty: false,
            primary_nonmod_held: false,
            suppressed_last_down_at: None,
            hotkey_session_gen: 0,
            last_paste_at: Instant::now() - Duration::from_secs(1),
            event_tx,
        }
    }

    fn is_vk_physically_down(vk: u16) -> bool {
        #[cfg(windows)]
        unsafe {
            (GetAsyncKeyState(vk as i32) as u16 & 0x8000) != 0
        }
        #[cfg(not(windows))]
        {
            let _ = vk;
            false
        }
    }

    /// 结合物理键态实时校验修饰键匹配并自动清理锁屏等场景残留的卡死修饰键。
    /// 仅检查左右具体键码，严禁加入 VK_SHIFT/VK_CONTROL/VK_MENU 合并码，避免按右 Shift 时自身触发假阳性。
    fn mods_match(&mut self, required: &[&'static str], exclude_vks: &[u16]) -> bool {
        let groups: [(&'static str, &[u16]); 4] = [
            ("ctrl", &[VK_LCONTROL, VK_RCONTROL]),
            ("alt", &[VK_LMENU, VK_RMENU]),
            ("shift", &[VK_LSHIFT, VK_RSHIFT]),
            ("win", &[VK_LWIN, VK_RWIN]),
        ];

        for &(_, vks) in &groups {
            for &vk in vks {
                if self.pressed_vks.contains(&vk) && !Self::is_vk_physically_down(vk) {
                    self.pressed_vks.remove(&vk);
                }
            }
        }

        for &(name, vks) in &groups {
            let group_down = vks
                .iter()
                .filter(|vk| !exclude_vks.contains(vk))
                .any(|&vk| self.pressed_vks.contains(&vk) || Self::is_vk_physically_down(vk));
            let want = required.contains(&name);
            if group_down != want {
                return false;
            }
        }
        true
    }

    /// 判定按下事件是否属于真实人工编辑打字（排除自身听写快捷键连发、Esc 与纯修饰键）
    fn is_user_edit_key_down(&self, vk: u16) -> bool {
        if vk == VK_ESCAPE {
            return false;
        }
        if self.compiled.primary.trigger_vks.contains(&vk) {
            return false;
        }
        !matches!(
            vk,
            VK_LSHIFT
                | VK_RSHIFT
                | VK_SHIFT
                | VK_LCONTROL
                | VK_RCONTROL
                | VK_CONTROL
                | VK_LMENU
                | VK_RMENU
                | VK_MENU
                | VK_LWIN
                | VK_RWIN
        )
    }

    /// 实机钩子自愈：若锁屏或 UAC 安全桌面导致主键 KeyUp 丢失，自动解除残留抑制避免吞掉返回桌面后的首次按键
    fn reconcile_stuck_primary_suppression(&mut self, vk: u16, is_down: bool, now: Instant) {
        if !self.ptt_suppressed_until_up && !self.primary_nonmod_held {
            return;
        }
        let trigger_vks = &self.compiled.primary.trigger_vks;
        if trigger_vks.is_empty() {
            self.ptt_suppressed_until_up = false;
            self.primary_nonmod_held = false;
            self.suppressed_last_down_at = None;
            return;
        }
        let is_primary_vk = trigger_vks.contains(&vk);
        if !is_primary_vk {
            if trigger_vks.iter().all(|&pvk| !Self::is_vk_physically_down(pvk)) {
                self.ptt_suppressed_until_up = false;
                self.primary_nonmod_held = false;
                self.suppressed_last_down_at = None;
            }
        } else if is_down {
            // 距上次被抑制按下超过 1200 ms（高于 Windows 最长首次重复延迟 1000 ms），必为丢失 KeyUp 后的全新按键
            if let Some(last) = self.suppressed_last_down_at {
                if now.saturating_duration_since(last) > Duration::from_millis(1200) {
                    self.ptt_suppressed_until_up = false;
                    self.primary_nonmod_held = false;
                    self.suppressed_last_down_at = None;
                    return;
                }
            }
            self.suppressed_last_down_at = Some(now);
        }
    }

    /// 返回 (是否吞掉该系统按键, 是否属于用户真实人工编辑按键)
    fn handle_key_event(&mut self, vk: u16, is_down: bool) -> (bool, bool) {
        let now = Instant::now();
        self.reconcile_stuck_primary_suppression(vk, is_down, now);
        self.handle_key_event_at(vk, is_down, now)
    }

    /// 带注入时间戳的核心事件状态机（便于确定性单元测试精确覆盖长短按阈值边界）
    fn handle_key_event_at(&mut self, vk: u16, is_down: bool, now: Instant) -> (bool, bool) {
        let is_user_edit = is_down && self.is_user_edit_key_down(vk);
        if is_down {
            self.pressed_vks.insert(vk);
        } else {
            self.pressed_vks.remove(&vk);
        }

        // 1. 录音中按 Esc 立即取消，并抑制当前按住的主键直到松开
        if is_down && vk == VK_ESCAPE && self.recording_active {
            let hgen = self.hotkey_session_gen;
            if self.primary_held_session {
                self.ptt_suppressed_until_up = true;
                self.suppressed_last_down_at = Some(now);
            }
            self.recording_active = false;
            self.primary_held_session = false;
            self.primary_held_since = None;
            self.primary_tap_down_at = None;
            let _ = self
                .event_tx
                .send(HotkeyEvent::CancelRecording { hook_gen: hgen });
            return (true, false);
        }

        // 2. 粘贴上次原话 / 上次结果（优先检查修饰键更多的 paste_last_raw）
        if is_down && now.saturating_duration_since(self.last_paste_at) > Duration::from_millis(260)
        {
            let raw_spec = self.compiled.paste_last_raw.clone();
            if !raw_spec.is_empty()
                && raw_spec.trigger_vks.contains(&vk)
                && self.mods_match(&raw_spec.modifiers, &raw_spec.trigger_vks)
            {
                self.last_paste_at = now;
                let _ = self.event_tx.send(HotkeyEvent::PasteLastRaw);
                return (false, false);
            }

            let last_spec = self.compiled.paste_last.clone();
            if !last_spec.is_empty()
                && last_spec.trigger_vks.contains(&vk)
                && self.mods_match(&last_spec.modifiers, &last_spec.trigger_vks)
            {
                self.last_paste_at = now;
                let _ = self.event_tx.send(HotkeyEvent::PasteLast);
                return (false, false);
            }
        }

        // 3. 主快捷键处理（支持默认 hybrid 智能单键、push_to_talk 长按说话、toggle 单击切换）
        let primary_spec = self.compiled.primary.clone();
        if primary_spec.is_empty() {
            return (false, is_user_edit);
        }

        let is_primary_vk = primary_spec.trigger_vks.contains(&vk);

        // 当按下除主键外的其他键时，识别出主人正在用右 Shift 配合打大写字母或标点，立即静默取消并抑制直到松开
        if is_down && !is_primary_vk {
            if self.primary_tap_down_at.is_some() {
                self.primary_tap_dirty = true;
            }
            if self.primary_held_session && primary_spec.is_modifier_only {
                let hgen = self.hotkey_session_gen;
                self.ptt_suppressed_until_up = true;
                self.suppressed_last_down_at = Some(now);
                self.primary_held_session = false;
                self.primary_held_since = None;
                self.recording_active = false;
                let _ = self
                    .event_tx
                    .send(HotkeyEvent::CancelRecording { hook_gen: hgen });
            }
            return (false, is_user_edit);
        }

        if !is_primary_vk {
            return (false, is_user_edit);
        }

        match self.compiled.recording_mode.as_str() {
            "toggle" => {
                // 纯单击切换模式
                if primary_spec.is_modifier_only && primary_spec.modifiers.is_empty() {
                    if is_down {
                        if self.primary_tap_down_at.is_none()
                            && self.mods_match(&[], &primary_spec.trigger_vks)
                        {
                            self.primary_tap_down_at = Some(now);
                            self.primary_tap_dirty = false;
                        }
                    } else if let Some(down_at) = self.primary_tap_down_at.take() {
                        let clean_tap = !self.primary_tap_dirty
                            && now.saturating_duration_since(down_at)
                                <= Duration::from_millis(SINGLE_TAP_MAX_MS);
                        self.primary_tap_dirty = false;
                        if clean_tap {
                            if self.recording_active {
                                let hgen = self.hotkey_session_gen;
                                self.recording_active = false;
                                self.primary_held_session = false;
                                let _ = self
                                    .event_tx
                                    .send(HotkeyEvent::StopRecording { hook_gen: hgen });
                            } else {
                                self.hotkey_session_gen =
                                    self.hotkey_session_gen.wrapping_add(1).max(1);
                                let hgen = self.hotkey_session_gen;
                                self.recording_active = true;
                                self.primary_held_session = false;
                                let _ = self.event_tx.send(HotkeyEvent::StartRecording {
                                    is_toggle: true,
                                    hook_gen: hgen,
                                });
                            }
                        }
                    }
                } else if is_down {
                    if !self.primary_nonmod_held
                        && self.mods_match(&primary_spec.modifiers, &primary_spec.trigger_vks)
                    {
                        self.primary_nonmod_held = true;
                        self.suppressed_last_down_at = Some(now);
                        if self.recording_active {
                            let hgen = self.hotkey_session_gen;
                            self.recording_active = false;
                            self.primary_held_session = false;
                            let _ = self
                                .event_tx
                                .send(HotkeyEvent::StopRecording { hook_gen: hgen });
                        } else {
                            self.hotkey_session_gen =
                                self.hotkey_session_gen.wrapping_add(1).max(1);
                            let hgen = self.hotkey_session_gen;
                            self.recording_active = true;
                            self.primary_held_session = false;
                            let _ = self.event_tx.send(HotkeyEvent::StartRecording {
                                is_toggle: true,
                                hook_gen: hgen,
                            });
                        }
                    }
                } else {
                    self.primary_nonmod_held = false;
                    self.suppressed_last_down_at = None;
                }
            }
            "push_to_talk" => {
                // 纯长按说话模式
                if is_down {
                    if self.ptt_suppressed_until_up {
                        return (false, false);
                    }
                    if !self.recording_active
                        && self.mods_match(&primary_spec.modifiers, &primary_spec.trigger_vks)
                    {
                        self.hotkey_session_gen = self.hotkey_session_gen.wrapping_add(1).max(1);
                        let hgen = self.hotkey_session_gen;
                        self.recording_active = true;
                        self.primary_held_session = true;
                        self.primary_held_since = Some(now);
                        let _ = self.event_tx.send(HotkeyEvent::StartRecording {
                            is_toggle: false,
                            hook_gen: hgen,
                        });
                    }
                } else {
                    self.ptt_suppressed_until_up = false;
                    self.suppressed_last_down_at = None;
                    self.primary_held_since = None;
                    if self.primary_held_session {
                        let hgen = self.hotkey_session_gen;
                        self.primary_held_session = false;
                        self.recording_active = false;
                        let _ = self
                            .event_tx
                            .send(HotkeyEvent::StopRecording { hook_gen: hgen });
                    }
                }
            }
            _ => {
                // 默认智能模式（hybrid）：按下立即开录；< 380 ms 松手保持录音（切换态，再按即停）；>= 380 ms 松手直接停
                if is_down {
                    if self.ptt_suppressed_until_up {
                        return (false, false);
                    }
                    if !self.recording_active {
                        if self.mods_match(&primary_spec.modifiers, &primary_spec.trigger_vks) {
                            self.hotkey_session_gen =
                                self.hotkey_session_gen.wrapping_add(1).max(1);
                            let hgen = self.hotkey_session_gen;
                            self.recording_active = true;
                            self.primary_held_session = true;
                            self.primary_held_since = Some(now);
                            let _ = self.event_tx.send(HotkeyEvent::StartRecording {
                                is_toggle: false,
                                hook_gen: hgen,
                            });
                        }
                    } else if !self.primary_held_session {
                        // 当前处于短按切换录音态，再次按下主快捷键即刻停止，并置抑制位直到松手防止连发误开下一句
                        if self.mods_match(&primary_spec.modifiers, &primary_spec.trigger_vks) {
                            let hgen = self.hotkey_session_gen;
                            self.recording_active = false;
                            self.ptt_suppressed_until_up = true;
                            self.suppressed_last_down_at = Some(now);
                            let _ = self
                                .event_tx
                                .send(HotkeyEvent::StopRecording { hook_gen: hgen });
                        }
                    }
                } else {
                    self.ptt_suppressed_until_up = false;
                    self.suppressed_last_down_at = None;
                    if self.primary_held_session {
                        let held_ms = self
                            .primary_held_since
                            .take()
                            .map(|t| now.saturating_duration_since(t).as_millis() as u64)
                            .unwrap_or(0);
                        self.primary_held_session = false;
                        let hgen = self.hotkey_session_gen;
                        if held_ms >= HYBRID_HOLD_THRESHOLD_MS {
                            // 长按松手：立刻停止并识别进框
                            self.recording_active = false;
                            let _ = self
                                .event_tx
                                .send(HotkeyEvent::StopRecording { hook_gen: hgen });
                        } else {
                            // 短按松手：保持继续录音，并通知管线启用免手按最长录音保护
                            let _ = self
                                .event_tx
                                .send(HotkeyEvent::PromoteToToggle { hook_gen: hgen });
                        }
                    }
                }
            }
        }

        (false, false)
    }

    fn sync_recording_active_if_gen(&mut self, expected_gen: u64, active: bool) {
        if expected_gen != 0 && self.hotkey_session_gen != expected_gen {
            return;
        }
        self.recording_active = active;
        if !active {
            if self.primary_held_session {
                self.ptt_suppressed_until_up = true;
                self.suppressed_last_down_at = Some(Instant::now());
            }
            self.primary_held_session = false;
            self.primary_held_since = None;
        }
    }
}

/// 全局低级钩子回调槽（WH_KEYBOARD_LL 回调无法带 user_data，通过受保护全局句柄转发）
struct GlobalHookSlot {
    state: Arc<Mutex<HookState>>,
    user_keystroke_seq: Arc<AtomicU64>,
    active: AtomicBool,
}

static HOOK_SLOT: OnceLock<Mutex<Option<Arc<GlobalHookSlot>>>> = OnceLock::new();

fn hook_slot_store() -> &'static Mutex<Option<Arc<GlobalHookSlot>>> {
    HOOK_SLOT.get_or_init(|| Mutex::new(None))
}

#[cfg(windows)]
unsafe extern "system" fn ll_keyboard_proc(code: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    if code >= 0 {
        let kb = unsafe { &*(lparam as *const KBDLLHOOKSTRUCT) };
        let injected = (kb.flags & LLKHF_INJECTED) != 0;
        let msg = wparam as u32;
        let is_down = msg == WM_KEYDOWN || msg == WM_SYSKEYDOWN;
        let is_up = msg == WM_KEYUP || msg == WM_SYSKEYUP;

        if !injected && (is_down || is_up) {
            let slot_opt = hook_slot_store().lock().clone();
            if let Some(slot) = slot_opt {
                if slot.active.load(Ordering::Acquire) {
                    let (swallow, is_user_edit) = slot
                        .state
                        .lock()
                        .handle_key_event(kb.vkCode as u16, is_down);
                    if is_user_edit {
                        slot.user_keystroke_seq.fetch_add(1, Ordering::Release);
                    }
                    if swallow {
                        return 1;
                    }
                }
            }
        }
    }
    unsafe { CallNextHookEx(std::ptr::null_mut(), code, wparam, lparam) }
}

/// 全局快捷键管理器（封装 WH_KEYBOARD_LL 钩子线程与串行事件派发线程）
pub struct GlobalHotkeyManager {
    state: Arc<Mutex<HookState>>,
    slot: Arc<GlobalHookSlot>,
    user_keystroke_seq: Arc<AtomicU64>,
    hook_thread_id: Arc<AtomicU32>,
    hook_thread: Mutex<Option<thread::JoinHandle<()>>>,
    worker_thread: Mutex<Option<thread::JoinHandle<()>>>,
    event_rx_shutdown: Arc<AtomicBool>,
}

impl GlobalHotkeyManager {
    pub fn start<F>(config: HotkeyConfig, on_event: F) -> Result<Self, String>
    where
        F: Fn(HotkeyEvent) + Send + Sync + 'static,
    {
        let (event_tx, event_rx): (Sender<HotkeyEvent>, Receiver<HotkeyEvent>) =
            crossbeam_channel::unbounded();
        let state = Arc::new(Mutex::new(HookState::new(config, event_tx)));
        let user_keystroke_seq = Arc::new(AtomicU64::new(0));
        let slot = Arc::new(GlobalHookSlot {
            state: Arc::clone(&state),
            user_keystroke_seq: Arc::clone(&user_keystroke_seq),
            active: AtomicBool::new(true),
        });
        *hook_slot_store().lock() = Some(Arc::clone(&slot));

        let hook_thread_id = Arc::new(AtomicU32::new(0));
        let (ready_tx, ready_rx) = crossbeam_channel::bounded::<Result<(), String>>(1);

        let tid_ref = Arc::clone(&hook_thread_id);
        let hook_thread = thread::Builder::new()
            .name("liuyu-hotkey-hook".into())
            .spawn(move || {
                #[cfg(windows)]
                unsafe {
                    let tid = GetCurrentThreadId();
                    tid_ref.store(tid, Ordering::Release);

                    // 先 PeekMessageW 确保线程消息队列已建立，避免退出信号 PostThreadMessageW 丢失
                    let mut msg: MSG = std::mem::zeroed();
                    PeekMessageW(&mut msg, std::ptr::null_mut(), 0, 0, PM_NOREMOVE);

                    let hook: HHOOK = SetWindowsHookExW(
                        WH_KEYBOARD_LL,
                        Some(ll_keyboard_proc),
                        std::ptr::null_mut(),
                        0,
                    );
                    if hook.is_null() {
                        let _ = ready_tx.send(Err("安装全局键盘快捷键钩子失败".to_string()));
                        return;
                    }
                    let _ = ready_tx.send(Ok(()));

                    while GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) > 0 {
                        TranslateMessage(&msg);
                        DispatchMessageW(&msg);
                    }
                    UnhookWindowsHookEx(hook);
                }
                #[cfg(not(windows))]
                {
                    let _ = tid_ref;
                    let _ = ready_tx.send(Ok(()));
                }
            })
            .map_err(|e| format!("启动快捷键线程失败：{}", e))?;

        ready_rx
            .recv_timeout(Duration::from_secs(3))
            .map_err(|_| "等待全局快捷键钩子初始化超时".to_string())??;

        let event_rx_shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_flag = Arc::clone(&event_rx_shutdown);
        let worker_thread = thread::Builder::new()
            .name("liuyu-hotkey-worker".into())
            .spawn(move || {
                while !shutdown_flag.load(Ordering::Acquire) {
                    match event_rx.recv_timeout(Duration::from_millis(120)) {
                        Ok(ev) => on_event(ev),
                        Err(crossbeam_channel::RecvTimeoutError::Timeout) => continue,
                        Err(crossbeam_channel::RecvTimeoutError::Disconnected) => break,
                    }
                }
            })
            .map_err(|e| format!("启动快捷键派发线程失败：{}", e))?;

        Ok(Self {
            state,
            slot,
            user_keystroke_seq,
            hook_thread_id,
            hook_thread: Mutex::new(Some(hook_thread)),
            worker_thread: Mutex::new(Some(worker_thread)),
            event_rx_shutdown,
        })
    }

    /// 热更新快捷键配置，无需卸载重挂键盘钩子；同时递增会话世代并复位全部进行态标志防止录音中切模式导致竞态与锁死
    pub fn update_config(&self, cfg: HotkeyConfig) {
        let mut g = self.state.lock();
        g.hotkey_session_gen = g.hotkey_session_gen.wrapping_add(1).max(1);
        g.compiled = CompiledHotkeys::from_config(&cfg);
        g.recording_active = false;
        g.primary_tap_down_at = None;
        g.primary_tap_dirty = false;
        g.primary_held_session = false;
        g.primary_held_since = None;
        g.ptt_suppressed_until_up = false;
        g.primary_nonmod_held = false;
        g.suppressed_last_down_at = None;
    }

    /// 供听写管线在非钩子路径（开麦失败、免手按超时）按世代安全同步复位，绝不击穿快速连说新会话
    pub fn sync_recording_active_if_gen(&self, expected_gen: u64, active: bool) {
        self.state
            .lock()
            .sync_recording_active_if_gen(expected_gen, active);
    }

    /// 获取用户真实按键序号句柄（非 SendInput 合成）
    pub fn user_keystroke_seq(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.user_keystroke_seq)
    }

    /// 检查当前 Ctrl 或 Alt 是否处于物理按下状态，防止快捷键操作期间误插字
    pub fn is_ctrl_or_alt_held() -> bool {
        #[cfg(windows)]
        unsafe {
            let vks = [VK_LCONTROL, VK_RCONTROL, VK_LMENU, VK_RMENU];
            vks.iter()
                .any(|&vk| (GetAsyncKeyState(vk as i32) as u16 & 0x8000) != 0)
        }
        #[cfg(not(windows))]
        {
            false
        }
    }

    pub fn shutdown(&self) {
        self.slot.active.store(false, Ordering::Release);
        self.event_rx_shutdown.store(true, Ordering::Release);
        {
            let mut global = hook_slot_store().lock();
            if let Some(cur) = global.as_ref() {
                if Arc::ptr_eq(cur, &self.slot) {
                    *global = None;
                }
            }
        }
        #[cfg(windows)]
        {
            let tid = self.hook_thread_id.load(Ordering::Acquire);
            if tid != 0 {
                unsafe {
                    PostThreadMessageW(tid, WM_QUIT, 0, 0);
                }
            }
        }
        if let Some(h) = self.hook_thread.lock().take() {
            let _ = h.join();
        }
        if let Some(h) = self.worker_thread.lock().take() {
            let _ = h.join();
        }
    }
}

impl Drop for GlobalHotkeyManager {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_key_spec_and_labels() {
        let rshift = parse_key_spec("right_shift");
        assert_eq!(rshift.trigger_vks, vec![VK_RSHIFT]);
        assert!(rshift.is_modifier_only);
        assert!(rshift.modifiers.is_empty());

        let combo = parse_key_spec("ctrl+alt+shift+v");
        assert_eq!(combo.modifiers, vec!["ctrl", "alt", "shift"]);
        assert_eq!(combo.trigger_vks, vec![b'V' as u16]);
        assert!(!combo.is_modifier_only);

        assert_eq!(format_hotkey_label("right_shift"), "右Shift");
        assert_eq!(format_hotkey_label("f8"), "F8");
        assert_eq!(format_hotkey_label("ctrl+alt+v"), "Ctrl + Alt + V");
        assert_eq!(format_hotkey_label(""), "已关闭");
    }

    #[test]
    fn test_hybrid_short_tap_toggle_and_long_press_hold() {
        let (tx, rx) = crossbeam_channel::unbounded();
        let cfg = HotkeyConfig {
            recording_mode: "hybrid".into(),
            push_to_talk_key: "right_shift".into(),
            paste_last_key: "ctrl+alt+v".into(),
            paste_last_raw_key: "ctrl+alt+shift+v".into(),
        };
        let mut st = HookState::new(cfg, tx);
        let t0 = Instant::now();

        // 1. 短按（120 ms 松手）-> 立即开录，松手保持录音并升格为切换态
        st.handle_key_event_at(VK_RSHIFT, true, t0);
        assert_eq!(
            rx.try_recv().ok(),
            Some(HotkeyEvent::StartRecording {
                is_toggle: false,
                hook_gen: 1
            })
        );
        st.handle_key_event_at(VK_RSHIFT, false, t0 + Duration::from_millis(120));
        assert_eq!(
            rx.try_recv().ok(),
            Some(HotkeyEvent::PromoteToToggle { hook_gen: 1 })
        );
        assert!(st.recording_active && !st.primary_held_session);

        // 2. 切换态下再按一次右 Shift -> 立刻停止，且按住期间的键盘连发绝不重开新一轮
        let t1 = t0 + Duration::from_secs(2);
        st.handle_key_event_at(VK_RSHIFT, true, t1);
        assert_eq!(
            rx.try_recv().ok(),
            Some(HotkeyEvent::StopRecording { hook_gen: 1 })
        );
        st.handle_key_event_at(VK_RSHIFT, true, t1 + Duration::from_millis(500));
        assert!(rx.try_recv().is_err());
        st.handle_key_event_at(VK_RSHIFT, false, t1 + Duration::from_millis(560));

        // 3. 长按（520 ms 松手）-> 立即开录，松手直接停止
        let t2 = t1 + Duration::from_secs(1);
        st.handle_key_event_at(VK_RSHIFT, true, t2);
        assert_eq!(
            rx.try_recv().ok(),
            Some(HotkeyEvent::StartRecording {
                is_toggle: false,
                hook_gen: 2
            })
        );
        // 长按期间键盘连发不触发人工编辑保护
        let (_, ed_rep) = st.handle_key_event_at(VK_RSHIFT, true, t2 + Duration::from_millis(300));
        assert!(!ed_rep);
        st.handle_key_event_at(VK_RSHIFT, false, t2 + Duration::from_millis(520));
        assert_eq!(
            rx.try_recv().ok(),
            Some(HotkeyEvent::StopRecording { hook_gen: 2 })
        );
        assert!(!st.recording_active);

        // 4. 用右 Shift 打大写字母 A -> 静默取消并抑制连发直到松手
        let t3 = t2 + Duration::from_secs(1);
        st.handle_key_event_at(VK_RSHIFT, true, t3);
        let _ = rx.try_recv();
        st.handle_key_event_at(b'A' as u16, true, t3 + Duration::from_millis(40));
        assert_eq!(
            rx.try_recv().ok(),
            Some(HotkeyEvent::CancelRecording { hook_gen: 3 })
        );
        st.handle_key_event_at(VK_RSHIFT, true, t3 + Duration::from_millis(400));
        assert!(rx.try_recv().is_err());
        st.handle_key_event_at(VK_RSHIFT, false, t3 + Duration::from_millis(450));

        // 5. 世代隔离：旧世代复位不击穿新世代录音态
        let t4 = t3 + Duration::from_secs(1);
        st.handle_key_event_at(VK_RSHIFT, true, t4);
        assert_eq!(
            rx.try_recv().ok(),
            Some(HotkeyEvent::StartRecording {
                is_toggle: false,
                hook_gen: 4
            })
        );
        st.sync_recording_active_if_gen(3, false);
        assert!(st.recording_active && st.primary_held_session && !st.ptt_suppressed_until_up);
        st.sync_recording_active_if_gen(4, false);
        assert!(!st.recording_active && !st.primary_held_session && st.ptt_suppressed_until_up);
    }
}
