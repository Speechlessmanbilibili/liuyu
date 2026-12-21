//! Windows 无损剪贴板自动上屏、SendInput Unicode 增量修正与三档防丢字剪贴板保护引擎。
//!
//! 核心策略：
//! 1. 明确无输入框（桌面非重命名空白、任务栏、菜单态、只读页面、按钮/列表项、流语自身非输入区域）：
//!    绝不乱发 Ctrl + V，直接加锁并递增 seq 将结果留存在剪贴板且不自动还原；
//! 2. 能典型确认已进框（传统 Edit/RichEdit、闪烁插入符、UIA 标准可编辑输入框、富文本/代码框、已知终端、流语自身输入框，
//!    且经典单行原生框经事后轮询确认文本已变化）：正常输入并按用户设置还原原剪贴板，不污染原剪贴板；
//! 3. 无法确认的黑盒/自绘窗口（游戏、远程桌面、自绘 IDE 等）或事后校验发现未吃进：
//!    照常尝试输入，同时保留结果在剪贴板兜底不还原，既不误拦也绝不丢字；
//! 4. 后台 UI Automation 严格采用 MTA（COINIT_MULTITHREADED）加 CUIAutomation8 短超时（300/400 ms），
//!    绝不因无响应进程挂死收尾线程。

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use parking_lot::Mutex;

#[cfg(windows)]
use windows_sys::Win32::Foundation::{CloseHandle, GlobalFree, HWND, RECT};
#[cfg(windows)]
use windows_sys::Win32::System::DataExchange::{
    CloseClipboard, EmptyClipboard, GetClipboardData, IsClipboardFormatAvailable, OpenClipboard,
    SetClipboardData,
};
#[cfg(windows)]
use windows_sys::Win32::System::Memory::{
    GlobalAlloc, GlobalLock, GlobalSize, GlobalUnlock, GMEM_MOVEABLE,
};
#[cfg(windows)]
use windows_sys::Win32::System::Threading::{
    OpenProcess, QueryFullProcessImageNameW, PROCESS_QUERY_LIMITED_INFORMATION,
};
#[cfg(windows)]
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, SendInput, INPUT, INPUT_0, INPUT_KEYBOARD, KEYBDINPUT, KEYEVENTF_KEYUP,
    KEYEVENTF_UNICODE, VK_BACK, VK_LCONTROL, VK_LMENU, VK_LSHIFT, VK_RCONTROL, VK_RMENU, VK_RSHIFT,
    VK_V,
};
#[cfg(windows)]
use windows_sys::Win32::UI::WindowsAndMessaging::{
    GetClassNameW, GetForegroundWindow, GetGUIThreadInfo, GetWindowThreadProcessId, GUITHREADINFO,
    GUI_INMENUMODE, GUI_POPUPMENUMODE, GUI_SYSTEMMENUMODE,
};

#[cfg(windows)]
use windows::Win32::System::Com::{
    CoCreateInstance, CoInitializeEx, CoUninitialize, CLSCTX_INPROC_SERVER, COINIT_MULTITHREADED,
};
#[cfg(windows)]
use windows::Win32::UI::Accessibility::{
    CUIAutomation, CUIAutomation8, IUIAutomation, IUIAutomation2, IUIAutomationElement,
    IUIAutomationTextPattern, IUIAutomationValuePattern, UIA_ButtonControlTypeId,
    UIA_CheckBoxControlTypeId, UIA_ComboBoxControlTypeId, UIA_DataItemControlTypeId,
    UIA_DocumentControlTypeId, UIA_EditControlTypeId, UIA_GroupControlTypeId,
    UIA_HyperlinkControlTypeId, UIA_ImageControlTypeId, UIA_IsReadOnlyAttributeId,
    UIA_ListControlTypeId, UIA_ListItemControlTypeId, UIA_MenuItemControlTypeId,
    UIA_PaneControlTypeId, UIA_RadioButtonControlTypeId, UIA_ScrollBarControlTypeId,
    UIA_StatusBarControlTypeId, UIA_TabItemControlTypeId, UIA_TextControlTypeId,
    UIA_TextEditPatternId, UIA_TextPatternId, UIA_TitleBarControlTypeId, UIA_ToolBarControlTypeId,
    UIA_TreeItemControlTypeId, UIA_ValuePatternId, UIA_WindowControlTypeId,
};

#[cfg(windows)]
const CF_UNICODETEXT: u32 = 13;

/// 已知命令行终端进程列表：焦点即便在 UIA 中上报为 Pane/Window 也始终视为典型可输入目标
const TERMINAL_PROCESSES: &[&str] = &[
    "windowsterminal.exe",
    "wt.exe",
    "cmd.exe",
    "powershell.exe",
    "pwsh.exe",
    "conhost.exe",
    "wezterm-gui.exe",
    "alacritty.exe",
    "mintty.exe",
    "kitty.exe",
    "hyper.exe",
];

/// 明确不具备文本输入能力的 Windows 桌面与系统壳顶级窗口类名（若检测到 F2 重命名编辑框则放行）
const SHELL_NON_INPUT_CLASSES: &[&str] = &[
    "progman",
    "workerw",
    "shell_traywnd",
    "shell_secondarytraywnd",
    "notifyiconoverflowwindow",
    "dv2controlhost",
    "tasklistthumbnailwnd",
];

/// 桌面与文件管理器等明确非输入系统壳进程（焦点落在其纯 Window/Pane 空白处且无编辑控件时安全拦截）
const SHELL_CONTAINER_PROCESSES: &[&str] = &[
    "explorer.exe",
    "shellexperiencehost.exe",
    "startmenuexperiencehost.exe",
    "lockapp.exe",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InjectOutcome {
    /// 典型确认已正常输入目标输入框（按配置自动还原原剪贴板，不把文本留在剪贴板里）
    Injected,
    /// 黑盒或无法确认是否吃进的目标：已尝试自动输入，同时把结果留在剪贴板兜底不还原
    InjectedAndKeptInClipboard,
    /// 明确未检测到输入框（或经典框事后校验确认未写入），已安全留在剪贴板不还原
    SavedToClipboardOnly,
    /// 文本为空或写入剪贴板失败
    Failed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TargetEditability {
    /// 典型确认可编辑目标
    Editable,
    /// 明确不可编辑目标（桌面空白、任务栏、只读页面、菜单态等）
    NotEditable,
    /// 黑盒或自绘目标（无法典型确认是否可编辑）
    Unknown,
}

#[derive(Debug)]
enum FocusProbe {
    /// 典型确认可编辑；仅对非 Chrome/非密码的经典单行原生框携带粘贴前值做轻量事后验证
    Editable { verify_before_value: Option<String> },
    /// 明确不可编辑（桌面空白、任务栏、只读网页、按钮、列表项、菜单态、流语自身非输入区等）
    NotEditable,
    /// 无法典型确认的黑盒/自绘窗口（游戏、远程桌面、自绘 IDE 等）：照常尝试输入并同时留在剪贴板兜底
    Unknown,
}

fn is_shell_non_input_class(class_name: &str) -> bool {
    let low = class_name.trim().to_ascii_lowercase();
    SHELL_NON_INPUT_CLASSES.iter().any(|&c| c == low)
}

fn is_shell_container_process(proc_name: &str) -> bool {
    let low = proc_name.trim().to_ascii_lowercase();
    SHELL_CONTAINER_PROCESSES.iter().any(|&p| p == low)
}

fn is_terminal_process(proc_name: &str) -> bool {
    let low = proc_name.trim().to_ascii_lowercase();
    TERMINAL_PROCESSES.iter().any(|&p| p == low)
}

fn is_classic_edit_class(class_name: &str) -> bool {
    let low = class_name.trim().to_ascii_lowercase();
    low == "edit"
        || low.starts_with("richedit")
        || low.contains("scintilla")
        || low.contains("textbox")
}

/// 计算从已上屏文本 previous 变为 current 所需的最少退格字符数与新增后缀
pub fn compute_incremental_diff(previous: &str, current: &str) -> (usize, String) {
    let prev_chars: Vec<char> = previous.chars().collect();
    let curr_chars: Vec<char> = current.chars().collect();
    let limit = prev_chars.len().min(curr_chars.len());
    let mut prefix = 0usize;
    while prefix < limit && prev_chars[prefix] == curr_chars[prefix] {
        prefix += 1;
    }
    let del_count = prev_chars.len() - prefix;
    let add_text: String = curr_chars[prefix..].iter().collect();
    (del_count, add_text)
}

#[cfg(windows)]
pub fn get_foreground_hwnd() -> isize {
    unsafe { GetForegroundWindow() as isize }
}

#[cfg(not(windows))]
pub fn get_foreground_hwnd() -> isize {
    0
}

#[cfg(windows)]
fn get_window_class_name(hwnd: HWND) -> String {
    if hwnd.is_null() {
        return String::new();
    }
    let mut buf = [0u16; 128];
    let len = unsafe { GetClassNameW(hwnd, buf.as_mut_ptr(), buf.len() as i32) };
    if len <= 0 {
        String::new()
    } else {
        String::from_utf16_lossy(&buf[..len as usize])
    }
}

#[cfg(windows)]
fn get_process_exe_name(pid: u32) -> String {
    if pid == 0 {
        return String::new();
    }
    unsafe {
        let hproc = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if hproc.is_null() {
            return String::new();
        }
        let mut buf = [0u16; 512];
        let mut len = buf.len() as u32;
        let ok = QueryFullProcessImageNameW(hproc, 0, buf.as_mut_ptr(), &mut len);
        CloseHandle(hproc);
        if ok == 0 || len == 0 {
            return String::new();
        }
        let full = String::from_utf16_lossy(&buf[..len as usize]);
        full.rsplit(['\\', '/']).next().unwrap_or("").to_string()
    }
}

/// RAII MTA 多线程套间守卫：后台无消息循环的 UIA 线程必须使用 MTA，仅本次初始化成功时成对释放
#[cfg(windows)]
struct ComGuard {
    should_uninit: bool,
}

#[cfg(windows)]
impl ComGuard {
    fn enter() -> Self {
        let hr = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
        Self {
            should_uninit: hr.is_ok(),
        }
    }
}

#[cfg(windows)]
impl Drop for ComGuard {
    fn drop(&mut self) {
        if self.should_uninit {
            unsafe {
                CoUninitialize();
            }
        }
    }
}

/// 创建带短事务超时的 UIA 实例（优先 CUIAutomation8 + IUIAutomation2 设 300/400 ms 超时，防无响应进程挂死 20 秒）
#[cfg(windows)]
fn create_fast_uia() -> Option<IUIAutomation> {
    unsafe {
        if let Ok(uia2) =
            CoCreateInstance::<_, IUIAutomation2>(&CUIAutomation8, None, CLSCTX_INPROC_SERVER)
        {
            let _ = uia2.SetConnectionTimeout(300);
            let _ = uia2.SetTransactionTimeout(400);
            if let Ok(base) = windows::core::Interface::cast::<IUIAutomation>(&uia2) {
                return Some(base);
            }
        }
        CoCreateInstance::<_, IUIAutomation>(&CUIAutomation, None, CLSCTX_INPROC_SERVER).ok()
    }
}

/// 统一读取元素的 TextPattern 只读属性：Some(true)=明确只读，Some(false)=明确可编辑，None=未声明或无此模式
#[cfg(windows)]
fn probe_text_pattern_readonly(elem: &IUIAutomationElement) -> Option<bool> {
    unsafe {
        let tp: IUIAutomationTextPattern = elem.GetCurrentPatternAs(UIA_TextPatternId).ok()?;
        let range = tp.DocumentRange().ok()?;
        let attr = range.GetAttributeValue(UIA_IsReadOnlyAttributeId).ok()?;
        bool::try_from(&attr).ok()
    }
}

#[cfg(windows)]
fn read_focused_value_with_uia(uia: &IUIAutomation, fg_pid: u32) -> Option<String> {
    unsafe {
        let elem = uia.GetFocusedElement().ok()?;
        if elem.CurrentProcessId().ok()? as u32 != fg_pid {
            return None;
        }
        if elem.CurrentIsPassword().ok().map(|b| b.as_bool()).unwrap_or(false) {
            return None;
        }
        let vp: IUIAutomationValuePattern = elem.GetCurrentPatternAs(UIA_ValuePatternId).ok()?;
        if vp.CurrentIsReadOnly().ok()?.as_bool() {
            return None;
        }
        vp.CurrentValue().ok().map(|b| b.to_string())
    }
}

/// 短轮询核验经典原生单行输入框内容是否确实发生了变化（复用单次 MTA 与 UIA 实例，最多 4 × 30 ms = 120 ms，一变化立刻返回 true）
#[cfg(windows)]
fn confirm_classic_value_changed(fg_pid: u32, before_val: &str) -> bool {
    let _com = ComGuard::enter();
    let Some(uia) = create_fast_uia() else {
        return true;
    };
    for _ in 0..4 {
        thread::sleep(Duration::from_millis(30));
        match read_focused_value_with_uia(&uia, fg_pid) {
            Some(after_val) => {
                if after_val != before_val {
                    return true;
                }
            }
            None => {
                // 期间焦点切换或不可读回时不做假阳性否决
                return true;
            }
        }
    }
    false
}

/// 三层原生焦点可编辑性探测（先读插入符防误拦桌面 F2 重命名，支持流语自身聚焦精确感知与黑盒 Unknown 放行）
#[cfg(windows)]
fn probe_focus_editability(hwnd_raw: isize, self_focused_input_slot: &AtomicU64) -> FocusProbe {
    if hwnd_raw == 0 {
        return FocusProbe::NotEditable;
    }
    let hwnd = hwnd_raw as HWND;

    let mut fg_pid: u32 = 0;
    let tid = unsafe { GetWindowThreadProcessId(hwnd, &mut fg_pid) };
    if tid == 0 || fg_pid == 0 {
        return FocusProbe::NotEditable;
    }

    // 特判流语自身进程：直接由 GPUI InputState 的精确聚焦槽位决定（0 表示无输入框聚焦），绝不误拦热词、模型与提示词输入框
    if fg_pid == std::process::id() {
        return if self_focused_input_slot.load(Ordering::Acquire) != 0 {
            FocusProbe::Editable {
                verify_before_value: None,
            }
        } else {
            FocusProbe::NotEditable
        };
    }

    let top_class = get_window_class_name(hwnd);
    let proc_name = get_process_exe_name(fg_pid);

    // 终端应用始终视为典型可编辑目标（上屏后正常还原原剪贴板）
    if is_terminal_process(&proc_name) {
        return FocusProbe::Editable {
            verify_before_value: None,
        };
    }

    // 第 1 层：先读取 GetGUIThreadInfo（含菜单态、闪烁插入符与传统 Edit 类），避免误拦桌面 F2 重命名文件输入框
    let mut gti: GUITHREADINFO = unsafe { std::mem::zeroed() };
    gti.cbSize = std::mem::size_of::<GUITHREADINFO>() as u32;
    let mut has_win32_caret = false;
    let mut classic_edit_focus = false;
    if unsafe { GetGUIThreadInfo(tid, &mut gti) } != 0 {
        if (gti.flags & (GUI_INMENUMODE | GUI_POPUPMENUMODE | GUI_SYSTEMMENUMODE)) != 0 {
            return FocusProbe::NotEditable;
        }
        let caret_rect: RECT = gti.rcCaret;
        has_win32_caret = !gti.hwndCaret.is_null()
            && (caret_rect.right > caret_rect.left || caret_rect.bottom > caret_rect.top);
        if !gti.hwndFocus.is_null() {
            let focus_cls = get_window_class_name(gti.hwndFocus);
            classic_edit_focus = is_classic_edit_class(&focus_cls);
        }
    }

    // 系统桌面/任务栏壳窗口：仅在未处于重命名编辑态时直接拦截
    if is_shell_non_input_class(&top_class) {
        return if has_win32_caret || classic_edit_focus {
            FocusProbe::Editable {
                verify_before_value: None,
            }
        } else {
            FocusProbe::NotEditable
        };
    }

    // 第 2 层：Windows UI Automation（MTA + 300/400 ms 短超时）探测现代应用控件
    let _com = ComGuard::enter();
    let Some(uia) = create_fast_uia() else {
        return if has_win32_caret || classic_edit_focus {
            FocusProbe::Editable {
                verify_before_value: None,
            }
        } else {
            FocusProbe::Unknown
        };
    };

    let Ok(elem) = (unsafe { uia.GetFocusedElement() }) else {
        return if has_win32_caret || classic_edit_focus {
            FocusProbe::Editable {
                verify_before_value: None,
            }
        } else {
            FocusProbe::Unknown
        };
    };

    // 核验无障碍焦点所属进程与前台窗口一致，防止跨进程瞬态滞后误判
    if let Ok(elem_pid) = unsafe { elem.CurrentProcessId() } {
        if elem_pid as u32 != fg_pid {
            return if has_win32_caret || classic_edit_focus {
                FocusProbe::Editable {
                    verify_before_value: None,
                }
            } else {
                FocusProbe::Unknown
            };
        }
    }

    if let Ok(enabled) = unsafe { elem.CurrentIsEnabled() } {
        if !enabled.as_bool() {
            return FocusProbe::NotEditable;
        }
    }

    let ctrl_type = unsafe { elem.CurrentControlType() }.ok();
    let is_password = unsafe { elem.CurrentIsPassword() }
        .map(|b| b.as_bool())
        .unwrap_or(false);
    let framework_id = unsafe { elem.CurrentFrameworkId() }
        .map(|b| b.to_string().to_ascii_lowercase())
        .unwrap_or_default();
    let is_chromium_like = framework_id.contains("chrome") || framework_id.contains("edge");

    let value_pattern: Option<IUIAutomationValuePattern> =
        unsafe { elem.GetCurrentPatternAs(UIA_ValuePatternId) }.ok();
    let has_text_edit =
        unsafe { elem.GetCurrentPatternAs::<windows::core::IUnknown>(UIA_TextEditPatternId) }
            .is_ok();

    if let Some(ref vp) = value_pattern {
        let is_ro = unsafe { vp.CurrentIsReadOnly() }
            .map(|b| b.as_bool())
            .unwrap_or(false);
        if !is_ro {
            let is_input_like = matches!(
                ctrl_type,
                Some(t)
                    if t == UIA_EditControlTypeId
                        || t == UIA_DocumentControlTypeId
                        || t == UIA_ComboBoxControlTypeId
            ) || has_text_edit
                || has_win32_caret
                || classic_edit_focus;
            if is_input_like {
                // 仅对非密码、非 Chromium/Electron、无 TextEditPattern 的经典单行原生 Edit/ComboBox 采事后校验快照，
                // 彻底避免 Monaco（VS Code/Antigravity/Cursor）隐藏 textarea 与密码框的假阳性误报
                let should_verify_value = !is_password
                    && !is_chromium_like
                    && !has_text_edit
                    && matches!(
                        ctrl_type,
                        Some(t) if t == UIA_EditControlTypeId || t == UIA_ComboBoxControlTypeId
                    );
                let verify_before_value = if should_verify_value {
                    unsafe { vp.CurrentValue() }.ok().map(|b| b.to_string())
                } else {
                    None
                };
                return FocusProbe::Editable {
                    verify_before_value,
                };
            }
        } else if !has_text_edit {
            return FocusProbe::NotEditable;
        }
    }

    if has_text_edit {
        return FocusProbe::Editable {
            verify_before_value: None,
        };
    }

    match ctrl_type {
        Some(t) if t == UIA_EditControlTypeId => FocusProbe::Editable {
            verify_before_value: None,
        },
        Some(t) if t == UIA_DocumentControlTypeId => {
            if has_win32_caret || classic_edit_focus {
                return FocusProbe::Editable {
                    verify_before_value: None,
                };
            }
            match probe_text_pattern_readonly(&elem) {
                Some(true) => FocusProbe::NotEditable,
                Some(false) => FocusProbe::Editable {
                    verify_before_value: None,
                },
                None => FocusProbe::Unknown,
            }
        }
        Some(t) if t == UIA_GroupControlTypeId || t == UIA_TextControlTypeId => {
            if has_win32_caret || classic_edit_focus {
                return FocusProbe::Editable {
                    verify_before_value: None,
                };
            }
            // 兼容网页 <div contenteditable="true"> 暴露为 Group/Text 且带有非只读 TextPattern 的富文本输入框
            match probe_text_pattern_readonly(&elem) {
                Some(false) => FocusProbe::Editable {
                    verify_before_value: None,
                },
                _ => FocusProbe::NotEditable,
            }
        }
        Some(t)
            if t == UIA_ButtonControlTypeId
                || t == UIA_CheckBoxControlTypeId
                || t == UIA_RadioButtonControlTypeId
                || t == UIA_HyperlinkControlTypeId
                || t == UIA_ImageControlTypeId
                || t == UIA_ListControlTypeId
                || t == UIA_ListItemControlTypeId
                || t == UIA_MenuItemControlTypeId
                || t == UIA_ScrollBarControlTypeId
                || t == UIA_StatusBarControlTypeId
                || t == UIA_TabItemControlTypeId
                || t == UIA_TitleBarControlTypeId
                || t == UIA_ToolBarControlTypeId
                || t == UIA_TreeItemControlTypeId
                || t == UIA_DataItemControlTypeId =>
        {
            if has_win32_caret || classic_edit_focus {
                FocusProbe::Editable {
                    verify_before_value: None,
                }
            } else {
                FocusProbe::NotEditable
            }
        }
        Some(t) if t == UIA_WindowControlTypeId || t == UIA_PaneControlTypeId => {
            if has_win32_caret || classic_edit_focus {
                return FocusProbe::Editable {
                    verify_before_value: None,
                };
            }
            if let Some(false) = probe_text_pattern_readonly(&elem) {
                return FocusProbe::Editable {
                    verify_before_value: None,
                };
            }
            // 仅拦截明确的非输入系统壳空白面板；游戏、远程桌面、JetBrains、Zed 及懒加载无障碍窗口按 Unknown 放行并留存剪贴板兜底
            if is_shell_container_process(&proc_name) {
                FocusProbe::NotEditable
            } else {
                FocusProbe::Unknown
            }
        }
        _ => {
            if has_win32_caret || classic_edit_focus {
                FocusProbe::Editable {
                    verify_before_value: None,
                }
            } else {
                FocusProbe::Unknown
            }
        }
    }
}

#[cfg(windows)]
fn open_clipboard_retry() -> bool {
    for _ in 0..8 {
        if unsafe { OpenClipboard(std::ptr::null_mut()) } != 0 {
            return true;
        }
        thread::sleep(Duration::from_millis(8));
    }
    false
}

#[cfg(windows)]
#[derive(Clone, Debug, PartialEq, Eq)]
enum ClipboardRead {
    /// 读取到原有文本内容
    Text(String),
    /// 剪贴板打开成功，但当前为空或仅包含非文本格式
    EmptyOrNonText,
    /// 剪贴板正被其他进程持续占用而未能打开，状态未知
    OpenFailed,
}

#[cfg(windows)]
fn read_clipboard_state() -> ClipboardRead {
    if !open_clipboard_retry() {
        return ClipboardRead::OpenFailed;
    }
    let result = unsafe {
        if IsClipboardFormatAvailable(CF_UNICODETEXT) == 0 {
            ClipboardRead::EmptyOrNonText
        } else {
            let handle = GetClipboardData(CF_UNICODETEXT);
            if handle.is_null() {
                ClipboardRead::EmptyOrNonText
            } else {
                let max_units = GlobalSize(handle) / std::mem::size_of::<u16>();
                let ptr = GlobalLock(handle) as *const u16;
                if ptr.is_null() {
                    ClipboardRead::EmptyOrNonText
                } else {
                    let mut len = 0usize;
                    while len < max_units && *ptr.add(len) != 0 {
                        len += 1;
                    }
                    let slice = std::slice::from_raw_parts(ptr, len);
                    let text = String::from_utf16_lossy(slice);
                    GlobalUnlock(handle);
                    ClipboardRead::Text(text)
                }
            }
        }
    };
    unsafe {
        CloseClipboard();
    }
    result
}

#[cfg(windows)]
pub fn get_clipboard_text() -> Option<String> {
    match read_clipboard_state() {
        ClipboardRead::Text(text) => Some(text),
        _ => None,
    }
}

#[cfg(windows)]
fn clear_clipboard_contents() -> bool {
    if !open_clipboard_retry() {
        return false;
    }
    let ok = unsafe { EmptyClipboard() != 0 };
    unsafe {
        CloseClipboard();
    }
    ok
}

#[cfg(windows)]
fn set_clipboard_text(text: &str) -> bool {
    if !open_clipboard_retry() {
        return false;
    }
    let ok = unsafe {
        EmptyClipboard();
        let wide: Vec<u16> = text.encode_utf16().chain(std::iter::once(0)).collect();
        let byte_len = wide.len() * std::mem::size_of::<u16>();
        let hmem = GlobalAlloc(GMEM_MOVEABLE, byte_len);
        if hmem.is_null() {
            false
        } else {
            let dst = GlobalLock(hmem) as *mut u16;
            if dst.is_null() {
                GlobalFree(hmem);
                false
            } else {
                std::ptr::copy_nonoverlapping(wide.as_ptr(), dst, wide.len());
                GlobalUnlock(hmem);
                if SetClipboardData(CF_UNICODETEXT, hmem).is_null() {
                    GlobalFree(hmem);
                    false
                } else {
                    true
                }
            }
        }
    };
    unsafe {
        CloseClipboard();
    }
    ok
}

#[cfg(windows)]
fn make_vk_input(vk: u16, key_up: bool) -> INPUT {
    INPUT {
        r#type: INPUT_KEYBOARD,
        Anonymous: INPUT_0 {
            ki: KEYBDINPUT {
                wVk: vk,
                wScan: 0,
                dwFlags: if key_up { KEYEVENTF_KEYUP } else { 0 },
                time: 0,
                dwExtraInfo: 0,
            },
        },
    }
}

#[cfg(windows)]
fn release_pressed_modifiers(vks: &[u16]) -> bool {
    let mut inputs = Vec::new();
    for &vk in vks {
        let down = unsafe { (GetAsyncKeyState(vk as i32) as u16 & 0x8000) != 0 };
        if down {
            inputs.push(make_vk_input(vk, true));
        }
    }
    if inputs.is_empty() {
        return false;
    }
    unsafe {
        SendInput(
            inputs.len() as u32,
            inputs.as_ptr(),
            std::mem::size_of::<INPUT>() as i32,
        );
    }
    true
}

#[cfg(windows)]
fn send_backspaces(count: usize) {
    if count == 0 {
        return;
    }
    let batch_size = 32usize;
    let mut remaining = count;
    while remaining > 0 {
        let n = remaining.min(batch_size);
        let mut inputs = Vec::with_capacity(n * 2);
        for _ in 0..n {
            inputs.push(make_vk_input(VK_BACK, false));
            inputs.push(make_vk_input(VK_BACK, true));
        }
        unsafe {
            SendInput(
                inputs.len() as u32,
                inputs.as_ptr(),
                std::mem::size_of::<INPUT>() as i32,
            );
        }
        remaining -= n;
        if remaining > 0 {
            thread::sleep(Duration::from_millis(3));
        }
    }
}

#[cfg(windows)]
fn send_ctrl_v() {
    if release_pressed_modifiers(&[VK_RSHIFT, VK_LSHIFT, VK_RMENU, VK_LMENU]) {
        thread::sleep(Duration::from_millis(12));
    }
    let inputs = [
        make_vk_input(VK_LCONTROL, false),
        make_vk_input(VK_V, false),
        make_vk_input(VK_V, true),
        make_vk_input(VK_LCONTROL, true),
    ];
    unsafe {
        SendInput(
            inputs.len() as u32,
            inputs.as_ptr(),
            std::mem::size_of::<INPUT>() as i32,
        );
    }
}

#[cfg(windows)]
fn send_unicode_typing(text: &str) {
    if text.is_empty() {
        return;
    }
    let units: Vec<u16> = text.encode_utf16().collect();
    let batch_size = 32usize;
    for (idx, chunk) in units.chunks(batch_size).enumerate() {
        let mut inputs = Vec::with_capacity(chunk.len() * 2);
        for &scan in chunk {
            inputs.push(INPUT {
                r#type: INPUT_KEYBOARD,
                Anonymous: INPUT_0 {
                    ki: KEYBDINPUT {
                        wVk: 0,
                        wScan: scan,
                        dwFlags: KEYEVENTF_UNICODE,
                        time: 0,
                        dwExtraInfo: 0,
                    },
                },
            });
            inputs.push(INPUT {
                r#type: INPUT_KEYBOARD,
                Anonymous: INPUT_0 {
                    ki: KEYBDINPUT {
                        wVk: 0,
                        wScan: scan,
                        dwFlags: KEYEVENTF_UNICODE | KEYEVENTF_KEYUP,
                        time: 0,
                        dwExtraInfo: 0,
                    },
                },
            });
        }
        unsafe {
            SendInput(
                inputs.len() as u32,
                inputs.as_ptr(),
                std::mem::size_of::<INPUT>() as i32,
            );
        }
        if (idx + 1) * batch_size < units.len() {
            thread::sleep(Duration::from_millis(3));
        }
    }
}

/// 连续剪贴板粘贴最小消化间隔：确保 Chromium、Electron、终端与微信等异步消费完上一条 Ctrl + V 后再改写剪贴板，
/// 彻底杜绝并发有序队列背靠背排空时第 1 句丢失与第 2 句重复粘贴
#[cfg(windows)]
const MIN_CONSECUTIVE_PASTE_GAP: Duration = Duration::from_millis(220);

#[cfg(windows)]
#[derive(Default)]
struct ClipboardSessionState {
    last_ctrl_v_at: Option<Instant>,
    /// 暂存尚未触发自动还原的“用户真实原剪贴板快照 + 当时写入的听写文本”，供连续背靠背粘贴沿用
    pending_restore: Option<(ClipboardRead, String)>,
}

#[cfg(windows)]
impl ClipboardSessionState {
    fn wait_paste_settle_gap(&self) {
        if let Some(last) = self.last_ctrl_v_at {
            let elapsed = last.elapsed();
            if elapsed < MIN_CONSECUTIVE_PASTE_GAP {
                thread::sleep(MIN_CONSECUTIVE_PASTE_GAP - elapsed);
            }
        }
    }

    /// 决定连续粘贴链中的“用户原始剪贴板”：
    /// 若上一条的还原线程尚未执行且系统剪贴板仍停留在上一条听写文本，直接沿用最初捕获的用户原剪贴板，
    /// 绝不把前一句听写结果误当成原剪贴板；若期间用户已手动复制新内容，则刷新读取最新剪贴板。
    fn capture_previous_for_chain<FRead, FCur>(
        &mut self,
        want_restore: bool,
        read_fresh: FRead,
        read_current_text: FCur,
    ) -> ClipboardRead
    where
        FRead: FnOnce() -> ClipboardRead,
        FCur: FnOnce() -> Option<String>,
    {
        if let Some((saved_orig, last_injected)) = self.pending_restore.take() {
            if !want_restore {
                return ClipboardRead::OpenFailed;
            }
            if read_current_text().as_deref() == Some(last_injected.as_str()) {
                return saved_orig;
            }
            return read_fresh();
        }
        if want_restore {
            read_fresh()
        } else {
            ClipboardRead::OpenFailed
        }
    }
}

#[cfg(not(windows))]
#[derive(Default)]
struct ClipboardSessionState;

#[derive(Clone)]
pub struct TextInjector {
    lock: Arc<Mutex<ClipboardSessionState>>,
    seq: Arc<AtomicU64>,
    /// 流语自身当前获焦的 GPUI 输入框非零槽位编号（0 表示无输入框获焦），免疫切换焦点时的 Focus/Blur 乱序
    self_focused_input_slot: Arc<AtomicU64>,
}

impl Default for TextInjector {
    fn default() -> Self {
        Self::new()
    }
}

impl TextInjector {
    pub fn new() -> Self {
        Self {
            lock: Arc::new(Mutex::new(ClipboardSessionState::default())),
            seq: Arc::new(AtomicU64::new(0)),
            self_focused_input_slot: Arc::new(AtomicU64::new(0)),
        }
    }

    /// 供主窗口实时上报流语自身当前获焦的 GPUI 输入框槽位编号（0 表示未聚焦任何输入框）
    pub fn self_focused_input_slot(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.self_focused_input_slot)
    }

    /// 受锁保护地仅将文本留存到剪贴板，等待在途粘贴消化完毕并递增 seq 使过往自动还原定时器全部失效
    pub fn save_to_clipboard_only(&self, text: &str) -> bool {
        if text.is_empty() {
            return false;
        }
        #[cfg(not(windows))]
        {
            true
        }
        #[cfg(windows)]
        {
            let mut st = self.lock.lock();
            st.wait_paste_settle_gap();
            st.pending_restore = None;
            self.seq.fetch_add(1, Ordering::SeqCst);
            set_clipboard_text(text)
        }
    }

    /// 供流式模式在首次原地打字前检查目标窗口的三档可编辑性（拦截明确非输入目标，同时识别黑盒目标以便收尾补齐剪贴板兜底）
    pub fn probe_target_editability(&self, hwnd: isize) -> TargetEditability {
        #[cfg(windows)]
        {
            match probe_focus_editability(hwnd, &self.self_focused_input_slot) {
                FocusProbe::Editable { .. } => TargetEditability::Editable,
                FocusProbe::NotEditable => TargetEditability::NotEditable,
                FocusProbe::Unknown => TargetEditability::Unknown,
            }
        }
        #[cfg(not(windows))]
        {
            let _ = hwnd;
            TargetEditability::Editable
        }
    }

    pub fn apply_incremental_diff(
        &self,
        del_count: usize,
        add_text: &str,
        expected_hwnd: isize,
        restore_clipboard: bool,
        restore_delay_ms: u64,
    ) -> bool {
        if del_count == 0 && add_text.is_empty() {
            return true;
        }
        #[cfg(not(windows))]
        {
            let _ = (expected_hwnd, restore_clipboard, restore_delay_ms);
            return true;
        }
        #[cfg(windows)]
        {
            let has_newline = add_text.contains('\n') || add_text.contains('\r');
            if !has_newline {
                let _g = self.lock.lock();
                if expected_hwnd != 0 && get_foreground_hwnd() != expected_hwnd {
                    return false;
                }
                if del_count > 0 {
                    release_pressed_modifiers(&[
                        VK_RSHIFT,
                        VK_LSHIFT,
                        VK_RCONTROL,
                        VK_LCONTROL,
                        VK_RMENU,
                        VK_LMENU,
                    ]);
                    thread::sleep(Duration::from_millis(4));
                    send_backspaces(del_count);
                    if !add_text.is_empty() {
                        thread::sleep(Duration::from_millis(6));
                    }
                }
                if !add_text.is_empty() {
                    send_unicode_typing(add_text);
                }
                return true;
            }

            let (current_seq, previous_clip) = {
                let mut st = self.lock.lock();
                if expected_hwnd != 0 && get_foreground_hwnd() != expected_hwnd {
                    return false;
                }
                if del_count > 0 {
                    release_pressed_modifiers(&[
                        VK_RSHIFT,
                        VK_LSHIFT,
                        VK_RCONTROL,
                        VK_LCONTROL,
                        VK_RMENU,
                        VK_LMENU,
                    ]);
                    thread::sleep(Duration::from_millis(4));
                    send_backspaces(del_count);
                    thread::sleep(Duration::from_millis(8));
                }
                st.wait_paste_settle_gap();
                let seq = self.seq.fetch_add(1, Ordering::SeqCst) + 1;
                let prev = st.capture_previous_for_chain(
                    restore_clipboard,
                    read_clipboard_state,
                    get_clipboard_text,
                );
                if !set_clipboard_text(add_text) {
                    let single_line = add_text.replace("\r\n", " ").replace(['\n', '\r'], " ");
                    send_unicode_typing(&single_line);
                    return true;
                }
                thread::sleep(Duration::from_millis(20));
                send_ctrl_v();
                st.last_ctrl_v_at = Some(Instant::now());
                if restore_clipboard && !matches!(prev, ClipboardRead::OpenFailed) {
                    st.pending_restore = Some((prev.clone(), add_text.to_string()));
                }
                (seq, prev)
            };

            self.spawn_clipboard_restore(
                restore_clipboard,
                previous_clip,
                add_text.to_string(),
                current_seq,
                restore_delay_ms,
            );
            true
        }
    }

    /// 常规直接投递（供快捷键重贴上次文本等显式粘贴场景调用）
    pub fn inject(
        &self,
        text: &str,
        method: &str,
        restore_clipboard: bool,
        restore_delay_ms: u64,
    ) -> bool {
        matches!(
            self.inject_smart(text, method, restore_clipboard, false, restore_delay_ms),
            InjectOutcome::Injected | InjectOutcome::InjectedAndKeptInClipboard
        )
    }

    /// 三档防丢字智能投递：
    /// - 明确 `NotEditable`：不乱发粘贴，直接加锁并递增 seq 留存剪贴板；
    /// - 典型 `Editable`：尝试输入，若可确认成功则按配置还原原剪贴板（不污染剪贴板）；若经典框轮询确认未写入则保留剪贴板；
    /// - 不确定 `Unknown`（黑盒游戏、远程桌面、自绘窗口等）：照常尝试输入，同时保留剪贴板兜底不还原。
    pub fn inject_smart(
        &self,
        text: &str,
        method: &str,
        restore_clipboard: bool,
        save_to_clipboard_on_no_input: bool,
        restore_delay_ms: u64,
    ) -> InjectOutcome {
        if text.is_empty() {
            return InjectOutcome::Failed;
        }
        #[cfg(not(windows))]
        {
            let _ = (
                method,
                restore_clipboard,
                save_to_clipboard_on_no_input,
                restore_delay_ms,
            );
            return InjectOutcome::Injected;
        }
        #[cfg(windows)]
        {
            let cur_hwnd = get_foreground_hwnd();
            let mut verify_snapshot: Option<(u32, String)> = None;
            let mut keep_in_clipboard_for_unknown = false;

            if save_to_clipboard_on_no_input {
                match probe_focus_editability(cur_hwnd, &self.self_focused_input_slot) {
                    FocusProbe::NotEditable => {
                        return if self.save_to_clipboard_only(text) {
                            InjectOutcome::SavedToClipboardOnly
                        } else {
                            InjectOutcome::Failed
                        };
                    }
                    FocusProbe::Editable {
                        verify_before_value,
                    } => {
                        if let Some(val) = verify_before_value {
                            let mut pid: u32 = 0;
                            unsafe {
                                GetWindowThreadProcessId(cur_hwnd as HWND, &mut pid);
                            }
                            if pid != 0 {
                                verify_snapshot = Some((pid, val));
                            }
                        }
                    }
                    FocusProbe::Unknown => {
                        // 无法典型确认是否真吃进的黑盒窗口：照常尝试输入，但保留结果在剪贴板兜底不还原
                        keep_in_clipboard_for_unknown = true;
                    }
                }
            }

            if method == "typing" && !text.contains('\n') && !text.contains('\r') {
                {
                    let _g = self.lock.lock();
                    send_unicode_typing(text);
                }
                if save_to_clipboard_on_no_input {
                    if keep_in_clipboard_for_unknown {
                        return if self.save_to_clipboard_only(text) {
                            InjectOutcome::InjectedAndKeptInClipboard
                        } else {
                            InjectOutcome::Injected
                        };
                    }
                    if let Some((pid, before_val)) = verify_snapshot {
                        if !confirm_classic_value_changed(pid, &before_val) {
                            return if self.save_to_clipboard_only(text) {
                                InjectOutcome::SavedToClipboardOnly
                            } else {
                                InjectOutcome::Failed
                            };
                        }
                    }
                }
                return InjectOutcome::Injected;
            }

            let (current_seq, previous_clip, fell_back_to_typing) = {
                let mut st = self.lock.lock();
                st.wait_paste_settle_gap();
                let seq = self.seq.fetch_add(1, Ordering::SeqCst) + 1;
                let want_restore = restore_clipboard && !keep_in_clipboard_for_unknown;
                let prev = st.capture_previous_for_chain(
                    want_restore,
                    read_clipboard_state,
                    get_clipboard_text,
                );
                if !set_clipboard_text(text) {
                    let single_line = text.replace("\r\n", " ").replace(['\n', '\r'], " ");
                    send_unicode_typing(&single_line);
                    (seq, prev, true)
                } else {
                    thread::sleep(Duration::from_millis(20));
                    send_ctrl_v();
                    st.last_ctrl_v_at = Some(Instant::now());
                    if want_restore && !matches!(prev, ClipboardRead::OpenFailed) {
                        st.pending_restore = Some((prev.clone(), text.to_string()));
                    }
                    (seq, prev, false)
                }
            };

            if fell_back_to_typing {
                return InjectOutcome::Injected;
            }

            if keep_in_clipboard_for_unknown {
                // 黑盒场景：已尝试发 Ctrl + V，且跳过自动还原，把文本安全留在剪贴板兜底
                return InjectOutcome::InjectedAndKeptInClipboard;
            }

            // 仅对经典非 Chrome 单行原生框执行短轮询事后核验；确认未写入则跳过还原留存剪贴板并清除挂起还原快照
            if save_to_clipboard_on_no_input {
                if let Some((pid, before_val)) = verify_snapshot {
                    if !confirm_classic_value_changed(pid, &before_val) {
                        let mut st = self.lock.lock();
                        if self.seq.load(Ordering::SeqCst) == current_seq {
                            st.pending_restore = None;
                        }
                        return InjectOutcome::SavedToClipboardOnly;
                    }
                }
            }

            // 典型确认已正常进框：按设置延迟还原原剪贴板，绝不把听写内容遗留在剪贴板里
            self.spawn_clipboard_restore(
                restore_clipboard,
                previous_clip,
                text.to_string(),
                current_seq,
                restore_delay_ms,
            );
            InjectOutcome::Injected
        }
    }

    #[cfg(windows)]
    fn spawn_clipboard_restore(
        &self,
        restore_clipboard: bool,
        previous_clip: ClipboardRead,
        injected_text: String,
        current_seq: u64,
        restore_delay_ms: u64,
    ) {
        if !restore_clipboard {
            return;
        }
        if matches!(previous_clip, ClipboardRead::OpenFailed) {
            // 粘贴前未能打开剪贴板时原状态未知，绝不盲目清空
            return;
        }
        let lock = Arc::clone(&self.lock);
        let seq = Arc::clone(&self.seq);
        let delay = restore_delay_ms.clamp(120, 4000);
        thread::spawn(move || {
            thread::sleep(Duration::from_millis(delay));
            let mut st = lock.lock();
            if seq.load(Ordering::SeqCst) != current_seq {
                return;
            }
            st.pending_restore = None;
            if let Some(cur) = get_clipboard_text() {
                if cur == injected_text {
                    match previous_clip {
                        ClipboardRead::Text(prev) => {
                            if prev != injected_text {
                                let _ = set_clipboard_text(&prev);
                            }
                        }
                        ClipboardRead::EmptyOrNonText => {
                            // 原剪贴板确认原本为空或非文本格式时清空刚借用的听写文本，确保典型确认进框后绝不遗留听写结果
                            let _ = clear_clipboard_contents();
                        }
                        ClipboardRead::OpenFailed => {}
                    }
                }
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_incremental_diff() {
        assert_eq!(
            compute_incremental_diff("你好世界", "你好新世界"),
            (2, "新世界".to_string())
        );
        assert_eq!(compute_incremental_diff("abc", "abc"), (0, "".to_string()));
        assert_eq!(compute_incremental_diff("", "hello"), (0, "hello".to_string()));
        assert_eq!(compute_incremental_diff("hello", ""), (5, "".to_string()));
    }

    #[test]
    fn test_shell_and_terminal_classifiers() {
        assert!(is_shell_non_input_class("Progman"));
        assert!(is_shell_non_input_class("Shell_TrayWnd"));
        assert!(is_shell_non_input_class("WorkerW"));
        assert!(!is_shell_non_input_class("Chrome_WidgetWin_1"));

        assert!(is_shell_container_process("explorer.exe"));
        assert!(!is_shell_container_process("zed.exe"));
        assert!(!is_shell_container_process("mstsc.exe"));

        assert!(is_terminal_process("WindowsTerminal.exe"));
        assert!(is_terminal_process("pwsh.exe"));
        assert!(!is_terminal_process("explorer.exe"));

        assert!(is_classic_edit_class("Edit"));
        assert!(is_classic_edit_class("RichEditD2DPT"));
        assert!(!is_classic_edit_class("SysListView32"));
    }

    #[cfg(windows)]
    #[test]
    fn test_clipboard_chain_preserves_original_and_respects_manual_copy() {
        let mut st = ClipboardSessionState::default();

        // 1. 第 1 句粘贴捕获用户真实原剪贴板
        let orig = st.capture_previous_for_chain(
            true,
            || ClipboardRead::Text("用户真实原剪贴板".into()),
            || None,
        );
        assert_eq!(orig, ClipboardRead::Text("用户真实原剪贴板".into()));
        st.pending_restore = Some((orig, "第一句听写".into()));

        // 2. 第 2 句紧随其后背靠背排空，此时系统剪贴板仍停留在“第一句听写”：必须沿用“用户真实原剪贴板”而非误把“第一句听写”当原剪贴板
        let chained = st.capture_previous_for_chain(
            true,
            || ClipboardRead::Text("第一句听写".into()),
            || Some("第一句听写".into()),
        );
        assert_eq!(chained, ClipboardRead::Text("用户真实原剪贴板".into()));
        st.pending_restore = Some((chained, "第二句听写".into()));

        // 3. 若两句间隙中用户手动复制了全新内容，必须尊重用户新复制的内容而非恢复过期旧快照
        let manual = st.capture_previous_for_chain(
            true,
            || ClipboardRead::Text("用户刚手复制的代码".into()),
            || Some("用户刚手复制的代码".into()),
        );
        assert_eq!(manual, ClipboardRead::Text("用户刚手复制的代码".into()));
        st.pending_restore = Some((manual, "第三句听写".into()));

        // 4. 若当前句为黑盒 Unknown 或关闭还原，清空挂起快照且返回 OpenFailed
        let skipped = st.capture_previous_for_chain(
            false,
            || ClipboardRead::Text("不应读取".into()),
            || Some("第三句听写".into()),
        );
        assert_eq!(skipped, ClipboardRead::OpenFailed);
        assert!(st.pending_restore.is_none());
    }
}
