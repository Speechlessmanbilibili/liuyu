//! Windows 前台窗口上下文感知路由器（毫秒级识别 AI 环境与情景模式）。
//!
//! 直接使用原生 Win32 QueryFullProcessImageNameW 读取当前焦点进程名（耗时 < 0.1 ms），
//! 桌面 AI 工具走白名单，网页端仅在浏览器进程中按 ASCII 词边界或中文子串匹配关键词，
//! 杜绝把微信讨论群或 Word 文档误判为 AI 环境，也不把 poetry 或 manuscript 误命中 poe 或 manus。

use std::path::Path;

use crate::config::{LiuyuConfig, ProfileConfig};

const BROWSER_PROCESSES: &[&str] = &[
    "chrome.exe",
    "msedge.exe",
    "firefox.exe",
    "brave.exe",
    "arc.exe",
    "ego.exe",
    "ego-lite.exe",
    "ego-browser.exe",
    "vivaldi.exe",
    "opera.exe",
    "chromium.exe",
    "zen.exe",
];

/// 已知命令行终端进程单源白名单：
/// 1. 供场景路由器识别纯终端（默认排除语义 LaTeX，避免在 Shell 中误输出美元符号）；
/// 2. 供文本注入器复用，确保 GPU 自绘终端即便 UIA 焦点上报为 Pane/Window 仍视为典型可输入目标。
const TERMINAL_PROCESSES: &[&str] = &[
    "windowsterminal.exe",
    "wt.exe",
    "pwsh.exe",
    "powershell.exe",
    "cmd.exe",
    "conhost.exe",
    "wezterm-gui.exe",
    "wezterm.exe",
    "alacritty.exe",
    "mintty.exe",
    "hyper.exe",
    "tabby.exe",
    "kitty.exe",
    "rio.exe",
    "warp.exe",
    "conemu.exe",
    "conemu64.exe",
    "cmder.exe",
    "windterm.exe",
    "waveterm.exe",
    "putty.exe",
    "xshell.exe",
    "mobaxterm.exe",
    "ghostty.exe",
];

const TITLE_SITE_HINTS: &[(&str, &str)] = &[
    ("github", "github.com"),
    ("gitlab", "gitlab.com"),
    ("gmail", "mail.google.com"),
    ("qq邮箱", "mail.qq.com"),
    ("outlook", "outlook.office.com"),
];

#[derive(Clone, Debug, Default)]
pub struct ForegroundContext {
    pub process_name: String,
    pub window_title: String,
    pub is_browser: bool,
    pub matched_site: String,
    pub profile_id: String,
    pub profile_name: String,
    pub route_reason: String,
    pub is_agent_context: bool,
    pub is_terminal_app: bool,
    pub agent_match_reason: String,
}

fn is_browser_proc(proc_low: &str) -> bool {
    BROWSER_PROCESSES.iter().any(|&b| b == proc_low)
}

/// 判断进程名是否属于纯命令行终端（忽略大小写与首尾空白）
pub fn is_terminal_proc(proc_name: &str) -> bool {
    let low = proc_name.trim().to_ascii_lowercase();
    !low.is_empty() && TERMINAL_PROCESSES.iter().any(|&t| t == low)
}

/// 纯 ASCII 关键词按词边界精确匹配，避免“poe”误命中“poetry/poem”或“manus”误命中“manuscript”
fn contains_ascii_word_boundary(haystack_low: &str, needle_low: &str) -> bool {
    let bytes = haystack_low.as_bytes();
    let n_len = needle_low.len();
    if n_len == 0 || n_len > bytes.len() {
        return false;
    }
    let mut start = 0;
    while let Some(rel) = haystack_low[start..].find(needle_low) {
        let idx = start + rel;
        let left_ok = idx == 0 || !bytes[idx - 1].is_ascii_alphanumeric();
        let right_idx = idx + n_len;
        let right_ok = right_idx == bytes.len() || !bytes[right_idx].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        start = idx + 1;
    }
    false
}

/// 判断给定前台进程与窗口标题是否属于 AI 协作与编程环境
pub fn detect_agent_context(
    process_name: &str,
    window_title: &str,
    config: &LiuyuConfig,
) -> (bool, String) {
    let proc_low = process_name.trim().to_ascii_lowercase();
    if !proc_low.is_empty() {
        for app in &config.agent_apps {
            let clean = app.trim().to_ascii_lowercase();
            if !clean.is_empty() && clean == proc_low {
                return (true, format!("agent_app:{proc_low}"));
            }
        }
    }

    if is_browser_proc(&proc_low) && !window_title.is_empty() {
        let title_low = window_title.to_lowercase();
        for kw in &config.agent_title_keywords {
            let kw_clean = kw.trim().to_lowercase();
            if kw_clean.is_empty() {
                continue;
            }
            if kw_clean.is_ascii() {
                if contains_ascii_word_boundary(&title_low, &kw_clean) {
                    return (true, format!("agent_web:{kw_clean}"));
                }
            } else if title_low.contains(&kw_clean) {
                return (true, format!("agent_web:{kw_clean}"));
            }
        }
    }

    (false, String::new())
}

/// 获取当前 Windows 前台窗口句柄、进程名（小写）与标题（耗时 < 0.1 ms）
#[cfg(windows)]
pub fn get_foreground_app_info() -> (isize, String, String) {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{
        OpenProcess, QueryFullProcessImageNameW, PROCESS_QUERY_LIMITED_INFORMATION,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetForegroundWindow, GetWindowTextLengthW, GetWindowTextW, GetWindowThreadProcessId,
    };

    unsafe {
        let hwnd = GetForegroundWindow();
        if hwnd.is_null() {
            return (0, String::new(), String::new());
        }

        let len = GetWindowTextLengthW(hwnd);
        let title = if len > 0 {
            let mut buf = vec![0u16; (len as usize) + 1];
            let got = GetWindowTextW(hwnd, buf.as_mut_ptr(), buf.len() as i32);
            if got > 0 {
                String::from_utf16_lossy(&buf[..got as usize])
                    .trim()
                    .to_string()
            } else {
                String::new()
            }
        } else {
            String::new()
        };

        let mut pid: u32 = 0;
        GetWindowThreadProcessId(hwnd, &mut pid);
        let mut proc_name = String::new();
        if pid != 0 {
            let hproc = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
            if !hproc.is_null() {
                let mut path_buf = [0u16; 512];
                let mut path_len = path_buf.len() as u32;
                if QueryFullProcessImageNameW(hproc, 0, path_buf.as_mut_ptr(), &mut path_len) != 0
                    && path_len > 0
                {
                    let full = String::from_utf16_lossy(&path_buf[..path_len as usize]);
                    if let Some(file_name) = Path::new(&full).file_name() {
                        proc_name = file_name.to_string_lossy().to_ascii_lowercase();
                    }
                }
                CloseHandle(hproc);
            }
        }

        (hwnd as isize, proc_name, title)
    }
}

#[cfg(not(windows))]
pub fn get_foreground_app_info() -> (isize, String, String) {
    (0, String::new(), String::new())
}

pub fn resolve_context_profile(config: &LiuyuConfig) -> (isize, ProfileConfig, ForegroundContext) {
    let (hwnd, proc_name, title) = get_foreground_app_info();
    let is_browser = is_browser_proc(&proc_name);
    let mut matched_site = String::new();
    let mut chosen_id = config.default_profile_id.clone();
    let mut reason = "default".to_string();

    if config.auto_switch_profile {
        if is_browser && !title.is_empty() {
            let title_low = title.to_lowercase();
            for (domain, prof_id) in &config.site_profile_map {
                if title_low.contains(&domain.to_lowercase()) {
                    matched_site = domain.clone();
                    chosen_id = prof_id.clone();
                    reason = format!("site:{domain}");
                    break;
                }
            }
            if matched_site.is_empty() {
                for &(kw, domain) in TITLE_SITE_HINTS {
                    if title_low.contains(kw) {
                        if let Some(prof_id) = config.site_profile_map.get(domain) {
                            matched_site = domain.to_string();
                            chosen_id = prof_id.clone();
                            reason = format!("site_hint:{domain}");
                            break;
                        }
                    }
                }
            }
        }
        if reason == "default" && !proc_name.is_empty() {
            for (app, prof_id) in &config.app_profile_map {
                if app.eq_ignore_ascii_case(&proc_name) {
                    chosen_id = prof_id.clone();
                    reason = format!("app:{proc_name}");
                    break;
                }
            }
        }
    }

    let (is_agent, agent_reason) = detect_agent_context(&proc_name, &title, config);
    let is_terminal = is_terminal_proc(&proc_name);
    let profile = config.get_profile(&chosen_id);
    let title_short: String = title.chars().take(80).collect();

    let ctx = ForegroundContext {
        process_name: proc_name,
        window_title: title_short,
        is_browser,
        matched_site,
        profile_id: profile.id.clone(),
        profile_name: profile.name.clone(),
        route_reason: reason,
        is_agent_context: is_agent,
        is_terminal_app: is_terminal,
        agent_match_reason: agent_reason,
    };
    (hwnd, profile, ctx)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_agent_detection_word_boundary() {
        let cfg = LiuyuConfig::default();
        assert!(detect_agent_context("antigravity.exe", "Antigravity", &cfg).0);
        assert!(detect_agent_context("cursor.exe", "main.rs - Cursor", &cfg).0);
        assert!(detect_agent_context("ego-lite.exe", "ChatGPT - Ego", &cfg).0);
        assert!(detect_agent_context("chrome.exe", "Poe - Fast AI Chat", &cfg).0);

        assert!(!detect_agent_context("chrome.exe", "English Poetry Collection", &cfg).0);
        assert!(!detect_agent_context("msedge.exe", "Academic Manuscript Draft", &cfg).0);
        assert!(!detect_agent_context("weixin.exe", "Claude 讨论群", &cfg).0);
        assert!(!detect_agent_context("winword.exe", "Antigravity 方案.docx", &cfg).0);
    }

    #[test]
    fn test_terminal_process_exclusion_for_latex() {
        assert!(is_terminal_proc("pwsh.exe"));
        assert!(is_terminal_proc("WindowsTerminal.exe"));
        assert!(is_terminal_proc("wt.exe"));
        assert!(is_terminal_proc("CMD.EXE"));
        assert!(is_terminal_proc("wezterm-gui.exe"));
        assert!(is_terminal_proc("alacritty.exe"));
        assert!(is_terminal_proc("tabby.exe"));
        assert!(is_terminal_proc("warp.exe"));
        assert!(is_terminal_proc("ghostty.exe"));
        assert!(is_terminal_proc("ConEmu64.exe"));

        assert!(!is_terminal_proc("antigravity.exe"));
        assert!(!is_terminal_proc("cursor.exe"));
        assert!(!is_terminal_proc("code.exe"));
        assert!(!is_terminal_proc("chrome.exe"));
        assert!(!is_terminal_proc(""));
    }
}
