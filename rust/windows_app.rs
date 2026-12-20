//! Windows 桌面原生集成模块：单实例锁、UTF-16 注册表自启、悬浮窗 Win32 透传样式、系统托盘与柔和提示音。

use std::f32::consts::PI;
use std::path::PathBuf;
use std::sync::OnceLock;

use parking_lot::Mutex;
use tray_icon::menu::{Menu, MenuEvent, MenuItem};
use tray_icon::{Icon, MouseButton, MouseButtonState, TrayIcon, TrayIconBuilder, TrayIconEvent};

#[cfg(windows)]
use windows_sys::Win32::Foundation::{
    CloseHandle, GetLastError, BOOL, ERROR_ALREADY_EXISTS, HANDLE, HWND, LPARAM, POINT, RECT,
};
#[cfg(windows)]
use windows_sys::Win32::Graphics::Dwm::DwmSetWindowAttribute;
#[cfg(windows)]
use windows_sys::Win32::Graphics::Gdi::{
    GetMonitorInfoW, MonitorFromPoint, MonitorFromWindow, MONITORINFO, MONITOR_DEFAULTTONEAREST,
    MONITOR_DEFAULTTOPRIMARY,
};
#[cfg(windows)]
use windows_sys::Win32::Media::Audio::{PlaySoundW, SND_ASYNC, SND_MEMORY, SND_NODEFAULT};
#[cfg(windows)]
use windows_sys::Win32::System::Registry::{
    RegCloseKey, RegCreateKeyExW, RegDeleteValueW, RegOpenKeyExW, RegQueryValueExW,
    RegSetValueExW, HKEY, HKEY_CURRENT_USER, KEY_READ, KEY_SET_VALUE, REG_EXPAND_SZ,
    REG_OPTION_NON_VOLATILE, REG_SZ,
};
#[cfg(windows)]
use windows_sys::Win32::System::Threading::{
    CreateMutexW, OpenProcess, QueryFullProcessImageNameW, PROCESS_QUERY_LIMITED_INFORMATION,
};
#[cfg(windows)]
use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
#[cfg(windows)]
use windows_sys::Win32::UI::HiDpi::{GetDpiForMonitor, GetDpiForWindow, MDT_EFFECTIVE_DPI};
#[cfg(windows)]
use windows_sys::Win32::UI::WindowsAndMessaging::{
    EnumWindows, GetCursorPos, GetForegroundWindow, GetWindowLongPtrW, GetWindowRect,
    GetWindowTextW, GetWindowThreadProcessId, IsIconic, SetForegroundWindow,
    SetLayeredWindowAttributes, SetWindowLongPtrW, SetWindowPos, ShowWindow, GWL_EXSTYLE,
    GWL_STYLE, HWND_TOPMOST, LWA_ALPHA, SWP_FRAMECHANGED, SWP_HIDEWINDOW, SWP_NOACTIVATE,
    SWP_NOMOVE, SWP_NOSIZE, SWP_NOZORDER, SWP_SHOWWINDOW, SW_RESTORE, SW_SHOW, WS_EX_APPWINDOW,
    WS_EX_LAYERED, WS_EX_NOACTIVATE, WS_EX_NOREDIRECTIONBITMAP, WS_EX_TOOLWINDOW, WS_EX_TOPMOST,
    WS_EX_TRANSPARENT, WS_POPUP, WS_VISIBLE,
};

const SINGLE_INSTANCE_MUTEX: &str = "Local\\LiuyuVoiceDesktopSingleInstance";
const RUN_SUBKEY: &str = "Software\\Microsoft\\Windows\\CurrentVersion\\Run";
const STARTUP_APPROVED_SUBKEY: &str =
    "Software\\Microsoft\\Windows\\CurrentVersion\\Explorer\\StartupApproved\\Run";
const AUTOSTART_VALUE_NAME: &str = "Liuyu";

/// 编译期嵌入图标字节，确保单文件 liuyu.exe 脱离源码目录依然拥有完整系统托盘图标
const EMBEDDED_ICO_BYTES: &[u8] = include_bytes!("../assets/icon.ico");

#[cfg(windows)]
fn to_wide_null(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// 单实例互斥锁守卫；持有期间保障系统中仅运行一个流语主进程
pub struct SingleInstanceGuard {
    #[cfg(windows)]
    handle: HANDLE,
}

#[cfg(windows)]
unsafe impl Send for SingleInstanceGuard {}
#[cfg(windows)]
unsafe impl Sync for SingleInstanceGuard {}

impl Drop for SingleInstanceGuard {
    fn drop(&mut self) {
        #[cfg(windows)]
        if !self.handle.is_null() {
            unsafe {
                CloseHandle(self.handle);
            }
        }
    }
}

/// 尝试获取单实例锁；若已有流语在运行，精准唤醒既有主窗并返回 None
pub fn acquire_single_instance_or_focus() -> Option<SingleInstanceGuard> {
    #[cfg(windows)]
    unsafe {
        let name = to_wide_null(SINGLE_INSTANCE_MUTEX);
        let handle = CreateMutexW(std::ptr::null(), 0, name.as_ptr());
        if handle.is_null() {
            return Some(SingleInstanceGuard {
                handle: std::ptr::null_mut(),
            });
        }
        if GetLastError() == ERROR_ALREADY_EXISTS {
            CloseHandle(handle);
            focus_existing_liuyu_window();
            return None;
        }
        Some(SingleInstanceGuard { handle })
    }
    #[cfg(not(windows))]
    {
        Some(SingleInstanceGuard {})
    }
}

#[cfg(windows)]
struct FocusSearchCtx {
    self_exe_lower: String,
    self_pid: u32,
    found_hwnd: HWND,
}

#[cfg(windows)]
unsafe extern "system" fn enum_find_liuyu_window(hwnd: HWND, lparam: LPARAM) -> BOOL {
    let ctx = unsafe { &mut *(lparam as *mut FocusSearchCtx) };
    let mut pid: u32 = 0;
    unsafe { GetWindowThreadProcessId(hwnd, &mut pid) };
    if pid == 0 || pid == ctx.self_pid {
        return 1;
    }

    let mut title_buf = [0u16; 256];
    let title_len = unsafe { GetWindowTextW(hwnd, title_buf.as_mut_ptr(), title_buf.len() as i32) };
    if title_len <= 0 {
        return 1;
    }
    let title = String::from_utf16_lossy(&title_buf[..title_len as usize]);
    if !title.contains("流语") {
        return 1;
    }

    // 精确核验目标窗口所属可执行文件为 liuyu.exe，避免误命中标题同样叫“流语”的文件夹窗口
    let hproc = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
    if hproc.is_null() {
        return 1;
    }
    let mut path_buf = [0u16; 1024];
    let mut path_len = path_buf.len() as u32;
    let ok = unsafe { QueryFullProcessImageNameW(hproc, 0, path_buf.as_mut_ptr(), &mut path_len) };
    unsafe { CloseHandle(hproc) };
    if ok == 0 || path_len == 0 {
        return 1;
    }

    let exe_path = String::from_utf16_lossy(&path_buf[..path_len as usize]).to_ascii_lowercase();
    let is_liuyu = exe_path == ctx.self_exe_lower || exe_path.ends_with("\\liuyu.exe");
    if is_liuyu {
        ctx.found_hwnd = hwnd;
        return 0;
    }
    1
}

#[cfg(windows)]
pub fn focus_existing_liuyu_window() {
    let self_exe = std::env::current_exe()
        .unwrap_or_else(|_| PathBuf::from("liuyu.exe"))
        .to_string_lossy()
        .to_ascii_lowercase();
    let mut ctx = FocusSearchCtx {
        self_exe_lower: self_exe,
        self_pid: std::process::id(),
        found_hwnd: std::ptr::null_mut(),
    };
    unsafe {
        EnumWindows(
            Some(enum_find_liuyu_window),
            &mut ctx as *mut FocusSearchCtx as LPARAM,
        );
        if !ctx.found_hwnd.is_null() {
            if IsIconic(ctx.found_hwnd) != 0 {
                ShowWindow(ctx.found_hwnd, SW_RESTORE);
            } else {
                ShowWindow(ctx.found_hwnd, SW_SHOW);
            }
            SetForegroundWindow(ctx.found_hwnd);
        }
    }
}

/// 查询当前用户开机自启注册表项是否已启用并指向本可执行文件
pub fn query_autostart_enabled() -> bool {
    #[cfg(windows)]
    unsafe {
        let subkey = to_wide_null(RUN_SUBKEY);
        let value_name = to_wide_null(AUTOSTART_VALUE_NAME);
        let mut hkey: HKEY = std::ptr::null_mut();
        if RegOpenKeyExW(HKEY_CURRENT_USER, subkey.as_ptr(), 0, KEY_READ, &mut hkey) != 0 {
            return false;
        }
        let mut reg_type: u32 = 0;
        let mut byte_len: u32 = 0;
        let status = RegQueryValueExW(
            hkey,
            value_name.as_ptr(),
            std::ptr::null_mut(),
            &mut reg_type,
            std::ptr::null_mut(),
            &mut byte_len,
        );
        if status != 0 || byte_len < 2 || (reg_type != REG_SZ && reg_type != REG_EXPAND_SZ) {
            RegCloseKey(hkey);
            return false;
        }
        let mut buf = vec![0u16; (byte_len as usize / 2) + 1];
        let status2 = RegQueryValueExW(
            hkey,
            value_name.as_ptr(),
            std::ptr::null_mut(),
            &mut reg_type,
            buf.as_mut_ptr() as *mut u8,
            &mut byte_len,
        );
        RegCloseKey(hkey);
        if status2 != 0 {
            return false;
        }
        let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
        let val = String::from_utf16_lossy(&buf[..end]).trim().to_string();
        let Ok(cur_exe) = std::env::current_exe() else {
            return !val.is_empty();
        };
        let exe_str = cur_exe.to_string_lossy().to_ascii_lowercase();
        let val_lower = val.to_ascii_lowercase();
        if !val_lower.contains(&exe_str) {
            return false;
        }
        // 同步核对任务管理器 StartupApproved\Run 禁用状态（首字节奇数如 0x03 表示已被用户禁用）
        let approved_subkey = to_wide_null(STARTUP_APPROVED_SUBKEY);
        let mut h_approved: HKEY = std::ptr::null_mut();
        if RegOpenKeyExW(
            HKEY_CURRENT_USER,
            approved_subkey.as_ptr(),
            0,
            KEY_READ,
            &mut h_approved,
        ) == 0
        {
            let mut app_type: u32 = 0;
            let mut app_buf = [0u8; 32];
            let mut app_len = app_buf.len() as u32;
            let st = RegQueryValueExW(
                h_approved,
                value_name.as_ptr(),
                std::ptr::null_mut(),
                &mut app_type,
                app_buf.as_mut_ptr(),
                &mut app_len,
            );
            RegCloseKey(h_approved);
            if st == 0 && app_len >= 1 && (app_buf[0] & 0x01) != 0 {
                return false;
            }
        }
        true
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// 写入或删除 HKCU 开机自启注册表项，并清理任务管理器 StartupApproved 禁用缓存
pub fn apply_autostart_enabled(enabled: bool) -> Result<(), String> {
    #[cfg(windows)]
    unsafe {
        // 先获取当前 exe 路径再打开注册表句柄，杜绝提前返回导致的 HKEY 句柄泄漏
        let exe_cmd_wide = if enabled {
            let exe = std::env::current_exe().map_err(|e| format!("获取程序路径失败：{}", e))?;
            let cmd = format!("\"{}\" --autostart", exe.to_string_lossy());
            Some(to_wide_null(&cmd))
        } else {
            None
        };

        let subkey = to_wide_null(RUN_SUBKEY);
        let value_name = to_wide_null(AUTOSTART_VALUE_NAME);
        let mut hkey: HKEY = std::ptr::null_mut();
        let rc = RegCreateKeyExW(
            HKEY_CURRENT_USER,
            subkey.as_ptr(),
            0,
            std::ptr::null_mut(),
            REG_OPTION_NON_VOLATILE,
            KEY_SET_VALUE,
            std::ptr::null(),
            &mut hkey,
            std::ptr::null_mut(),
        );
        if rc != 0 {
            return Err(format!("打开自启注册表项失败（错误码 {}）", rc));
        }

        if let Some(wide) = exe_cmd_wide {
            let byte_len = (wide.len() * std::mem::size_of::<u16>()) as u32;
            let set_rc = RegSetValueExW(
                hkey,
                value_name.as_ptr(),
                0,
                REG_SZ,
                wide.as_ptr() as *const u8,
                byte_len,
            );
            RegCloseKey(hkey);
            if set_rc != 0 {
                return Err(format!("写入自启注册表失败（错误码 {}）", set_rc));
            }
            // 同步清除 StartupApproved 中可能存在的旧版禁用标记
            let approved_subkey = to_wide_null(STARTUP_APPROVED_SUBKEY);
            let mut h_approved: HKEY = std::ptr::null_mut();
            if RegOpenKeyExW(
                HKEY_CURRENT_USER,
                approved_subkey.as_ptr(),
                0,
                KEY_SET_VALUE,
                &mut h_approved,
            ) == 0
            {
                let _ = RegDeleteValueW(h_approved, value_name.as_ptr());
                RegCloseKey(h_approved);
            }
            Ok(())
        } else {
            let del_rc = RegDeleteValueW(hkey, value_name.as_ptr());
            RegCloseKey(hkey);
            // ERROR_FILE_NOT_FOUND(2) 说明原本就未设置，视为成功
            if del_rc == 0 || del_rc == 2 {
                Ok(())
            } else {
                Err(format!("移除自启注册表失败（错误码 {}）", del_rc))
            }
        }
    }
    #[cfg(not(windows))]
    {
        let _ = enabled;
        Ok(())
    }
}

/// 禁用 Windows 11 过时的 Accent 透明渐变底影（GPUI Transparent 默认会启用 ACCENT_ENABLE_TRANSPARENTGRADIENT，
/// 在 Win11 上会为透明窗口画一层矩形灰底；DirectComposition 本身已具备每像素硬件 Alpha 透明，禁用后背景 100% 空气般透明）
#[cfg(windows)]
unsafe fn disable_window_accent_policy(hwnd: HWND) {
    #[repr(C)]
    struct AccentPolicy {
        accent_state: u32,
        accent_flags: u32,
        gradient_color: u32,
        animation_id: u32,
    }
    #[repr(C)]
    struct WindowCompositionAttribData {
        attrib: u32,
        pv_data: *mut std::ffi::c_void,
        cb_data: usize,
    }
    type FnSetWca = unsafe extern "system" fn(HWND, *mut WindowCompositionAttribData) -> i32;

    // 缓存 SetWindowCompositionAttribute 符号指针，避免每次显隐重复查表
    static SET_WCA: OnceLock<Option<FnSetWca>> = OnceLock::new();
    let Some(set_wca) = *SET_WCA.get_or_init(|| unsafe {
        let mod_name = to_wide_null("user32.dll");
        let hmod = GetModuleHandleW(mod_name.as_ptr());
        if hmod.is_null() {
            return None;
        }
        let proc_ptr = GetProcAddress(hmod, b"SetWindowCompositionAttribute\0".as_ptr())?;
        Some(std::mem::transmute::<_, FnSetWca>(proc_ptr))
    }) else {
        return;
    };

    let mut accent = AccentPolicy {
        accent_state: 0, // ACCENT_DISABLED
        accent_flags: 0,
        gradient_color: 0,
        animation_id: 0,
    };
    let mut data = WindowCompositionAttribData {
        attrib: 19, // WCA_ACCENT_POLICY
        pv_data: &mut accent as *mut AccentPolicy as *mut std::ffi::c_void,
        cb_data: std::mem::size_of::<AccentPolicy>(),
    };
    unsafe {
        set_wca(hwnd, &mut data);
    }
}

/// 将 GPUI 顶部听写悬浮条窗口设为纯净 WS_POPUP 无框、无 DWM 系统投影/顶线、永不抢焦点、跨进程鼠标穿透与全局置顶
pub fn apply_overlay_hwnd_style(hwnd_raw: isize) {
    #[cfg(windows)]
    unsafe {
        if hwnd_raw == 0 {
            return;
        }
        let hwnd = hwnd_raw as HWND;
        // 1. 切换为纯净 WS_POPUP 样式（仅保留当前可见性位），彻底剥离默认非客户区框线
        let cur_style = GetWindowLongPtrW(hwnd, GWL_STYLE);
        let visible_bit = cur_style & (WS_VISIBLE as isize);
        SetWindowLongPtrW(hwnd, GWL_STYLE, (WS_POPUP as isize) | visible_bit);

        // 2. 叠加 WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW | WS_EX_TOPMOST
        let cur = GetWindowLongPtrW(hwnd, GWL_EXSTYLE);
        let desired = (cur & !(WS_EX_APPWINDOW as isize))
            | (WS_EX_LAYERED
                | WS_EX_NOACTIVATE
                | WS_EX_TOOLWINDOW
                | WS_EX_TOPMOST
                | WS_EX_TRANSPARENT) as isize;
        SetWindowLongPtrW(hwnd, GWL_EXSTYLE, desired);
        // 若未启用 DirectComposition（无 WS_EX_NOREDIRECTIONBITMAP），补调 SetLayeredWindowAttributes 防止窗口全透明不可见
        if (cur & (WS_EX_NOREDIRECTIONBITMAP as isize)) == 0 {
            SetLayeredWindowAttributes(hwnd, 0, 255, LWA_ALPHA);
        }

        // 3. 彻底关闭 Windows 11 DWM 非客户区渲染（消灭顶部 1 px 白线与外接矩形系统投影）并撤除 Accent 矩形底影
        let ncrp_disabled: u32 = 1; // DWMNCRP_DISABLED
        let _ = DwmSetWindowAttribute(
            hwnd,
            2, // DWMWA_NCRENDERING_POLICY
            &ncrp_disabled as *const u32 as *const _,
            std::mem::size_of::<u32>() as u32,
        );
        let no_round: u32 = 1; // DWMWCP_DONOTROUND
        let _ = DwmSetWindowAttribute(
            hwnd,
            33, // DWMWA_WINDOW_CORNER_PREFERENCE
            &no_round as *const u32 as *const _,
            std::mem::size_of::<u32>() as u32,
        );
        let no_border: u32 = 0xFFFFFFFE; // DWMWA_COLOR_NONE
        let _ = DwmSetWindowAttribute(
            hwnd,
            34, // DWMWA_BORDER_COLOR
            &no_border as *const u32 as *const _,
            std::mem::size_of::<u32>() as u32,
        );
        disable_window_accent_policy(hwnd);

        SetWindowPos(
            hwnd,
            HWND_TOPMOST,
            0,
            0,
            0,
            0,
            SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_FRAMECHANGED,
        );
    }
    #[cfg(not(windows))]
    {
        let _ = hwnd_raw;
    }
}

/// 控制悬浮条显隐（待机与退场完毕后彻底隐藏窗口，零视觉残留且不拦截点击；调用方须在释放 AppCell 借用后执行）
pub fn set_overlay_visible(hwnd_raw: isize, visible: bool) {
    #[cfg(windows)]
    unsafe {
        if hwnd_raw == 0 {
            return;
        }
        let flag = if visible {
            SWP_SHOWWINDOW
        } else {
            SWP_HIDEWINDOW
        };
        SetWindowPos(
            hwnd_raw as HWND,
            HWND_TOPMOST,
            0,
            0,
            0,
            0,
            SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | flag,
        );
    }
    #[cfg(not(windows))]
    {
        let _ = (hwnd_raw, visible);
    }
}

/// 强制主窗口标题栏保持纯浅色外观
pub fn apply_light_titlebar(hwnd_raw: isize) {
    #[cfg(windows)]
    unsafe {
        if hwnd_raw == 0 {
            return;
        }
        let light_mode: u32 = 0;
        let _ = DwmSetWindowAttribute(
            hwnd_raw as HWND,
            20, // DWMWA_USE_IMMERSIVE_DARK_MODE
            &light_mode as *const u32 as *const _,
            std::mem::size_of::<u32>() as u32,
        );
    }
    #[cfg(not(windows))]
    {
        let _ = hwnd_raw;
    }
}

/// 开机静默自启以 show: false 创建主窗口时，预先将 Win32 窗口定位到主屏工作区居中物理尺寸并保持隐藏，
/// 确保无论是系统托盘点击还是跨进程单实例唤醒，首次展示主窗口均精准居中、不会停在 CW_USEDEFAULT 原始态
pub fn prepare_hidden_main_hwnd_centered(hwnd_raw: isize, physical_w: i32, physical_h: i32) {
    #[cfg(windows)]
    unsafe {
        if hwnd_raw == 0 {
            return;
        }
        let hwnd = hwnd_raw as HWND;
        let hmon = MonitorFromPoint(POINT { x: 0, y: 0 }, MONITOR_DEFAULTTOPRIMARY);
        let mut mi: MONITORINFO = std::mem::zeroed();
        mi.cbSize = std::mem::size_of::<MONITORINFO>() as u32;
        if GetMonitorInfoW(hmon, &mut mi) == 0 {
            return;
        }
        let work = mi.rcWork;
        let work_w = (work.right - work.left).max(640);
        let work_h = (work.bottom - work.top).max(480);
        let w = physical_w.min(work_w - 40);
        let h = physical_h.min(work_h - 40);
        let x = work.left + (work_w - w) / 2;
        let y = work.top + (work_h - h) / 2;
        SetWindowPos(
            hwnd,
            std::ptr::null_mut(),
            x,
            y,
            w,
            h,
            SWP_NOZORDER | SWP_NOACTIVATE | SWP_HIDEWINDOW,
        );
    }
    #[cfg(not(windows))]
    {
        let _ = (hwnd_raw, physical_w, physical_h);
    }
}

/// 按当前焦点输入窗口所在屏幕的工作区（rcWork）与真实窗口 DPI 精准设置浮条物理尺寸并居中摆放；
/// 显式按 logical_w × logical_h 设置窗口大小，避免 show: false 启动的窗口停留在 CW_USEDEFAULT 超大尺寸，
/// 并在跨异构 DPI 屏幕移动后按新屏 DPI 自动二次校准位置与物理尺寸（须在释放 AppCell 借用后调用）。
pub fn position_overlay_hwnd(hwnd_raw: isize, position: &str, logical_w: f32, logical_h: f32) {
    #[cfg(windows)]
    unsafe {
        if hwnd_raw == 0 {
            return;
        }
        let hwnd = hwnd_raw as HWND;
        let fg = GetForegroundWindow();
        let hmon = if !fg.is_null() && fg != hwnd {
            MonitorFromWindow(fg, MONITOR_DEFAULTTONEAREST)
        } else {
            let mut cursor = POINT { x: 0, y: 0 };
            GetCursorPos(&mut cursor);
            MonitorFromPoint(cursor, MONITOR_DEFAULTTOPRIMARY)
        };
        let mut mi: MONITORINFO = std::mem::zeroed();
        mi.cbSize = std::mem::size_of::<MONITORINFO>() as u32;
        if GetMonitorInfoW(hmon, &mut mi) == 0 {
            return;
        }
        let work: RECT = mi.rcWork;
        let work_w = work.right - work.left;

        // 优先读取目标显示器有效 DPI 一步到位计算物理尺寸，失败时回退 GetDpiForWindow
        let read_monitor_scale = |mon| -> f32 {
            let mut dpi_x: u32 = 0;
            let mut dpi_y: u32 = 0;
            if GetDpiForMonitor(mon, MDT_EFFECTIVE_DPI, &mut dpi_x, &mut dpi_y) == 0 && dpi_x >= 96
            {
                return (dpi_x as f32 / 96.0).clamp(1.0, 3.0);
            }
            let dpi = GetDpiForWindow(hwnd);
            if dpi >= 96 {
                (dpi as f32 / 96.0).clamp(1.0, 3.0)
            } else {
                1.0
            }
        };
        let read_window_scale = |h: HWND| -> f32 {
            let dpi = GetDpiForWindow(h);
            if dpi >= 96 {
                (dpi as f32 / 96.0).clamp(1.0, 3.0)
            } else {
                1.0
            }
        };

        let calc_rect = |scale: f32| -> (i32, i32, i32, i32) {
            let w_px = (logical_w * scale).round() as i32;
            let h_px = (logical_h * scale).round() as i32;
            let top_margin = (12.0 * scale).round() as i32;
            let side_margin = (18.0 * scale).round() as i32;
            let bottom_margin = (22.0 * scale).round() as i32;
            let (x, y) = match position {
                "top_right" => (work.right - w_px - side_margin, work.top + top_margin),
                "bottom_center" => (
                    work.left + (work_w - w_px) / 2,
                    work.bottom - h_px - bottom_margin,
                ),
                _ => (work.left + (work_w - w_px) / 2, work.top + top_margin),
            };
            (x, y, w_px, h_px)
        };

        let scale1 = read_monitor_scale(hmon);
        let (x1, y1, w1, h1) = calc_rect(scale1);
        SetWindowPos(hwnd, HWND_TOPMOST, x1, y1, w1, h1, SWP_NOACTIVATE);

        // 跨异构 DPI 屏幕移动后，若实际窗口 DPI 或物理尺寸因 WM_DPICHANGED 有微调，再精确校准一次
        let scale2 = read_window_scale(hwnd);
        let mut rect_after = RECT {
            left: 0,
            top: 0,
            right: 0,
            bottom: 0,
        };
        let got_rect = GetWindowRect(hwnd, &mut rect_after) != 0;
        let cur_w = rect_after.right - rect_after.left;
        let cur_h = rect_after.bottom - rect_after.top;
        if (scale2 - scale1).abs() > 0.01 || (got_rect && (cur_w != w1 || cur_h != h1)) {
            let (x2, y2, w2, h2) = calc_rect(scale2);
            SetWindowPos(hwnd, HWND_TOPMOST, x2, y2, w2, h2, SWP_NOACTIVATE);
        }
    }
    #[cfg(not(windows))]
    {
        let _ = (hwnd_raw, position, logical_w, logical_h);
    }
}

/// 将指定主窗口还原显示并置前
pub fn show_and_focus_hwnd(hwnd_raw: isize) {
    #[cfg(windows)]
    unsafe {
        if hwnd_raw == 0 {
            return;
        }
        let hwnd = hwnd_raw as HWND;
        if IsIconic(hwnd) != 0 {
            ShowWindow(hwnd, SW_RESTORE);
        } else {
            ShowWindow(hwnd, SW_SHOW);
        }
        SetForegroundWindow(hwnd);
    }
    #[cfg(not(windows))]
    {
        let _ = hwnd_raw;
    }
}

/// 隐藏主窗口至系统托盘（不退出进程）
pub fn hide_hwnd(hwnd_raw: isize) {
    #[cfg(windows)]
    unsafe {
        if hwnd_raw != 0 {
            ShowWindow(hwnd_raw as HWND, 0); // SW_HIDE = 0
        }
    }
    #[cfg(not(windows))]
    {
        let _ = hwnd_raw;
    }
}

#[derive(Clone, Debug)]
pub enum TrayAction {
    OpenMain,
    QuitApp,
}

/// 系统托盘句柄守卫；必须在 UI 线程保活
pub struct SystemTrayGuard {
    _tray: TrayIcon,
}

pub fn create_system_tray(
    tx: tokio::sync::mpsc::UnboundedSender<TrayAction>,
) -> Result<SystemTrayGuard, String> {
    let icon = load_embedded_tray_icon()?;
    let menu = Menu::new();
    let item_open = MenuItem::new("打开流语", true, None);
    let item_quit = MenuItem::new("退出流语", true, None);
    let open_id = item_open.id().clone();
    let quit_id = item_quit.id().clone();
    menu.append(&item_open)
        .map_err(|e| format!("添加托盘打开项失败：{}", e))?;
    menu.append(&item_quit)
        .map_err(|e| format!("添加托盘退出项失败：{}", e))?;

    let tray = TrayIconBuilder::new()
        .with_tooltip("流语 — 本地极速语音听写")
        .with_menu(Box::new(menu))
        .with_icon(icon)
        .build()
        .map_err(|e| format!("创建系统托盘失败：{}", e))?;

    let tx_menu = tx.clone();
    MenuEvent::set_event_handler(Some(move |event: MenuEvent| {
        if event.id == open_id {
            let _ = tx_menu.send(TrayAction::OpenMain);
        } else if event.id == quit_id {
            let _ = tx_menu.send(TrayAction::QuitApp);
        }
    }));

    TrayIconEvent::set_event_handler(Some(move |event: TrayIconEvent| {
        if let TrayIconEvent::Click {
            button: MouseButton::Left,
            button_state: MouseButtonState::Up,
            ..
        } = event
        {
            let _ = tx.send(TrayAction::OpenMain);
        }
    }));

    Ok(SystemTrayGuard { _tray: tray })
}

fn load_embedded_tray_icon() -> Result<Icon, String> {
    let img = image::load_from_memory(EMBEDDED_ICO_BYTES)
        .map_err(|e| format!("解码内嵌托盘图标失败：{}", e))?
        .into_rgba8();
    let (w, h) = img.dimensions();
    Icon::from_rgba(img.into_raw(), w, h).map_err(|e| format!("构建托盘图标失败：{}", e))
}

/// 内存正弦玻璃提示音缓存（仅当用户主动开启 audio_feedback 时异步播放，绝不静音系统外放）
static CHIME_BUF: OnceLock<Mutex<Vec<u8>>> = OnceLock::new();

pub fn play_soft_chime(is_start: bool, volume: f32) {
    #[cfg(windows)]
    {
        let vol = volume.clamp(0.05, 0.8);
        let wav = synthesize_glass_chime_wav(is_start, vol);
        let store = CHIME_BUF.get_or_init(|| Mutex::new(Vec::new()));
        let mut guard = store.lock();
        // 先同步停止正在播放的异步内存波形，再释放旧缓冲，彻底杜绝 Use-After-Free
        unsafe {
            PlaySoundW(std::ptr::null(), std::ptr::null_mut(), 0);
        }
        *guard = wav;
        unsafe {
            PlaySoundW(
                guard.as_ptr() as *const u16,
                std::ptr::null_mut(),
                SND_MEMORY | SND_ASYNC | SND_NODEFAULT,
            );
        }
    }
    #[cfg(not(windows))]
    {
        let _ = (is_start, volume);
    }
}

fn synthesize_glass_chime_wav(is_start: bool, volume: f32) -> Vec<u8> {
    let sample_rate: u32 = 22_050;
    let duration_sec = 0.085f32;
    let num_samples = (sample_rate as f32 * duration_sec) as usize;
    let (f1, f2) = if is_start {
        (680.0f32, 920.0f32)
    } else {
        (780.0f32, 560.0f32)
    };

    let data_bytes = (num_samples * 2) as u32;
    let mut wav = Vec::with_capacity(44 + data_bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
    wav.extend_from_slice(&1u16.to_le_bytes()); // 单声道
    wav.extend_from_slice(&sample_rate.to_le_bytes());
    wav.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());

    for i in 0..num_samples {
        let t = i as f32 / sample_rate as f32;
        let progress = i as f32 / num_samples as f32;
        let freq = f1 + (f2 - f1) * progress;
        // 平滑淡入淡出包络，避免爆音
        let attack = (progress / 0.12).min(1.0);
        let decay = (1.0 - progress).powf(1.6);
        let env = attack * decay * volume;
        let sample = (2.0 * PI * freq * t).sin() * env;
        let pcm = (sample.clamp(-1.0, 1.0) * 32767.0) as i16;
        wav.extend_from_slice(&pcm.to_le_bytes());
    }
    wav
}
