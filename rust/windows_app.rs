//! Windows 桌面原生集成模块：单实例锁与命名事件唤醒、免管理员登录计划任务自启（兼容旧版注册表回退）、悬浮窗 Win32 透传样式、系统托盘与柔和提示音。

use std::f32::consts::PI;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::OnceLock;

use parking_lot::Mutex;
use tray_icon::menu::{Menu, MenuEvent, MenuItem};
use tray_icon::{Icon, MouseButton, MouseButtonState, TrayIcon, TrayIconBuilder, TrayIconEvent};

#[cfg(windows)]
use windows_sys::Win32::Foundation::{
    CloseHandle, GetLastError, BOOL, ERROR_ALREADY_EXISTS, HANDLE, HWND, LPARAM, POINT, RECT,
    WAIT_OBJECT_0,
};
#[cfg(windows)]
use windows_sys::Win32::Globalization::{
    MultiByteToWideChar, CP_ACP, CP_OEMCP, MB_ERR_INVALID_CHARS,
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
use windows_sys::Win32::Security::{GetTokenInformation, TokenUser, SID, TOKEN_QUERY, TOKEN_USER};
#[cfg(windows)]
use windows_sys::Win32::System::Registry::{
    RegCloseKey, RegCreateKeyExW, RegDeleteValueW, RegOpenKeyExW, RegQueryValueExW,
    RegSetValueExW, HKEY, HKEY_CURRENT_USER, KEY_READ, KEY_SET_VALUE, REG_EXPAND_SZ,
    REG_OPTION_NON_VOLATILE, REG_SZ,
};
#[cfg(windows)]
use windows_sys::Win32::System::Threading::{
    CreateEventW, CreateMutexW, GetCurrentProcess, OpenEventW, OpenProcess, OpenProcessToken,
    QueryFullProcessImageNameW, SetEvent, WaitForMultipleObjects, EVENT_MODIFY_STATE, INFINITE,
    PROCESS_QUERY_LIMITED_INFORMATION,
};
#[cfg(windows)]
use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
#[cfg(windows)]
use windows_sys::Win32::UI::HiDpi::{GetDpiForMonitor, GetDpiForWindow, MDT_EFFECTIVE_DPI};
#[cfg(windows)]
use windows_sys::Win32::UI::WindowsAndMessaging::{
    AllowSetForegroundWindow, EnumWindows, FindWindowW, GetCursorPos, GetForegroundWindow,
    GetWindowLongPtrW, GetWindowRect, GetWindowTextW, GetWindowThreadProcessId, IsIconic,
    SetForegroundWindow, SetLayeredWindowAttributes, SetWindowLongPtrW, SetWindowPos, ShowWindow,
    ASFW_ANY, GWL_EXSTYLE, GWL_STYLE, HWND_TOPMOST, LWA_ALPHA, SWP_FRAMECHANGED, SWP_HIDEWINDOW,
    SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE, SWP_SHOWWINDOW, SW_RESTORE, SW_SHOW, WS_EX_APPWINDOW,
    WS_EX_LAYERED, WS_EX_NOACTIVATE, WS_EX_NOREDIRECTIONBITMAP, WS_EX_TOOLWINDOW, WS_EX_TOPMOST,
    WS_EX_TRANSPARENT, WS_POPUP, WS_VISIBLE,
};

const SINGLE_INSTANCE_MUTEX: &str = "Local\\LiuyuVoiceDesktopSingleInstance";
const SINGLE_INSTANCE_WAKE_EVENT: &str = "Local\\LiuyuVoiceDesktopWakeEvent";
const AUTOSTART_TASK_NAME: &str = "LiuyuAutostart";
const RUN_SUBKEY: &str = "Software\\Microsoft\\Windows\\CurrentVersion\\Run";
const STARTUP_APPROVED_SUBKEY: &str =
    "Software\\Microsoft\\Windows\\CurrentVersion\\Explorer\\StartupApproved\\Run";
const AUTOSTART_VALUE_NAME: &str = "Liuyu";
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// 串行化全部自启计划任务与注册表读写，杜绝后台迁移线程与界面开关并发踩踏临时文件或回滚用户选择
static AUTOSTART_OP_LOCK: Mutex<()> = Mutex::new(());
/// 用户在本次运行中是否已显式操作过自启开关（置位后后台迁移线程直接放弃，绝不覆写用户意图）
static USER_CHANGED_AUTOSTART: AtomicBool = AtomicBool::new(false);
/// 递增临时 XML 文件序号，彻底避免并发临时路径冲突
static TEMP_XML_SEQ: AtomicU64 = AtomicU64::new(0);

/// 编译期嵌入图标字节，确保单文件 liuyu.exe 脱离源码目录依然拥有完整系统托盘图标
const EMBEDDED_ICO_BYTES: &[u8] = include_bytes!("../assets/icon.ico");

#[cfg(windows)]
fn to_wide_null(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// 单实例互斥锁与预创建唤醒事件守卫，在获取单实例锁瞬间即建立命名事件，彻底消除冷启动唤醒空窗
pub struct SingleInstanceGuard {
    #[cfg(windows)]
    handle: HANDLE,
    #[cfg(windows)]
    wake_event: HANDLE,
}

#[cfg(windows)]
unsafe impl Send for SingleInstanceGuard {}
#[cfg(windows)]
unsafe impl Sync for SingleInstanceGuard {}

impl SingleInstanceGuard {
    /// 移交预创建的唤醒事件句柄给后台监听线程（仅移交一次，未被取走时由 Drop 负责关闭）
    #[cfg(windows)]
    fn take_wake_event(&mut self) -> HANDLE {
        let ev = self.wake_event;
        self.wake_event = std::ptr::null_mut();
        ev
    }
}

impl Drop for SingleInstanceGuard {
    fn drop(&mut self) {
        #[cfg(windows)]
        unsafe {
            if !self.wake_event.is_null() {
                CloseHandle(self.wake_event);
                self.wake_event = std::ptr::null_mut();
            }
            if !self.handle.is_null() {
                CloseHandle(self.handle);
                self.handle = std::ptr::null_mut();
            }
        }
    }
}

/// 尝试获取单实例锁并立即预创建命名唤醒事件；若已有流语在运行：
/// - 若本次为手动启动（!is_autostart），移交前台焦点许可并经由命名事件唤醒既有进程按需打开或置前主窗（兼容物理零主窗静默态），失败再回退窗口枚举；
/// - 若本次为开机自启（is_autostart），直接静默退出，绝不意外弹出窗口。
pub fn acquire_single_instance_or_focus(is_autostart: bool) -> Option<SingleInstanceGuard> {
    #[cfg(windows)]
    unsafe {
        let name = to_wide_null(SINGLE_INSTANCE_MUTEX);
        let handle = CreateMutexW(std::ptr::null(), 0, name.as_ptr());
        if handle.is_null() {
            return Some(SingleInstanceGuard {
                handle: std::ptr::null_mut(),
                wake_event: std::ptr::null_mut(),
            });
        }
        if GetLastError() == ERROR_ALREADY_EXISTS {
            CloseHandle(handle);
            if !is_autostart && !signal_existing_liuyu_wake_event() {
                focus_existing_liuyu_window();
            }
            return None;
        }
        // 在初始化引擎与 GPUI 之前立即创建命名自动复位事件，确保冷启动窗口期收到的 SetEvent 由内核保持直到监听线程消费
        let wake_name = to_wide_null(SINGLE_INSTANCE_WAKE_EVENT);
        let wake_event = CreateEventW(std::ptr::null(), 0, 0, wake_name.as_ptr());
        Some(SingleInstanceGuard { handle, wake_event })
    }
    #[cfg(not(windows))]
    {
        let _ = is_autostart;
        Some(SingleInstanceGuard {})
    }
}

/// 通过命名自动复位事件唤醒已驻留的流语实例（带短重试覆盖极端冷启动瞬间，并先移交前台置前许可）
#[cfg(windows)]
fn signal_existing_liuyu_wake_event() -> bool {
    unsafe {
        let ev_name = to_wide_null(SINGLE_INSTANCE_WAKE_EVENT);
        for attempt in 0..6 {
            let ev = OpenEventW(EVENT_MODIFY_STATE, 0, ev_name.as_ptr());
            if !ev.is_null() {
                // 允许后台常驻流语实例执行 SetForegroundWindow 置前，防止 Windows 仅在任务栏闪烁
                let _ = AllowSetForegroundWindow(ASFW_ANY);
                let ok = SetEvent(ev) != 0;
                CloseHandle(ev);
                return ok;
            }
            if attempt < 5 {
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
        }
        false
    }
}

/// 零轮询后台单实例唤醒监听守卫；Drop 时立即通过停止事件平稳退出监听线程并关闭句柄
pub struct SingleInstanceWakeGuard {
    #[cfg(windows)]
    stop_event: HANDLE,
    #[cfg(windows)]
    join_handle: Option<std::thread::JoinHandle<()>>,
}

#[cfg(windows)]
unsafe impl Send for SingleInstanceWakeGuard {}
#[cfg(windows)]
unsafe impl Sync for SingleInstanceWakeGuard {}

impl Drop for SingleInstanceWakeGuard {
    fn drop(&mut self) {
        #[cfg(windows)]
        unsafe {
            if !self.stop_event.is_null() {
                SetEvent(self.stop_event);
            }
            if let Some(jh) = self.join_handle.take() {
                let _ = jh.join();
            }
            if !self.stop_event.is_null() {
                CloseHandle(self.stop_event);
                self.stop_event = std::ptr::null_mut();
            }
        }
    }
}

/// 启动零轮询单实例唤醒监听线程：接管 SingleInstanceGuard 预创建的命名事件，收到手动再启信号后投递 TrayAction::OpenMain
pub fn start_single_instance_wake_listener(
    guard: &mut SingleInstanceGuard,
    tx: tokio::sync::mpsc::UnboundedSender<TrayAction>,
) -> Option<SingleInstanceWakeGuard> {
    #[cfg(windows)]
    unsafe {
        let mut wake_ev = guard.take_wake_event();
        if wake_ev.is_null() {
            let wake_name = to_wide_null(SINGLE_INSTANCE_WAKE_EVENT);
            wake_ev = CreateEventW(std::ptr::null(), 0, 0, wake_name.as_ptr());
            if wake_ev.is_null() {
                return None;
            }
        }
        let stop_ev = CreateEventW(std::ptr::null(), 1, 0, std::ptr::null());
        if stop_ev.is_null() {
            CloseHandle(wake_ev);
            return None;
        }
        let wake_raw = wake_ev as usize;
        let stop_raw = stop_ev as usize;
        let jh = std::thread::Builder::new()
            .name("liuyu-wake-listen".into())
            .spawn(move || {
                // stop_ev 放在索引 0，两事件同时置位时优先退出而非多发一次 OpenMain
                let handles = [stop_raw as HANDLE, wake_raw as HANDLE];
                loop {
                    let rc = WaitForMultipleObjects(2, handles.as_ptr(), 0, INFINITE);
                    if rc == WAIT_OBJECT_0 + 1 {
                        if tx.send(TrayAction::OpenMain).is_err() {
                            break;
                        }
                    } else {
                        break;
                    }
                }
                CloseHandle(wake_raw as HANDLE);
            })
            .ok();
        if jh.is_none() {
            CloseHandle(wake_ev);
            CloseHandle(stop_ev);
            return None;
        }
        Some(SingleInstanceWakeGuard {
            stop_event: stop_ev,
            join_handle: jh,
        })
    }
    #[cfg(not(windows))]
    {
        let _ = (guard, tx);
        None
    }
}

/// 探测 Windows 任务栏（Shell_TrayWnd）是否已完成初始化（用于开机极早登录启动时安全挂载系统托盘图标）
pub fn is_shell_tray_ready() -> bool {
    #[cfg(windows)]
    unsafe {
        let cls = to_wide_null("Shell_TrayWnd");
        !FindWindowW(cls.as_ptr(), std::ptr::null()).is_null()
    }
    #[cfg(not(windows))]
    {
        true
    }
}

/// 读取当前系统前台窗口句柄（耗时 < 0.05 ms，供有序进框队列跨窗口防误注入校验）
pub fn get_foreground_window_hwnd() -> isize {
    #[cfg(windows)]
    unsafe {
        GetForegroundWindow() as isize
    }
    #[cfg(not(windows))]
    {
        0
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

#[cfg(windows)]
fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

#[cfg(windows)]
fn xml_unescape(s: &str) -> String {
    s.replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

/// 纯 Win32 读取当前登录用户的标准 SID 字符串（如 S-1-5-21-...）；
/// 全程采用 8 字节对齐缓冲区与裸指针区间边界校验，严禁对变长 C 结构体 SID 创建越界 Rust 引用。
#[cfg(windows)]
fn current_user_sid_string() -> Option<String> {
    unsafe {
        let mut token: HANDLE = std::ptr::null_mut();
        if OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token) == 0 || token.is_null() {
            return None;
        }
        let mut needed: u32 = 0;
        let _ = GetTokenInformation(token, TokenUser, std::ptr::null_mut(), 0, &mut needed);
        let needed_usize = needed as usize;
        if needed_usize < std::mem::size_of::<TOKEN_USER>() {
            CloseHandle(token);
            return None;
        }

        // 8 字节对齐存储，确保满足 TOKEN_USER 与 SID 的指针与字段对齐要求
        let u64_len = needed_usize.div_ceil(std::mem::size_of::<u64>());
        let mut aligned_buf = vec![0u64; u64_len];
        let mut written: u32 = 0;
        let ok = GetTokenInformation(
            token,
            TokenUser,
            aligned_buf.as_mut_ptr() as *mut std::ffi::c_void,
            (u64_len * std::mem::size_of::<u64>()) as u32,
            &mut written,
        );
        CloseHandle(token);
        let buf_byte_len = aligned_buf.len() * std::mem::size_of::<u64>();
        let written_usize = written as usize;
        if ok == 0
            || written_usize < std::mem::size_of::<TOKEN_USER>()
            || written_usize > buf_byte_len
        {
            return None;
        }

        let buf_start = aligned_buf.as_ptr() as *const u8 as usize;
        let buf_end = buf_start.checked_add(written_usize)?;
        let token_user = std::ptr::read(aligned_buf.as_ptr() as *const TOKEN_USER);
        let sid_raw = token_user.User.Sid as *const u8;
        if sid_raw.is_null() {
            return None;
        }
        let sid_addr = sid_raw as usize;
        // SID 头部固定 8 字节：Revision(1) + SubAuthorityCount(1) + IdentifierAuthority(6)
        let header_end = sid_addr.checked_add(8)?;
        if sid_addr < buf_start || header_end > buf_end {
            return None;
        }

        let rev = std::ptr::read(sid_raw);
        let sub_count = std::ptr::read(sid_raw.add(1)) as usize;
        if sub_count > 15 {
            return None;
        }
        let sid_total_end = header_end.checked_add(sub_count * 4)?;
        if sid_total_end > buf_end {
            return None;
        }

        let mut auth: u64 = 0;
        for i in 0..6 {
            auth = (auth << 8) | (std::ptr::read(sid_raw.add(2 + i)) as u64);
        }

        let mut out = format!("S-{}-{}", rev, auth);
        // 保持 SID 符号与 Win32 结构定义一致（仅用编译期断言确认头部偏移，不创建 &SID 引用）
        const _: () = assert!(std::mem::offset_of!(SID, SubAuthority) == 8);
        for i in 0..sub_count {
            let sub = std::ptr::read_unaligned(sid_raw.add(8 + i * 4) as *const u32);
            out.push('-');
            out.push_str(&sub.to_string());
        }
        Some(out)
    }
}

/// 构造免管理员的当前用户登录计划任务 XML（登录后 0 秒与桌面并发启动，正常 CPU 与 IO 优先级 4，不限电池与运行时长）
#[cfg(windows)]
fn build_autostart_task_xml(user_sid: &str, exe_path: &str, work_dir: &str) -> String {
    let sid_esc = xml_escape(user_sid);
    // 含空格的可执行路径需包裹双引号，确保 Windows 计划任务带 --autostart 参数时精确解析
    let cmd_raw = if exe_path.contains(' ') {
        format!("\"{}\"", exe_path)
    } else {
        exe_path.to_string()
    };
    let exe_esc = xml_escape(&cmd_raw);
    let dir_esc = xml_escape(work_dir);
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-16\"?>\r\n\
<Task version=\"1.2\" xmlns=\"http://schemas.microsoft.com/windows/2004/02/mit/task\">\r\n\
  <RegistrationInfo>\r\n\
    <Description>流语语音听写开机极速静默自启</Description>\r\n\
  </RegistrationInfo>\r\n\
  <Triggers>\r\n\
    <LogonTrigger>\r\n\
      <Enabled>true</Enabled>\r\n\
      <UserId>{sid_esc}</UserId>\r\n\
    </LogonTrigger>\r\n\
  </Triggers>\r\n\
  <Principals>\r\n\
    <Principal id=\"Author\">\r\n\
      <UserId>{sid_esc}</UserId>\r\n\
      <LogonType>InteractiveToken</LogonType>\r\n\
      <RunLevel>LeastPrivilege</RunLevel>\r\n\
    </Principal>\r\n\
  </Principals>\r\n\
  <Settings>\r\n\
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>\r\n\
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>\r\n\
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>\r\n\
    <AllowHardTerminate>false</AllowHardTerminate>\r\n\
    <StartWhenAvailable>false</StartWhenAvailable>\r\n\
    <RunOnlyIfNetworkAvailable>false</RunOnlyIfNetworkAvailable>\r\n\
    <IdleSettings>\r\n\
      <StopOnIdleEnd>false</StopOnIdleEnd>\r\n\
      <RestartOnIdle>false</RestartOnIdle>\r\n\
    </IdleSettings>\r\n\
    <AllowStartOnDemand>true</AllowStartOnDemand>\r\n\
    <Enabled>true</Enabled>\r\n\
    <Hidden>false</Hidden>\r\n\
    <RunOnlyIfIdle>false</RunOnlyIfIdle>\r\n\
    <WakeToRun>false</WakeToRun>\r\n\
    <ExecutionTimeLimit>PT0S</ExecutionTimeLimit>\r\n\
    <Priority>4</Priority>\r\n\
  </Settings>\r\n\
  <Actions Context=\"Author\">\r\n\
    <Exec>\r\n\
      <Command>{exe_esc}</Command>\r\n\
      <Arguments>--autostart</Arguments>\r\n\
      <WorkingDirectory>{dir_esc}</WorkingDirectory>\r\n\
    </Exec>\r\n\
  </Actions>\r\n\
</Task>\r\n"
    )
}

#[cfg(windows)]
fn schtasks_path() -> PathBuf {
    std::env::var("SystemRoot")
        .map(|r| PathBuf::from(r).join("System32").join("schtasks.exe"))
        .unwrap_or_else(|_| PathBuf::from("schtasks.exe"))
}

#[cfg(windows)]
fn decode_multibyte_codepage(bytes: &[u8], codepage: u32, flags: u32) -> Option<String> {
    if bytes.is_empty() {
        return Some(String::new());
    }
    let len_i32 = i32::try_from(bytes.len()).ok()?;
    unsafe {
        let wlen = MultiByteToWideChar(
            codepage,
            flags,
            bytes.as_ptr(),
            len_i32,
            std::ptr::null_mut(),
            0,
        );
        if wlen <= 0 {
            return None;
        }
        let mut wbuf = vec![0u16; wlen as usize];
        let written = MultiByteToWideChar(
            codepage,
            flags,
            bytes.as_ptr(),
            len_i32,
            wbuf.as_mut_ptr(),
            wlen,
        );
        if written <= 0 {
            return None;
        }
        Some(String::from_utf16_lossy(&wbuf[..written as usize]))
    }
}

/// 无损解码 Windows 命令行子进程输出，依次支持 UTF-16 LE BOM、无 BOM UTF-16 LE、严格 UTF-8，以及本地 OEM 与 ACP 多字节编码
#[cfg(windows)]
fn decode_windows_cli_bytes(bytes: &[u8]) -> String {
    if bytes.len() >= 2 && bytes[0] == 0xFF && bytes[1] == 0xFE {
        let u16s: Vec<u16> = bytes[2..]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        return String::from_utf16_lossy(&u16s);
    }
    if bytes.len() >= 4 && bytes[1] == 0 && bytes[3] == 0 {
        let u16s: Vec<u16> = bytes
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        return String::from_utf16_lossy(&u16s);
    }
    if let Ok(s) = std::str::from_utf8(bytes) {
        return s.to_string();
    }
    if let Some(s) = decode_multibyte_codepage(bytes, CP_OEMCP, MB_ERR_INVALID_CHARS) {
        return s;
    }
    if let Some(s) = decode_multibyte_codepage(bytes, CP_ACP, MB_ERR_INVALID_CHARS) {
        return s;
    }
    if let Some(s) = decode_multibyte_codepage(bytes, CP_OEMCP, 0) {
        return s;
    }
    String::from_utf8_lossy(bytes).into_owned()
}

#[cfg(windows)]
fn extract_xml_tag_value(xml: &str, tag: &str) -> Option<String> {
    let open = format!("<{}>", tag);
    let close = format!("</{}>", tag);
    let start = xml.find(&open)? + open.len();
    let end_rel = xml[start..].find(&close)?;
    Some(xml_unescape(xml[start..start + end_rel].trim()))
}

#[cfg(windows)]
fn query_scheduled_task_xml() -> Option<String> {
    use std::os::windows::process::CommandExt;
    let out = std::process::Command::new(schtasks_path())
        .args(["/Query", "/TN", AUTOSTART_TASK_NAME, "/XML"])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .ok()?;
    if !out.status.success() || out.stdout.is_empty() {
        return None;
    }
    Some(decode_windows_cli_bytes(&out.stdout))
}

#[cfg(windows)]
fn is_scheduled_task_enabled_in_xml(xml: &str) -> bool {
    let lower = xml.to_ascii_lowercase();
    // 必须实际存在 LogonTrigger（兼容带属性的 <LogonTrigger id="...">）
    let Some(t_start) = lower.find("<logontrigger") else {
        return false;
    };
    let Some(t_end) = lower[t_start..].find("</logontrigger>") else {
        return false;
    };
    if lower[t_start..t_start + t_end].contains("<enabled>false</enabled>") {
        return false;
    }
    if let Some(s_start) = lower.find("<settings") {
        if let Some(s_end) = lower[s_start..].find("</settings>") {
            if lower[s_start..s_start + s_end].contains("<enabled>false</enabled>") {
                return false;
            }
        }
    }
    true
}

#[cfg(windows)]
fn create_autostart_scheduled_task(exe: &std::path::Path) -> Result<(), String> {
    use std::os::windows::process::CommandExt;
    let sid = current_user_sid_string().ok_or_else(|| "获取当前用户 SID 失败".to_string())?;
    let exe_str = exe.to_string_lossy().to_string();
    let work_dir = exe
        .parent()
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_default();
    let xml = build_autostart_task_xml(&sid, &exe_str, &work_dir);

    let mut utf16_bytes = Vec::with_capacity(2 + xml.len() * 2);
    utf16_bytes.extend_from_slice(&[0xFF, 0xFE]);
    for u in xml.encode_utf16() {
        utf16_bytes.extend_from_slice(&u.to_le_bytes());
    }

    let seq = TEMP_XML_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_xml = std::env::temp_dir().join(format!(
        "liuyu_autostart_task_{}_{}.xml",
        std::process::id(),
        seq
    ));
    std::fs::write(&tmp_xml, &utf16_bytes)
        .map_err(|e| format!("写入计划任务配置临时文件失败：{}", e))?;

    let out = std::process::Command::new(schtasks_path())
        .arg("/Create")
        .arg("/TN")
        .arg(AUTOSTART_TASK_NAME)
        .arg("/XML")
        .arg(&tmp_xml)
        .arg("/F")
        .creation_flags(CREATE_NO_WINDOW)
        .output();
    let _ = std::fs::remove_file(&tmp_xml);

    let out = out.map_err(|e| format!("调用 schtasks 失败：{}", e))?;
    if out.status.success() {
        Ok(())
    } else {
        let stderr = decode_windows_cli_bytes(&out.stderr).trim().to_string();
        let stdout = decode_windows_cli_bytes(&out.stdout).trim().to_string();
        let detail = if !stderr.is_empty() { stderr } else { stdout };
        Err(format!("注册开机登录计划任务失败：{}", detail))
    }
}

#[cfg(windows)]
fn delete_autostart_scheduled_task() {
    use std::os::windows::process::CommandExt;
    let _ = std::process::Command::new(schtasks_path())
        .args(["/Delete", "/TN", AUTOSTART_TASK_NAME, "/F"])
        .creation_flags(CREATE_NO_WINDOW)
        .output();
}

/// 读取旧版 HKCU\...\Run\Liuyu 注册表项值（自动核验 StartupApproved 禁用标记）
#[cfg(windows)]
fn query_legacy_run_autostart_value() -> Option<String> {
    unsafe {
        let subkey = to_wide_null(RUN_SUBKEY);
        let value_name = to_wide_null(AUTOSTART_VALUE_NAME);
        let mut hkey: HKEY = std::ptr::null_mut();
        if RegOpenKeyExW(HKEY_CURRENT_USER, subkey.as_ptr(), 0, KEY_READ, &mut hkey) != 0 {
            return None;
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
            return None;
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
            return None;
        }
        let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
        let val = String::from_utf16_lossy(&buf[..end]).trim().to_string();
        if val.is_empty() {
            return None;
        }
        // 核对任务管理器 StartupApproved\Run 禁用状态（首字节奇数如 0x03 表示已被用户禁用）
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
                return None;
            }
        }
        Some(val)
    }
}

#[cfg(windows)]
fn delete_legacy_run_autostart() {
    unsafe {
        let value_name = to_wide_null(AUTOSTART_VALUE_NAME);
        let subkey = to_wide_null(RUN_SUBKEY);
        let mut hkey: HKEY = std::ptr::null_mut();
        if RegOpenKeyExW(HKEY_CURRENT_USER, subkey.as_ptr(), 0, KEY_SET_VALUE, &mut hkey) == 0 {
            let _ = RegDeleteValueW(hkey, value_name.as_ptr());
            RegCloseKey(hkey);
        }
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
    }
}

#[cfg(windows)]
fn write_legacy_run_autostart(exe: &std::path::Path) -> Result<(), String> {
    unsafe {
        let cmd = format!("\"{}\" --autostart", exe.to_string_lossy());
        let wide = to_wide_null(&cmd);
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
    }
}

/// 内部实现（需已持有 AUTOSTART_OP_LOCK）
#[cfg(windows)]
fn apply_autostart_enabled_locked(enabled: bool) -> Result<(), String> {
    if enabled {
        let exe = std::env::current_exe().map_err(|e| format!("获取程序路径失败：{}", e))?;
        if create_autostart_scheduled_task(&exe).is_ok() {
            // 清理旧版 HKCU\...\Run 项，彻底杜绝开机先后触发两次
            delete_legacy_run_autostart();
            Ok(())
        } else {
            write_legacy_run_autostart(&exe)
        }
    } else {
        delete_autostart_scheduled_task();
        delete_legacy_run_autostart();
        Ok(())
    }
}

/// 查询当前用户开机自启是否已启用并指向本可执行文件（优先检查极速登录计划任务，兼容旧版 Run 注册表项）
pub fn query_autostart_enabled() -> bool {
    #[cfg(windows)]
    {
        let _guard = AUTOSTART_OP_LOCK.lock();
        let cur_exe_lower = std::env::current_exe()
            .ok()
            .map(|p| p.to_string_lossy().to_ascii_lowercase());

        if let Some(xml) = query_scheduled_task_xml() {
            if is_scheduled_task_enabled_in_xml(&xml) {
                if let Some(cmd) = extract_xml_tag_value(&xml, "Command") {
                    let cmd_clean = cmd.trim().trim_matches('"').to_ascii_lowercase();
                    if let Some(ref exe_str) = cur_exe_lower {
                        if cmd_clean == *exe_str {
                            return true;
                        }
                    } else if !cmd_clean.is_empty() {
                        return true;
                    }
                }
            }
        }

        if let Some(val) = query_legacy_run_autostart_value() {
            let val_lower = val.to_ascii_lowercase();
            if let Some(ref exe_str) = cur_exe_lower {
                if val_lower.contains(exe_str) {
                    return true;
                }
            } else {
                return true;
            }
        }
        false
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// 启用或关闭开机自启：启用时优先注册免管理员的当前用户登录计划任务（跳过 Run 队列延迟，登录后同秒启动）并自动清理旧 Run 项；
/// 若受限于特殊系统策略无法创建计划任务，则平稳回退至 HKCU\...\Run。
pub fn apply_autostart_enabled(enabled: bool) -> Result<(), String> {
    #[cfg(windows)]
    {
        USER_CHANGED_AUTOSTART.store(true, Ordering::Release);
        let _guard = AUTOSTART_OP_LOCK.lock();
        apply_autostart_enabled_locked(enabled)
    }
    #[cfg(not(windows))]
    {
        let _ = enabled;
        Ok(())
    }
}

/// 检查是否曾通过旧版 Run 注册表或既有计划任务启用过流语自启；若是，则无缝迁移并指向当前可执行文件的极速登录计划任务。
/// 后台自动迁移（any_path=false）在持锁后会复核 USER_CHANGED_AUTOSTART，若用户已手动切换开关则立即放弃，绝不回滚用户操作。
pub fn migrate_autostart_to_fast_task_if_enabled(any_path: bool) -> Result<bool, String> {
    #[cfg(windows)]
    {
        let _guard = AUTOSTART_OP_LOCK.lock();
        if !any_path && USER_CHANGED_AUTOSTART.load(Ordering::Acquire) {
            return Ok(false);
        }
        let cur_exe_lower = std::env::current_exe()
            .ok()
            .map(|p| p.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();

        let task_xml = query_scheduled_task_xml();
        let task_enabled = task_xml
            .as_deref()
            .map(is_scheduled_task_enabled_in_xml)
            .unwrap_or(false);
        let task_matches_cur = task_enabled
            && task_xml
                .as_deref()
                .and_then(|x| extract_xml_tag_value(x, "Command"))
                .map(|c| c.trim().trim_matches('"').to_ascii_lowercase() == cur_exe_lower)
                .unwrap_or(false);

        let legacy_val = query_legacy_run_autostart_value();
        let legacy_active = match &legacy_val {
            Some(v) if any_path => !v.trim().is_empty(),
            Some(v) => !cur_exe_lower.is_empty() && v.to_ascii_lowercase().contains(&cur_exe_lower),
            None => false,
        };

        // 若已经指向当前 exe 的快速计划任务且没有残留旧 Run 项，无需重复操作
        if task_matches_cur && legacy_val.is_none() {
            return Ok(false);
        }
        // 覆盖升级（any_path=true）时若原有任务指向旧路径，或旧 Run 项处于启用状态，统一切到当前 exe 的极速登录计划任务
        let should_migrate = legacy_active || (any_path && task_enabled);
        if should_migrate {
            apply_autostart_enabled_locked(true)?;
            return Ok(true);
        }
        Ok(false)
    }
    #[cfg(not(windows))]
    {
        let _ = any_path;
        Ok(false)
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
        .with_tooltip("流语 — 原生语音听写助手")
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

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    #[test]
    fn test_current_user_sid_and_autostart_xml_roundtrip() {
        let sid = current_user_sid_string().expect("应能通过 Win32 令牌获取当前用户 SID");
        assert!(sid.starts_with("S-1-5-"), "意外的 SID 格式：{}", sid);

        // 1. 含 & 与空格路径：<Command> 自动包裹双引号并正确转义
        let exe = r"C:\Users\John Doe & Co\AppData\Local\Programs\Liuyu\liuyu.exe";
        let dir = r"C:\Users\John Doe & Co\AppData\Local\Programs\Liuyu";
        let xml = build_autostart_task_xml(&sid, exe, dir);
        assert!(xml.contains("<Priority>4</Priority>"));
        assert!(xml.contains("<ExecutionTimeLimit>PT0S</ExecutionTimeLimit>"));
        assert!(xml.contains("<Arguments>--autostart</Arguments>"));
        assert!(xml.contains("&quot;C:\\Users\\John Doe &amp; Co"));
        assert!(is_scheduled_task_enabled_in_xml(&xml));
        assert_eq!(
            extract_xml_tag_value(&xml, "Command")
                .as_deref()
                .map(|s| s.trim_matches('"')),
            Some(exe)
        );
        assert_eq!(
            extract_xml_tag_value(&xml, "WorkingDirectory").as_deref(),
            Some(dir)
        );

        // 2. 缺失 LogonTrigger 时应判定未启用
        assert!(!is_scheduled_task_enabled_in_xml("<Task><Settings><Enabled>true</Enabled></Settings></Task>"));

        // 3. 验证中文 OEM/GBK 字节（“流语” GBK = C1 F7 D3 EF）在简体中文 Windows 下能正确无损解码
        let gbk_liuyu = [0xC1u8, 0xF7, 0xD3, 0xEF];
        if let Some(decoded) = decode_multibyte_codepage(&gbk_liuyu, 936, MB_ERR_INVALID_CHARS) {
            assert_eq!(decoded, "流语");
        }
    }
}
