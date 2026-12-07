// 流语 Tauri 桌面宿主核心：负责系统托盘、Python 语音引擎生命周期管理，以及液态玻璃浮窗的不抢焦点置顶控制

use std::path::PathBuf;
use std::process::{Child, Command};
use std::sync::Mutex;

use tauri::menu::{Menu, MenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{AppHandle, Manager, PhysicalPosition, State, WebviewWindow, WindowEvent};

/// 默认本地语音引擎端口（与后端服务约定一致）
const ENGINE_PORT: u16 = 38620;

/// 浮窗距离屏幕工作区底部的留白像素
const OVERLAY_BOTTOM_MARGIN_PX: i32 = 56;

/// 托管后端子进程状态，便于应用退出或手动重启时清理
struct EngineProcessState {
    child: Mutex<Option<Child>>,
}

impl EngineProcessState {
    fn new() -> Self {
        Self {
            child: Mutex::new(None),
        }
    }

    fn kill_existing(&self) {
        if let Ok(mut guard) = self.child.lock() {
            if let Some(mut proc) = guard.take() {
                let _ = proc.kill();
                let _ = proc.wait();
            }
        }
    }
}

/// 寻找项目根目录下的 backend 路径（兼容开发目录与打包目录）
fn locate_backend_dir(app: &AppHandle) -> Option<PathBuf> {
    if let Ok(env_dir) = std::env::var("LIUYU_BACKEND_DIR") {
        let p = PathBuf::from(env_dir);
        if p.join("run_engine.py").exists() {
            return Some(p);
        }
    }

    // 优先检查当前工作目录及其上级（tauri dev 运行在 src-tauri 目录）
    if let Ok(cwd) = std::env::current_dir() {
        for cand in [cwd.join("backend"), cwd.join("..").join("backend")] {
            if cand.join("run_engine.py").exists() {
                return Some(cand);
            }
        }
    }

    // 检查可执行文件同级或上级目录
    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            for cand in [
                exe_dir.join("backend"),
                exe_dir.join("..").join("backend"),
                exe_dir.join("..").join("..").join("backend"),
                exe_dir.join("..").join("..").join("..").join("backend"),
            ] {
                if cand.join("run_engine.py").exists() {
                    return Some(cand);
                }
            }
        }
    }

    // 检查 Tauri 资源目录
    if let Ok(res_dir) = app.path().resource_dir() {
        let cand = res_dir.join("backend");
        if cand.join("run_engine.py").exists() {
            return Some(cand);
        }
    }

    None
}

/// 查找后端应使用的 Python 解释器（优先使用项目专属 .venv）
fn locate_python_executable(backend_dir: &PathBuf) -> PathBuf {
    let venv_py = backend_dir.join(".venv").join("Scripts").join("python.exe");
    if venv_py.exists() {
        return venv_py;
    }
    PathBuf::from("python")
}

/// 启动本地 Python 语音引擎进程（若端口已由外部手动启动则跳过重复拉起）
fn spawn_engine_if_needed(app: &AppHandle, state: &EngineProcessState) -> Result<String, String> {
    if std::net::TcpStream::connect(("127.0.0.1", ENGINE_PORT)).is_ok() {
        return Ok("检测到本地语音引擎已在运行，已自动复用连接".to_string());
    }

    let backend_dir = locate_backend_dir(app)
        .ok_or_else(|| "未找到 backend/run_engine.py，请确认后端目录完整".to_string())?;
    let py_exe = locate_python_executable(&backend_dir);
    let entry_script = backend_dir.join("run_engine.py");

    let mut cmd = Command::new(&py_exe);
    cmd.arg("-X")
        .arg("utf8")
        .arg(&entry_script)
        .arg("--port")
        .arg(ENGINE_PORT.to_string())
        .current_dir(&backend_dir);

    // Windows 下静默启动后台引擎，避免弹出额外控制台黑窗
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let child = cmd
        .spawn()
        .map_err(|e| format!("拉起语音引擎失败 ({:?}): {}", py_exe, e))?;

    if let Ok(mut guard) = state.child.lock() {
        *guard = Some(child);
    }

    Ok("已启动本地语音引擎".to_string())
}

/// Windows 专有扩展样式：使液态玻璃浮窗永不抢占输入焦点、不出现在 Alt+Tab、支持鼠标穿透，
/// 并开启 WDA_EXCLUDEFROMCAPTURE，使底层桌面像素采样自动穿透浮窗以实现真实光学折射
#[cfg(windows)]
fn apply_overlay_win32_style(window: &WebviewWindow) {
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetWindowLongPtrW, SetWindowDisplayAffinity, SetWindowLongPtrW, SetWindowPos, GWL_EXSTYLE,
        HWND_TOPMOST, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE, WDA_EXCLUDEFROMCAPTURE,
        WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_EX_TRANSPARENT,
    };

    if let Ok(hwnd) = window.hwnd() {
        let raw_hwnd = hwnd.0;
        unsafe {
            let ex_style = GetWindowLongPtrW(raw_hwnd, GWL_EXSTYLE);
            let desired = ex_style
                | (WS_EX_NOACTIVATE as isize)
                | (WS_EX_TOOLWINDOW as isize)
                | (WS_EX_TOPMOST as isize)
                | (WS_EX_TRANSPARENT as isize);
            SetWindowLongPtrW(raw_hwnd, GWL_EXSTYLE, desired);
            let _ = SetWindowDisplayAffinity(raw_hwnd, WDA_EXCLUDEFROMCAPTURE);
            SetWindowPos(
                raw_hwnd,
                HWND_TOPMOST,
                0,
                0,
                0,
                0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE,
            );
        }
    }
}

/// Windows 下无焦点显示浮窗，保证当前聊天框或编辑器的输入光标完全不被打断
#[cfg(windows)]
fn show_window_no_activate(window: &WebviewWindow) {
    use windows_sys::Win32::UI::WindowsAndMessaging::{ShowWindow, SW_SHOWNOACTIVATE};
    apply_overlay_win32_style(window);
    if let Ok(hwnd) = window.hwnd() {
        unsafe {
            ShowWindow(hwnd.0, SW_SHOWNOACTIVATE);
        }
    }
}

#[cfg(not(windows))]
fn apply_overlay_win32_style(_window: &WebviewWindow) {}

#[cfg(not(windows))]
fn show_window_no_activate(window: &WebviewWindow) {
    let _ = window.show();
}

/// 将悬浮条居中定位在主显示器底部上方安全留白处
fn position_overlay_bottom_center(window: &WebviewWindow) {
    if let Ok(Some(monitor)) = window.current_monitor() {
        let mon_pos = monitor.position();
        let mon_size = monitor.size();
        let scale = monitor.scale_factor();
        let win_size = window
            .outer_size()
            .unwrap_or(tauri::PhysicalSize::new((420.0 * scale) as u32, (124.0 * scale) as u32));

        let x = mon_pos.x + ((mon_size.width as i32 - win_size.width as i32) / 2);
        let margin = (OVERLAY_BOTTOM_MARGIN_PX as f64 * scale) as i32;
        let y = mon_pos.y + mon_size.height as i32 - win_size.height as i32 - margin;

        let _ = window.set_position(PhysicalPosition::new(x, y));
    }
}

#[tauri::command]
fn get_engine_url() -> String {
    format!("http://127.0.0.1:{}", ENGINE_PORT)
}

#[tauri::command]
fn show_overlay(app: AppHandle) -> Result<(), String> {
    if let Some(overlay) = app.get_webview_window("overlay") {
        position_overlay_bottom_center(&overlay);
        show_window_no_activate(&overlay);
    }
    Ok(())
}

#[tauri::command]
fn hide_overlay(app: AppHandle) -> Result<(), String> {
    if let Some(overlay) = app.get_webview_window("overlay") {
        let _ = overlay.hide();
    }
    Ok(())
}

#[tauri::command]
fn restart_engine(app: AppHandle, state: State<'_, EngineProcessState>) -> Result<String, String> {
    state.kill_existing();
    spawn_engine_if_needed(&app, &state)
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .manage(EngineProcessState::new())
        .invoke_handler(tauri::generate_handler![
            get_engine_url,
            show_overlay,
            hide_overlay,
            restart_engine
        ])
        .setup(|app| {
            let handle = app.handle();

            // 配置液态玻璃悬浮窗样式与初始位置
            if let Some(overlay) = app.get_webview_window("overlay") {
                let _ = overlay.set_ignore_cursor_events(true);
                apply_overlay_win32_style(&overlay);
                position_overlay_bottom_center(&overlay);
                let _ = overlay.hide();
            }

            // 创建系统托盘菜单，支持随时唤出主窗口或彻底退出
            let show_item = MenuItem::with_id(app, "show", "打开流语控制台", true, None::<&str>)?;
            let quit_item = MenuItem::with_id(app, "quit", "退出流语", true, None::<&str>)?;
            let menu = Menu::with_items(app, &[&show_item, &quit_item])?;

            let mut tray_builder = TrayIconBuilder::new()
                .menu(&menu)
                .tooltip("流语 · 桌面离线语音听写")
                .on_menu_event(|app, event| match event.id.as_ref() {
                    "show" => {
                        if let Some(win) = app.get_webview_window("main") {
                            let _ = win.show();
                            let _ = win.unminimize();
                            let _ = win.set_focus();
                        }
                    }
                    "quit" => {
                        let engine_state = app.state::<EngineProcessState>();
                        engine_state.kill_existing();
                        app.exit(0);
                    }
                    _ => {}
                })
                .on_tray_icon_event(|tray, event| {
                    if let TrayIconEvent::Click {
                        button: MouseButton::Left,
                        button_state: MouseButtonState::Up,
                        ..
                    } = event
                    {
                        let app = tray.app_handle();
                        if let Some(win) = app.get_webview_window("main") {
                            let _ = win.show();
                            let _ = win.unminimize();
                            let _ = win.set_focus();
                        }
                    }
                });

            if let Some(icon) = app.default_window_icon() {
                tray_builder = tray_builder.icon(icon.clone());
            }
            let _tray = tray_builder.build(app)?;

            // 主窗口点击关闭时默认收起至系统托盘，保持全局热键听写随时待命
            if let Some(main_win) = app.get_webview_window("main") {
                let main_clone = main_win.clone();
                main_win.on_window_event(move |event| {
                    if let WindowEvent::CloseRequested { api, .. } = event {
                        api.prevent_close();
                        let _ = main_clone.hide();
                    }
                });
            }

            // 后台自动拉起 Python 本地语音引擎
            let engine_state = handle.state::<EngineProcessState>();
            if let Err(err) = spawn_engine_if_needed(handle, &engine_state) {
                eprintln!("[流语] 启动语音引擎提示: {}", err);
            }

            Ok(())
        })
        .run(tauri::generate_context!())
        .expect("运行流语桌面端时发生异常");
}
