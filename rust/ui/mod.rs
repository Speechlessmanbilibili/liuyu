//! 流语 GPUI 界面模块入口与 Win32 窗口句柄提取助手。

pub mod main_window;
pub mod overlay;
pub mod theme;

use gpui::Window;
use raw_window_handle::{HasWindowHandle, RawWindowHandle};

/// 从 GPUI Window 提取底层 Win32 HWND（用于置顶穿透浮条、托盘隐藏与浅色标题栏）
pub fn extract_hwnd(window: &Window) -> isize {
    if let Ok(handle) = HasWindowHandle::window_handle(window) {
        if let RawWindowHandle::Win32(win32) = handle.as_raw() {
            return win32.hwnd.get();
        }
    }
    0
}
