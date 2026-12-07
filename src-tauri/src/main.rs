// 在 Windows 发行构建中隐藏控制台黑框
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

fn main() {
    liuyu_lib::run()
}
