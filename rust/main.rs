//! 流语纯 Rust + GPUI 原生桌面听写助手主入口。
//!
//! 架构特点：
//! - 100% 纯 Rust 单二进制（零 Python、零 WebView2、零本地监听端口）；
//! - 顶部听写悬浮条在待机与退场完毕后彻底隐藏无痕，按下快捷键瞬间以原生 DirectComposition 零硬直弹入并播放原生硬件 VSync 满刷新率物理动效；
//! - 所有 Win32 窗口样式、尺寸、定位与显隐均在释放 GPUI AppCell 借用后执行，彻底避免同步消息重入丢弃视口更新；
//! - 支持 Windows 单实例精准唤醒、UTF-16 注册表开机静默自启与原生系统托盘驻留。

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod audio;
mod config;
mod context;
mod gemini_stt;
mod hotkeys;
mod injector;
mod llm;
mod pipeline;
mod sherpa;
mod text_norm;
mod ui;
mod windows_app;

use std::sync::Arc;

use gpui::{
    px, size, App, AppContext, Application, Bounds, TitlebarOptions, WindowBackgroundAppearance,
    WindowBounds, WindowKind, WindowOptions,
};
use gpui_component::Root;

use crate::pipeline::{DictationPipeline, UiEvent};
use crate::ui::main_window::MainWindowView;
use crate::ui::overlay::{
    OverlayView, OverlayWinCmd, OVERLAY_LOGICAL_HEIGHT, OVERLAY_LOGICAL_WIDTH,
};
use crate::ui::theme::apply_light_theme;
use crate::windows_app::{
    acquire_single_instance_or_focus, apply_overlay_hwnd_style, create_system_tray, hide_hwnd,
    position_overlay_hwnd, prepare_hidden_main_hwnd_centered, set_overlay_visible,
    show_and_focus_hwnd, TrayAction,
};

fn main() {
    let is_autostart = std::env::args().any(|a| a.eq_ignore_ascii_case("--autostart"));

    // 1. 单实例互斥检查：若已有流语在运行，精准唤起其主窗口后直接退出
    let _single_instance_guard = match acquire_single_instance_or_focus() {
        Some(g) => g,
        None => return,
    };

    // 2. 启动纯 Rust 听写核心管线（按配置启动 Gemini 原生听写或后台预热本地千问引擎，并安装全局快捷键钩子）
    let (pipeline, ui_rx) = match DictationPipeline::create() {
        Ok(pair) => pair,
        Err(err) => {
            eprintln!("[流语] 启动核心听写引擎失败：{}", err);
            return;
        }
    };

    // 3. 启动 GPUI 原生桌面事件循环
    let pipeline_for_app = Arc::clone(&pipeline);
    Application::new().run(move |cx: &mut App| {
        gpui_component::init(cx);
        apply_light_theme(cx);

        // 创建系统托盘并保存在事件协程生命周期中（零轮询事件驱动唤醒）
        let (tray_tx, mut tray_rx) = tokio::sync::mpsc::unbounded_channel::<TrayAction>();
        let tray_guard = match create_system_tray(tray_tx) {
            Ok(g) => Some(g),
            Err(e) => {
                eprintln!("[流语] 创建系统托盘失败：{}", e);
                None
            }
        };

        // 打开透明跨进程穿透的顶部听写浮条窗口（默认隐藏；精准尺寸与 Win32 样式在 open_window 返回并释放 AppCell 后初始化）
        let initial_overlay = pipeline_for_app.get_overlay_snapshot();
        let init_overlay_pos = initial_overlay.overlay_position.clone();
        let overlay_bounds = Bounds::centered(
            None,
            size(px(OVERLAY_LOGICAL_WIDTH), px(OVERLAY_LOGICAL_HEIGHT)),
            cx,
        );
        let overlay_view_holder: Arc<parking_lot::Mutex<Option<gpui::Entity<OverlayView>>>> =
            Arc::new(parking_lot::Mutex::new(None));
        let overlay_hwnd_holder: Arc<parking_lot::Mutex<isize>> =
            Arc::new(parking_lot::Mutex::new(0));
        let ov_holder_clone = Arc::clone(&overlay_view_holder);
        let ov_hwnd_clone = Arc::clone(&overlay_hwnd_holder);

        let _overlay_window = cx.open_window(
            WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(overlay_bounds)),
                titlebar: None,
                focus: false,
                show: false,
                kind: WindowKind::PopUp,
                is_movable: false,
                is_resizable: false,
                is_minimizable: false,
                window_background: WindowBackgroundAppearance::Transparent,
                ..Default::default()
            },
            move |window, cx| {
                let view = cx.new(|cx| OverlayView::new(initial_overlay, window, cx));
                let hwnd = view.read(cx).hwnd();
                *ov_holder_clone.lock() = Some(view.clone());
                *ov_hwnd_clone.lock() = hwnd;
                view
            },
        );

        // 打开纯浅色主设置窗口（开机自启模式下默认隐藏至系统托盘）
        let main_bounds = Bounds::centered(None, size(px(940.0), px(680.0)), cx);
        let main_view_holder: Arc<parking_lot::Mutex<Option<gpui::Entity<MainWindowView>>>> =
            Arc::new(parking_lot::Mutex::new(None));
        let main_hwnd_holder: Arc<parking_lot::Mutex<isize>> =
            Arc::new(parking_lot::Mutex::new(0));
        let main_scale_holder: Arc<parking_lot::Mutex<f32>> =
            Arc::new(parking_lot::Mutex::new(1.0));
        let mv_holder_clone = Arc::clone(&main_view_holder);
        let mh_holder_clone = Arc::clone(&main_hwnd_holder);
        let ms_holder_clone = Arc::clone(&main_scale_holder);
        let pipeline_for_win = Arc::clone(&pipeline_for_app);

        let main_window = cx
            .open_window(
                WindowOptions {
                    window_bounds: Some(WindowBounds::Windowed(main_bounds)),
                    titlebar: Some(TitlebarOptions {
                        title: Some("流语".into()),
                        ..Default::default()
                    }),
                    focus: !is_autostart,
                    show: !is_autostart,
                    kind: WindowKind::Normal,
                    is_movable: true,
                    is_resizable: true,
                    is_minimizable: true,
                    window_min_size: Some(size(px(780.0), px(560.0))),
                    window_background: WindowBackgroundAppearance::Opaque,
                    ..Default::default()
                },
                move |window, cx| {
                    let main_view = cx.new(|cx| MainWindowView::new(pipeline_for_win, window, cx));
                    let hwnd = main_view.read(cx).hwnd();
                    let scale = window.scale_factor().clamp(1.0, 3.0);
                    *mv_holder_clone.lock() = Some(main_view.clone());
                    *mh_holder_clone.lock() = hwnd;
                    *ms_holder_clone.lock() = scale;

                    // 点击窗口关闭按钮时隐藏至系统托盘（不退出后台听写），并在释放 AppCell 借用后再隐藏底层窗口
                    let view_for_close = main_view.clone();
                    window.on_window_should_close(cx, move |window, cx| {
                        window.blur();
                        view_for_close.update(cx, |v, cx| v.on_window_hidden(cx));
                        cx.spawn(async move |_| {
                            hide_hwnd(hwnd);
                        })
                        .detach();
                        false
                    });

                    cx.new(|cx| Root::new(main_view, window, cx))
                },
            )
            .ok();

        // 0. 窗口初始化后置 Win32 配置（在异步首 tick 释放 AppCell 借用之后执行，确保 WM_SIZE 100% 同步到 GPUI 视口）
        let init_ov_hwnd = *overlay_hwnd_holder.lock();
        let init_main_hwnd = *main_hwnd_holder.lock();
        let init_main_scale = *main_scale_holder.lock();
        cx.spawn(async move |cx| {
            // 初始化顶部浮条无框透明穿透样式、精准逻辑尺寸并保持隐藏
            apply_overlay_hwnd_style(init_ov_hwnd);
            position_overlay_hwnd(
                init_ov_hwnd,
                &init_overlay_pos,
                OVERLAY_LOGICAL_WIDTH,
                OVERLAY_LOGICAL_HEIGHT,
            );
            set_overlay_visible(init_ov_hwnd, false);

            if is_autostart {
                // 开机自启模式：在释放 AppCell 借用后按主屏 DPI 预置 940×680 居中并同步 GPUI 视口，同时保持隐藏
                prepare_hidden_main_hwnd_centered(
                    init_main_hwnd,
                    (940.0 * init_main_scale).round() as i32,
                    (680.0 * init_main_scale).round() as i32,
                );
            } else {
                // 手动启动模式：先让 GPUI 激活并建立首帧，再由 Win32 置前，保证外部启动器拉起也必现主窗
                if let Some(win_handle) = main_window {
                    let _ = cx.update(|cx| {
                        let _ = win_handle.update(cx, |_, window, _| {
                            window.activate_window();
                        });
                    });
                }
                show_and_focus_hwnd(init_main_hwnd);
            }
        })
        .detach();

        // 1. 零轮询系统托盘事件监听协程（点击立即通过 GPUI activate_window + Win32 置前唤醒主窗或安全退出）
        let pipeline_for_tray = Arc::clone(&pipeline_for_app);
        cx.spawn(async move |cx| {
            let _keep_tray_alive = tray_guard;
            while let Some(action) = tray_rx.recv().await {
                match action {
                    TrayAction::OpenMain => {
                        if let Some(win_handle) = main_window {
                            let _ = cx.update(|cx| {
                                let _ = win_handle.update(cx, |_, window, _| {
                                    window.activate_window();
                                });
                            });
                        }
                        let hwnd = *main_hwnd_holder.lock();
                        show_and_focus_hwnd(hwnd);
                    }
                    TrayAction::QuitApp => {
                        pipeline_for_tray.shutdown();
                        let _ = cx.update(|cx| cx.quit());
                        break;
                    }
                }
            }
        })
        .detach();

        // 2. 零轮询 0 ms 管线事件泵：按键后 < 0.1 ms 即刻唤醒 GPUI，并在释放 AppCell 后执行浮条 Win32 定位/显隐
        let mut ui_rx = ui_rx;
        cx.spawn(async move |cx| {
            while let Some(first_ev) = ui_rx.recv().await {
                let mut batch = vec![first_ev];
                while let Ok(ev) = ui_rx.try_recv() {
                    batch.push(ev);
                }

                let ov_opt = overlay_view_holder.lock().clone();
                let mv_opt = main_view_holder.lock().clone();
                let mut pending_overlay_cmd: Option<OverlayWinCmd> = None;

                let _ = cx.update(|cx| {
                    let mut latest_level = None;
                    for ev in batch {
                        match ev {
                            UiEvent::AudioLevel(lvl) => {
                                latest_level = Some(lvl);
                            }
                            UiEvent::OverlayChanged(snap) => {
                                if let Some(ov) = &ov_opt {
                                    let cmd = ov.update(cx, |v, cx| {
                                        v.apply_snapshot(snap.clone(), cx)
                                    });
                                    if cmd.is_some() {
                                        pending_overlay_cmd = cmd;
                                    }
                                }
                                if let Some(mv) = &mv_opt {
                                    mv.update(cx, |v, cx| v.on_overlay_changed(snap, cx));
                                }
                            }
                            UiEvent::SttStatusChanged(st) => {
                                if let Some(mv) = &mv_opt {
                                    mv.update(cx, |v, cx| v.on_stt_status(st, cx));
                                }
                            }
                            UiEvent::DownloadProgress(prog) => {
                                if let Some(mv) = &mv_opt {
                                    mv.update(cx, |v, cx| v.on_download_progress(prog, cx));
                                }
                            }
                            UiEvent::RecordAdded(rec) => {
                                if let Some(mv) = &mv_opt {
                                    mv.update(cx, |v, cx| v.on_record_added(rec, cx));
                                }
                            }
                            UiEvent::ConfigChanged(cfg) => {
                                if let Some(mv) = &mv_opt {
                                    mv.update(cx, |v, cx| v.on_config_changed(cfg, cx));
                                }
                            }
                            UiEvent::MicMonitoringChanged(active) => {
                                if let Some(mv) = &mv_opt {
                                    mv.update(cx, |v, cx| v.on_mic_monitoring_changed(active, cx));
                                }
                            }
                            UiEvent::Notice { message, is_error } => {
                                if let Some(mv) = &mv_opt {
                                    mv.update(cx, |v, cx| v.on_notice(message, is_error, cx));
                                }
                            }
                        }
                    }
                    if let Some(lvl) = latest_level {
                        if let Some(ov) = &ov_opt {
                            ov.update(cx, |v, _| v.push_audio_level(lvl.clone()));
                        }
                        if let Some(mv) = &mv_opt {
                            mv.update(cx, |v, cx| v.on_audio_level(lvl, cx));
                        }
                    }
                });

                // 在释放 GPUI AppCell 借用后执行浮条 Win32 样式/精准尺寸/跨屏居中与显隐，确保 WM_SIZE / WM_SHOWWINDOW 永不被吞
                if let Some(cmd) = pending_overlay_cmd {
                    cmd.execute();
                }
            }
        })
        .detach();
    });

    pipeline.shutdown();
}
