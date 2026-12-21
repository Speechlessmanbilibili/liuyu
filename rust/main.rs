//! 流语纯 Rust + GPUI 原生桌面听写助手主入口。
//!
//! 架构特点：
//! - 100% 纯 Rust 单二进制（零 Python、零 WebView2、零本地监听端口）；
//! - 顶部听写悬浮条在待机与退场完毕后彻底隐藏无痕，按下快捷键瞬间以原生 DirectComposition 零硬直弹入并播放原生硬件 VSync 满刷新率物理动效；
//! - 开机静默自启（--autostart）基于免管理员当前用户登录计划任务与桌面同秒启动，且物理上不创建任何主窗口（零闪烁、零任务栏、零 Alt+Tab），仅在点托盘或手动再启时按需懒创建主设置窗；
//! - 所有 Win32 窗口样式、尺寸、定位与显隐均在释放 GPUI AppCell 借用后执行，彻底避免同步消息重入丢弃视口更新；
//! - 支持 Windows 命名事件单实例精准唤醒、免管理员登录计划任务开机自启与早启动托盘挂载重试。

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
use std::time::Duration;

use gpui::{
    px, size, App, AppContext, Application, Bounds, Entity, TitlebarOptions,
    WindowBackgroundAppearance, WindowBounds, WindowHandle, WindowKind, WindowOptions,
};
use gpui_component::Root;

use crate::pipeline::{DictationPipeline, UiEvent};
use crate::ui::main_window::MainWindowView;
use crate::ui::overlay::{
    OverlayView, OverlayWinCmd, OVERLAY_LOGICAL_HEIGHT, OVERLAY_LOGICAL_WIDTH,
};
use crate::ui::theme::apply_light_theme;
use crate::windows_app::{
    acquire_single_instance_or_focus, apply_autostart_enabled, apply_overlay_hwnd_style,
    create_system_tray, hide_hwnd, is_shell_tray_ready,
    migrate_autostart_to_fast_task_if_enabled, position_overlay_hwnd, set_overlay_visible,
    show_and_focus_hwnd, start_single_instance_wake_listener, SystemTrayGuard, TrayAction,
};

/// 懒创建或直接唤醒主设置窗口；返回窗口句柄供释放 AppCell 借用后执行 Win32 置前
fn ensure_main_window_open(
    cx: &mut App,
    pipeline: &Arc<DictationPipeline>,
    main_window_holder: &Arc<parking_lot::Mutex<Option<WindowHandle<Root>>>>,
    main_view_holder: &Arc<parking_lot::Mutex<Option<Entity<MainWindowView>>>>,
    main_hwnd_holder: &Arc<parking_lot::Mutex<isize>>,
) -> isize {
    if let Some(win_handle) = *main_window_holder.lock() {
        if win_handle
            .update(cx, |_, window, _| {
                window.activate_window();
            })
            .is_ok()
        {
            if let Some(mv) = main_view_holder.lock().clone() {
                mv.update(cx, |v, cx| v.on_window_shown(cx));
            }
            return *main_hwnd_holder.lock();
        }
        // 若旧窗口句柄已被外部异常销毁，清理失效缓存后自动走下方懒重建流程
        *main_window_holder.lock() = None;
        *main_view_holder.lock() = None;
        *main_hwnd_holder.lock() = 0;
    }

    let main_bounds = Bounds::centered(None, size(px(940.0), px(680.0)), cx);
    let mv_holder_clone = Arc::clone(main_view_holder);
    let mh_holder_clone = Arc::clone(main_hwnd_holder);
    let pipeline_for_win = Arc::clone(pipeline);

    if let Ok(win_handle) = cx.open_window(
        WindowOptions {
            window_bounds: Some(WindowBounds::Windowed(main_bounds)),
            titlebar: Some(TitlebarOptions {
                title: Some("流语".into()),
                ..Default::default()
            }),
            focus: true,
            show: true,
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
            *mv_holder_clone.lock() = Some(main_view.clone());
            *mh_holder_clone.lock() = hwnd;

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
    ) {
        *main_window_holder.lock() = Some(win_handle);
        let _ = win_handle.update(cx, |_, window, _| {
            window.activate_window();
        });
    }

    *main_hwnd_holder.lock()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();

    // 0. 供安装向导调用的无界面自启管理子命令（跳过 argv[0]，零窗口、零互斥锁阻塞、执行完毕即退出）
    if args.iter().skip(1).any(|a| a.eq_ignore_ascii_case("--enable-autostart")) {
        let _ = apply_autostart_enabled(true);
        return;
    }
    if args.iter().skip(1).any(|a| a.eq_ignore_ascii_case("--migrate-autostart")) {
        let _ = migrate_autostart_to_fast_task_if_enabled(true);
        return;
    }
    if args.iter().skip(1).any(|a| a.eq_ignore_ascii_case("--disable-autostart")) {
        let _ = apply_autostart_enabled(false);
        return;
    }

    let is_autostart = args.iter().skip(1).any(|a| a.eq_ignore_ascii_case("--autostart"));

    // 1. 单实例互斥检查并立即预创建命名唤醒事件：手动启动精准唤醒（兼容无主窗态），重复自启则静默退出
    let mut single_instance_guard = match acquire_single_instance_or_focus(is_autostart) {
        Some(g) => g,
        None => return,
    };

    // 若当前仍在使用旧版慢速注册表 Run 项自启，后台异步无感升级为免管理员极速登录计划任务
    std::thread::Builder::new()
        .name("liuyu-autostart-mig".into())
        .spawn(|| {
            let _ = migrate_autostart_to_fast_task_if_enabled(false);
        })
        .ok();

    // 2. 启动纯 Rust 听写核心管线（后台预热本地千问 0.6B 引擎，并安装全局快捷键钩子）
    let (pipeline, ui_rx) = match DictationPipeline::create() {
        Ok(pair) => pair,
        Err(err) => {
            eprintln!("[流语] 启动核心听写引擎失败：{}", err);
            return;
        }
    };

    // 3. 启动 GPUI 原生桌面事件循环
    let pipeline_for_app = Arc::clone(&pipeline);
    let (tray_tx, mut tray_rx) = tokio::sync::mpsc::unbounded_channel::<TrayAction>();
    let wake_guard = start_single_instance_wake_listener(&mut single_instance_guard, tray_tx.clone());
    Application::new().run(move |cx: &mut App| {
        gpui_component::init(cx);
        apply_light_theme(cx);

        // 统一托盘点击与命名事件单实例唤醒通道（零轮询事件驱动）
        let tray_holder: Arc<parking_lot::Mutex<Option<SystemTrayGuard>>> =
            Arc::new(parking_lot::Mutex::new(None));

        // 若任务栏已就绪则立即挂载系统托盘；若开机极早登录时任务栏尚未初始化完毕，阶梯重试最长约 42 秒安全挂载
        if !is_autostart || is_shell_tray_ready() {
            if let Ok(g) = create_system_tray(tray_tx.clone()) {
                *tray_holder.lock() = Some(g);
            }
        }
        if tray_holder.lock().is_none() {
            let tray_holder_retry = Arc::clone(&tray_holder);
            let tray_tx_retry = tray_tx.clone();
            cx.spawn(async move |cx| {
                for attempt in 0..90 {
                    let wait_ms = if attempt < 10 { 200 } else { 500 };
                    cx.background_executor()
                        .timer(Duration::from_millis(wait_ms))
                        .await;
                    if !is_shell_tray_ready() {
                        continue;
                    }
                    let mounted = cx
                        .update(|_| {
                            if tray_holder_retry.lock().is_some() {
                                return true;
                            }
                            match create_system_tray(tray_tx_retry.clone()) {
                                Ok(g) => {
                                    *tray_holder_retry.lock() = Some(g);
                                    true
                                }
                                Err(_) => false,
                            }
                        })
                        .unwrap_or(false);
                    if mounted {
                        break;
                    }
                }
            })
            .detach();
        }

        // 打开透明跨进程穿透的顶部听写浮条窗口（默认隐藏且为 WS_EX_TOOLWINDOW，不入任务栏与 Alt+Tab；保持 GPUI 循环常驻并确保按键 < 1 ms 弹入）
        let initial_overlay = pipeline_for_app.get_overlay_snapshot();
        let init_overlay_pos = initial_overlay.overlay_position.clone();
        let overlay_bounds = Bounds::centered(
            None,
            size(px(OVERLAY_LOGICAL_WIDTH), px(OVERLAY_LOGICAL_HEIGHT)),
            cx,
        );
        let overlay_view_holder: Arc<parking_lot::Mutex<Option<Entity<OverlayView>>>> =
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

        // 主设置窗口句柄容器：开机静默自启（--autostart）时物理上根本不创建主窗口，仅在手动启动、点托盘或再启唤醒时按需懒创建
        let main_window_holder: Arc<parking_lot::Mutex<Option<WindowHandle<Root>>>> =
            Arc::new(parking_lot::Mutex::new(None));
        let main_view_holder: Arc<parking_lot::Mutex<Option<Entity<MainWindowView>>>> =
            Arc::new(parking_lot::Mutex::new(None));
        let main_hwnd_holder: Arc<parking_lot::Mutex<isize>> =
            Arc::new(parking_lot::Mutex::new(0));

        if !is_autostart {
            let _ = ensure_main_window_open(
                cx,
                &pipeline_for_app,
                &main_window_holder,
                &main_view_holder,
                &main_hwnd_holder,
            );
        }

        // 0. 窗口初始化后置 Win32 配置（在异步首 tick 释放 AppCell 借用之后执行，确保 WM_SIZE 100% 同步到 GPUI 视口）
        let init_ov_hwnd = *overlay_hwnd_holder.lock();
        let init_main_hwnd = *main_hwnd_holder.lock();
        cx.spawn(async move |_| {
            // 初始化顶部浮条无框透明穿透样式、精准逻辑尺寸并保持隐藏
            apply_overlay_hwnd_style(init_ov_hwnd);
            position_overlay_hwnd(
                init_ov_hwnd,
                &init_overlay_pos,
                OVERLAY_LOGICAL_WIDTH,
                OVERLAY_LOGICAL_HEIGHT,
            );
            set_overlay_visible(init_ov_hwnd, false);

            // 手动启动模式由 Win32 置前，保证外部启动器拉起也必现主窗；开机自启模式物理无主窗，无需操作
            if !is_autostart && init_main_hwnd != 0 {
                show_and_focus_hwnd(init_main_hwnd);
            }
        })
        .detach();

        // 1. 零轮询系统托盘与单实例唤醒监听协程（点击托盘或手动再启时按需懒创建/置前主窗，或安全退出）
        let pipeline_for_tray = Arc::clone(&pipeline_for_app);
        let tray_holder_keep = Arc::clone(&tray_holder);
        let mw_holder_tray = Arc::clone(&main_window_holder);
        let mv_holder_tray = Arc::clone(&main_view_holder);
        let mh_holder_tray = Arc::clone(&main_hwnd_holder);
        cx.spawn(async move |cx| {
            let _keep_wake_alive = wake_guard;
            let _keep_tray_holder = tray_holder_keep;
            while let Some(action) = tray_rx.recv().await {
                match action {
                    TrayAction::OpenMain => {
                        let hwnd = cx
                            .update(|cx| {
                                ensure_main_window_open(
                                    cx,
                                    &pipeline_for_tray,
                                    &mw_holder_tray,
                                    &mv_holder_tray,
                                    &mh_holder_tray,
                                )
                            })
                            .unwrap_or(0);
                        if hwnd != 0 {
                            show_and_focus_hwnd(hwnd);
                        }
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
