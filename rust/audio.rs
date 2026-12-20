//! 纯 Rust WASAPI 低延迟音频采集引擎（基于 cpal 专属宿主线程架构）。
//!
//! 关键工程保证：
//! 1. cpal::Stream 由专属宿主线程独占持有，通过 channel 接收开关麦指令，彻底杜绝跨线程 drop 与 AB-BA 死锁；
//! 2. 音频回调仅接触 data_lock，做实时线性重采样至 16 kHz 单声道并计算平滑 RMS 与 9 频段均衡器能量；
//! 3. 默认 keep_mic_warm = false，非录音且非测麦时立即释放设备句柄，系统任务栏不显示持续占麦。

use std::collections::VecDeque;
use std::f32::consts::PI;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{Device, SampleFormat, Stream, StreamConfig};
use crossbeam_channel::{Receiver, Sender};
use parking_lot::Mutex;

pub const TARGET_SAMPLE_RATE: u32 = 16_000;
/// 9 频段人声中心频率（Hz），用于顶部悬浮条苹果风声纹动画
const EQ_BAND_FREQS: [f32; 9] = [140.0, 220.0, 340.0, 520.0, 820.0, 1250.0, 1950.0, 3000.0, 4600.0];

#[derive(Clone, Debug)]
pub struct AudioDeviceInfo {
    /// 供界面展示的清洗后友好名称
    pub display_name: String,
    /// cpal 底层真实设备名，用于精确匹配打开
    pub raw_name: String,
    pub is_default: bool,
}

#[derive(Clone, Debug)]
pub struct AudioLevel {
    pub rms: f32,
    pub bands: [f32; 9],
}

impl Default for AudioLevel {
    fn default() -> Self {
        Self {
            rms: 0.0,
            bands: [0.0; 9],
        }
    }
}

/// 清洗 Windows 蓝牙免提等多行 INF 原始设备名称，提取可读设备名
pub fn clean_device_display_name(raw: &str) -> String {
    let normalized = raw.replace("\r\n", "\n");
    let lines: Vec<&str> = normalized
        .lines()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if lines.is_empty() {
        return "未知麦克风".to_string();
    }

    let joined = lines.join(" ");
    let lower = joined.to_ascii_lowercase();
    if lower.contains("@system32\\drivers\\") || lower.contains("bthhfenum.inf") {
        // 提取括号中的真实蓝牙耳机名称，例如 "耳机 (AirPods Hands-Free AG Audio)"
        if let Some(start) = joined.rfind('(') {
            if let Some(end) = joined[start + 1..].find(')') {
                let inner = joined[start + 1..start + 1 + end].trim();
                if !inner.is_empty() {
                    return format!("蓝牙免提（{}）", inner);
                }
            }
        }
        if let Some(last) = lines.last() {
            if !last.contains('@') && !last.contains('\\') {
                return format!("蓝牙免提（{}）", last);
            }
        }
        return "蓝牙免提麦克风".to_string();
    }

    // 过滤可能混入的尾部零字符或冗余空白
    let cleaned = lines[0].trim_matches('\0').trim();
    if cleaned.is_empty() {
        "未知麦克风".to_string()
    } else {
        cleaned.to_string()
    }
}

/// 枚举本机可用的 WASAPI 录音设备列表（已去重并跳过通用声音映射器）
pub fn list_input_devices() -> Vec<AudioDeviceInfo> {
    let host = cpal::default_host();
    let default_name = host
        .default_input_device()
        .and_then(|d| d.name().ok())
        .unwrap_or_default();

    let Ok(devices) = host.input_devices() else {
        return Vec::new();
    };

    let mut result = Vec::new();
    let mut seen_raw = std::collections::HashSet::new();
    for dev in devices {
        let Ok(raw_name) = dev.name() else {
            continue;
        };
        let trimmed = raw_name.trim();
        if trimmed.is_empty() {
            continue;
        }
        let lower = trimmed.to_ascii_lowercase();
        if lower.contains("sound mapper") || lower.contains("声音映射器") {
            continue;
        }
        if !seen_raw.insert(raw_name.clone()) {
            continue;
        }
        // 确保设备确实支持默认输入格式，避开无效虚拟端点
        if dev.default_input_config().is_err() {
            continue;
        }
        let is_default = !default_name.is_empty() && raw_name == default_name;
        result.push(AudioDeviceInfo {
            display_name: clean_device_display_name(&raw_name),
            raw_name,
            is_default,
        });
    }

    // 默认设备排到最前，便于界面快速识别
    result.sort_by(|a, b| b.is_default.cmp(&a.is_default).then(a.display_name.cmp(&b.display_name)));
    result
}

fn find_input_device(device_spec: &str) -> Result<Device, String> {
    let host = cpal::default_host();
    let spec = device_spec.trim();
    if !spec.is_empty() {
        if let Ok(devices) = host.input_devices() {
            let mut matched_by_clean: Option<Device> = None;
            for dev in devices {
                if let Ok(name) = dev.name() {
                    if name == spec {
                        return Ok(dev);
                    }
                    if matched_by_clean.is_none() && clean_device_display_name(&name) == spec {
                        matched_by_clean = Some(dev);
                    }
                }
            }
            if let Some(dev) = matched_by_clean {
                return Ok(dev);
            }
        }
    }
    host.default_input_device()
        .ok_or_else(|| "未检测到可用的系统麦克风设备".to_string())
}

/// 轻量级多频段 Goertzel 块能量分析器，专门为 16 kHz 人声驱动 9 柱声纹
struct EqAnalyzer {
    coeffs: [f32; 9],
    smoothed_rms: f32,
    smoothed_bands: [f32; 9],
    recent_16k: Vec<f32>,
    last_emit: Instant,
}

impl EqAnalyzer {
    fn new() -> Self {
        let mut coeffs = [0.0f32; 9];
        for (i, &freq) in EQ_BAND_FREQS.iter().enumerate() {
            let omega = 2.0 * PI * freq / TARGET_SAMPLE_RATE as f32;
            coeffs[i] = 2.0 * omega.cos();
        }
        Self {
            coeffs,
            smoothed_rms: 0.0,
            smoothed_bands: [0.0; 9],
            recent_16k: Vec::with_capacity(512),
            last_emit: Instant::now() - Duration::from_millis(100),
        }
    }

    fn reset(&mut self) {
        self.smoothed_rms = 0.0;
        self.smoothed_bands = [0.0; 9];
        self.recent_16k.clear();
    }

    /// 喂入新采样的 16 kHz 单声道数据；每约 16 ms（约 60 FPS）产出一帧高灵敏度平滑电平
    fn push_and_maybe_emit(&mut self, samples: &[f32]) -> Option<AudioLevel> {
        self.recent_16k.extend_from_slice(samples);
        // 仅保留最新 320 帧（20 ms 窗口）用于频谱估计，避免旧能量拖尾
        if self.recent_16k.len() > 640 {
            let drain_len = self.recent_16k.len() - 320;
            self.recent_16k.drain(..drain_len);
        }

        if self.last_emit.elapsed() < Duration::from_millis(16) || self.recent_16k.len() < 160 {
            return None;
        }
        self.last_emit = Instant::now();

        let n = self.recent_16k.len().min(320);
        let slice = &self.recent_16k[self.recent_16k.len() - n..];

        let mut energy = 0.0f64;
        for &s in slice {
            if s.is_finite() {
                energy += (s as f64) * (s as f64);
            }
        }
        let raw_rms = ((energy / n as f64).sqrt() as f32).clamp(0.0, 1.0);
        // 轻噪声门限压低静默底噪，人声开口立刻灵敏跃起，拉开静默与说话的波浪动态对比度
        let gated_rms = (raw_rms - 0.0035).max(0.0);
        let mapped_rms = ((gated_rms * 11.5).powf(0.68)).clamp(0.0, 1.0);
        if mapped_rms > self.smoothed_rms {
            self.smoothed_rms = self.smoothed_rms * 0.25 + mapped_rms * 0.75;
        } else {
            self.smoothed_rms = self.smoothed_rms * 0.68 + mapped_rms * 0.32;
        }

        let norm = (n as f32) * 0.5;
        let voice_gate = if raw_rms > 0.004 { 1.0 } else { 0.15 };
        for b in 0..9 {
            let coeff = self.coeffs[b];
            let mut s0;
            let mut s1 = 0.0f32;
            let mut s2 = 0.0f32;
            for (idx, &sample) in slice.iter().enumerate() {
                // 加汉宁窗抑制频谱泄漏
                let w = 0.5 - 0.5 * (2.0 * PI * idx as f32 / n as f32).cos();
                let x = if sample.is_finite() { sample * w } else { 0.0 };
                s0 = x + coeff * s1 - s2;
                s2 = s1;
                s1 = s0;
            }
            let power = (s1 * s1 + s2 * s2 - coeff * s1 * s2).max(0.0);
            let mag = power.sqrt() / norm.max(1.0);
            // 高频自然衰减，给中高频段适度补偿以获得立体饱满的波浪起伏
            let gain = 9.5 + (b as f32) * 1.6;
            let val = (((mag * gain * voice_gate).powf(0.64))).clamp(0.0, 1.0);
            let cur = self.smoothed_bands[b];
            self.smoothed_bands[b] = if val > cur {
                cur * 0.24 + val * 0.76
            } else {
                cur * 0.68 + val * 0.32
            };
        }

        Some(AudioLevel {
            rms: if self.smoothed_rms.is_finite() {
                self.smoothed_rms
            } else {
                0.0
            },
            bands: self.smoothed_bands.map(|v| if v.is_finite() { v } else { 0.0 }),
        })
    }
}

/// 连续相位线性重采样器（任意设备采样率 -> 16 kHz 单声道）
struct LinearResampler {
    in_rate: u32,
    phase: f64,
    prev_sample: f32,
    has_prev: bool,
}

impl LinearResampler {
    fn new(in_rate: u32) -> Self {
        Self {
            in_rate: in_rate.max(8_000),
            phase: 0.0,
            prev_sample: 0.0,
            has_prev: false,
        }
    }

    fn process_mono(&mut self, input: &[f32], out: &mut Vec<f32>) {
        if input.is_empty() {
            return;
        }
        if self.in_rate == TARGET_SAMPLE_RATE {
            out.extend_from_slice(input);
            self.prev_sample = *input.last().unwrap_or(&0.0);
            self.has_prev = true;
            return;
        }

        let step = self.in_rate as f64 / TARGET_SAMPLE_RATE as f64;
        if !self.has_prev {
            self.prev_sample = input[0];
            self.has_prev = true;
        }

        let len = input.len();
        while self.phase < len as f64 {
            let idx = self.phase.floor() as isize;
            let frac = (self.phase - idx as f64) as f32;
            let s0 = if idx <= 0 {
                self.prev_sample
            } else {
                input[(idx - 1) as usize]
            };
            let s1 = input[idx.clamp(0, (len - 1) as isize) as usize];
            let interp = s0 + (s1 - s0) * frac;
            out.push(if interp.is_finite() { interp } else { 0.0 });
            self.phase += step;
        }
        self.phase -= len as f64;
        self.prev_sample = input[len - 1];
    }
}

struct SharedAudioData {
    recording: bool,
    monitoring: bool,
    pre_roll_cap: usize,
    pre_roll: VecDeque<f32>,
    recorded: Vec<f32>,
    analyzer: EqAnalyzer,
}

impl SharedAudioData {
    fn new(pre_roll_ms: u32) -> Self {
        let cap = ((TARGET_SAMPLE_RATE as u64 * pre_roll_ms as u64) / 1000) as usize;
        Self {
            recording: false,
            monitoring: false,
            pre_roll_cap: cap,
            pre_roll: VecDeque::with_capacity(cap),
            recorded: Vec::new(),
            analyzer: EqAnalyzer::new(),
        }
    }
}

enum HostCommand {
    StartRecording {
        session_id: u64,
        reply: Sender<Result<(), String>>,
    },
    StopRecording {
        session_id: u64,
        reply: Sender<Vec<f32>>,
    },
    CancelRecording {
        session_id: u64,
        reply: Sender<()>,
    },
    SetMonitoring {
        enabled: bool,
        reply: Sender<Result<(), String>>,
    },
    Reconfigure {
        device_name: String,
        keep_mic_warm: bool,
        pre_roll_ms: u32,
        reply: Sender<Result<(), String>>,
    },
    Shutdown,
}

type LevelCallback = Arc<dyn Fn(AudioLevel) + Send + Sync>;

/// 线程安全、零死锁的按需 WASAPI 录音器
pub struct AudioRecorder {
    cmd_tx: Sender<HostCommand>,
    shared: Arc<Mutex<SharedAudioData>>,
    is_recording_flag: Arc<AtomicBool>,
    host_thread: Mutex<Option<thread::JoinHandle<()>>>,
}

impl AudioRecorder {
    pub fn new(
        device_name: String,
        keep_mic_warm: bool,
        pre_roll_ms: u32,
        on_level: LevelCallback,
    ) -> Self {
        let (cmd_tx, cmd_rx) = crossbeam_channel::unbounded();
        let shared = Arc::new(Mutex::new(SharedAudioData::new(pre_roll_ms)));
        let is_recording_flag = Arc::new(AtomicBool::new(false));

        let shared_bg = Arc::clone(&shared);
        let flag_bg = Arc::clone(&is_recording_flag);
        let handle = thread::Builder::new()
            .name("liuyu-audio-host".into())
            .spawn(move || {
                audio_host_loop(
                    cmd_rx,
                    shared_bg,
                    flag_bg,
                    device_name,
                    keep_mic_warm,
                    on_level,
                );
            })
            .expect("启动音频宿主线程失败");

        Self {
            cmd_tx,
            shared,
            is_recording_flag,
            host_thread: Mutex::new(Some(handle)),
        }
    }

    pub fn is_recording(&self) -> bool {
        self.is_recording_flag.load(Ordering::Acquire)
    }

    /// 异步启动或直接请求宿主线程开启采集；携带 session_id 防止跨会话误操作
    pub fn start_recording(&self, session_id: u64) -> Result<(), String> {
        let (tx, rx) = crossbeam_channel::bounded(1);
        self.cmd_tx
            .send(HostCommand::StartRecording {
                session_id,
                reply: tx,
            })
            .map_err(|_| "音频宿主线程已退出".to_string())?;
        rx.recv_timeout(Duration::from_secs(3))
            .map_err(|_| "打开麦克风超时".to_string())?
    }

    /// 停止录音并返回完整的 16 kHz 单声道音频切片（仅当匹配当前活跃 session_id 时执行）
    pub fn stop_recording(&self, session_id: u64) -> Vec<f32> {
        let (tx, rx) = crossbeam_channel::bounded(1);
        if self
            .cmd_tx
            .send(HostCommand::StopRecording {
                session_id,
                reply: tx,
            })
            .is_err()
        {
            return Vec::new();
        }
        rx.recv_timeout(Duration::from_secs(2)).unwrap_or_default()
    }

    /// 取消当前录音并丢弃音频缓冲（仅当匹配当前活跃 session_id 时执行，绝不误杀新会话麦克风）
    pub fn cancel_recording(&self, session_id: u64) {
        let (tx, rx) = crossbeam_channel::bounded(1);
        if self
            .cmd_tx
            .send(HostCommand::CancelRecording {
                session_id,
                reply: tx,
            })
            .is_ok()
        {
            let _ = rx.recv_timeout(Duration::from_secs(2));
        }
    }

    /// 拷贝当前录音缓冲快照供流式增量转写线程使用（绝不与音频流开关锁冲突）
    pub fn snapshot_audio(&self) -> Vec<f32> {
        let g = self.shared.lock();
        if !g.recording {
            return Vec::new();
        }
        g.recorded.clone()
    }

    /// 开启或关闭“麦克风实时测音”模式（仅测音或录音时才占用设备）
    pub fn set_monitoring(&self, enabled: bool) -> Result<(), String> {
        let (tx, rx) = crossbeam_channel::bounded(1);
        self.cmd_tx
            .send(HostCommand::SetMonitoring { enabled, reply: tx })
            .map_err(|_| "音频宿主线程已退出".to_string())?;
        rx.recv_timeout(Duration::from_secs(3))
            .map_err(|_| "切换麦克风测音超时".to_string())?
    }

    /// 更新麦克风设备、常驻预热开关或预卷时长
    pub fn reconfigure(
        &self,
        device_name: String,
        keep_mic_warm: bool,
        pre_roll_ms: u32,
    ) -> Result<(), String> {
        let (tx, rx) = crossbeam_channel::bounded(1);
        self.cmd_tx
            .send(HostCommand::Reconfigure {
                device_name,
                keep_mic_warm,
                pre_roll_ms,
                reply: tx,
            })
            .map_err(|_| "音频宿主线程已退出".to_string())?;
        rx.recv_timeout(Duration::from_secs(3))
            .map_err(|_| "更新麦克风配置超时".to_string())?
    }

    pub fn shutdown(&self) {
        let _ = self.cmd_tx.send(HostCommand::Shutdown);
        if let Some(h) = self.host_thread.lock().take() {
            let _ = h.join();
        }
    }
}

impl Drop for AudioRecorder {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn open_input_stream(
    device_spec: &str,
    shared: Arc<Mutex<SharedAudioData>>,
    on_level: LevelCallback,
) -> Result<Stream, String> {
    let device = find_input_device(device_spec)?;
    let supported = device
        .default_input_config()
        .map_err(|e| format!("读取麦克风默认格式失败：{}", e))?;
    let channels = supported.channels().max(1) as usize;
    let in_rate = supported.sample_rate().0;
    let sample_format = supported.sample_format();
    let config: StreamConfig = supported.into();

    let err_fn = |err| {
        eprintln!("[流语音频] 输入流回调异常：{}", err);
    };

    let resampler = Mutex::new(LinearResampler::new(in_rate));
    let mono_scratch = Mutex::new(Vec::<f32>::with_capacity(2048));
    let resampled_scratch = Mutex::new(Vec::<f32>::with_capacity(1024));

    let process_mono_slice = move |mono: &[f32]| {
        let mut out_16k = resampled_scratch.lock();
        out_16k.clear();
        resampler.lock().process_mono(mono, &mut out_16k);
        if out_16k.is_empty() {
            return;
        }

        let maybe_level = {
            let mut g = shared.lock();
            if g.recording {
                g.recorded.extend_from_slice(&out_16k);
                g.analyzer.push_and_maybe_emit(&out_16k)
            } else {
                if g.pre_roll_cap > 0 {
                    for &s in out_16k.iter() {
                        if g.pre_roll.len() >= g.pre_roll_cap {
                            g.pre_roll.pop_front();
                        }
                        g.pre_roll.push_back(s);
                    }
                }
                if g.monitoring {
                    g.analyzer.push_and_maybe_emit(&out_16k)
                } else {
                    None
                }
            }
        };

        if let Some(level) = maybe_level {
            on_level(level);
        }
    };

    let stream = match sample_format {
        SampleFormat::F32 => device.build_input_stream(
            &config,
            move |data: &[f32], _| {
                let mut mono = mono_scratch.lock();
                mono.clear();
                if channels == 1 {
                    mono.extend_from_slice(data);
                } else {
                    for frame in data.chunks_exact(channels) {
                        let sum: f32 = frame.iter().copied().sum();
                        mono.push(sum / channels as f32);
                    }
                }
                process_mono_slice(&mono);
            },
            err_fn,
            None,
        ),
        SampleFormat::I16 => device.build_input_stream(
            &config,
            move |data: &[i16], _| {
                let mut mono = mono_scratch.lock();
                mono.clear();
                if channels == 1 {
                    mono.extend(data.iter().map(|&s| s as f32 / 32768.0));
                } else {
                    for frame in data.chunks_exact(channels) {
                        let sum: f32 = frame.iter().map(|&s| s as f32 / 32768.0).sum();
                        mono.push(sum / channels as f32);
                    }
                }
                process_mono_slice(&mono);
            },
            err_fn,
            None,
        ),
        SampleFormat::I32 => device.build_input_stream(
            &config,
            move |data: &[i32], _| {
                let mut mono = mono_scratch.lock();
                mono.clear();
                let scale = 1.0f32 / 2_147_483_648.0f32;
                if channels == 1 {
                    mono.extend(data.iter().map(|&s| s as f32 * scale));
                } else {
                    for frame in data.chunks_exact(channels) {
                        let sum: f32 = frame.iter().map(|&s| s as f32 * scale).sum();
                        mono.push(sum / channels as f32);
                    }
                }
                process_mono_slice(&mono);
            },
            err_fn,
            None,
        ),
        SampleFormat::U16 => device.build_input_stream(
            &config,
            move |data: &[u16], _| {
                let mut mono = mono_scratch.lock();
                mono.clear();
                for frame in data.chunks_exact(channels) {
                    let sum: f32 = frame
                        .iter()
                        .map(|&s| (s as f32 - 32768.0) / 32768.0)
                        .sum();
                    mono.push(sum / channels as f32);
                }
                process_mono_slice(&mono);
            },
            err_fn,
            None,
        ),
        other => {
            return Err(format!("不支持的麦克风采样格式：{:?}", other));
        }
    }
    .map_err(|e| format!("创建麦克风输入流失败：{}", e))?;

    stream
        .play()
        .map_err(|e| format!("启动麦克风采集失败：{}", e))?;
    Ok(stream)
}

fn audio_host_loop(
    cmd_rx: Receiver<HostCommand>,
    shared: Arc<Mutex<SharedAudioData>>,
    is_recording_flag: Arc<AtomicBool>,
    mut device_name: String,
    mut keep_mic_warm: bool,
    on_level: LevelCallback,
) {
    let mut active_stream: Option<Stream> = None;
    let mut active_session_id: u64 = 0;
    let mut max_session_id: u64 = 0;

    if keep_mic_warm {
        match open_input_stream(&device_name, Arc::clone(&shared), Arc::clone(&on_level)) {
            Ok(s) => active_stream = Some(s),
            Err(e) => eprintln!("[流语音频] 常驻预热开麦失败：{}", e),
        }
    }

    let maybe_release_stream = |stream: &mut Option<Stream>,
                                keep_warm: bool,
                                shared_ref: &Arc<Mutex<SharedAudioData>>| {
        let need_stream = {
            let g = shared_ref.lock();
            keep_warm || g.recording || g.monitoring
        };
        if !need_stream {
            // 先停止并释放底层 WASAPI 流，再清空 pre_roll，确保旧回调不会在停流瞬间写入残留帧
            stream.take();
            shared_ref.lock().pre_roll.clear();
        }
    };

    while let Ok(cmd) = cmd_rx.recv() {
        match cmd {
            HostCommand::StartRecording { session_id, reply } => {
                // 严格校验 session_id 单调递增，彻底杜绝延迟调度的旧开麦线程覆盖或误杀新会话麦克风
                if session_id <= max_session_id {
                    let _ = reply.send(Err("录音会话已过期".to_string()));
                    continue;
                }
                max_session_id = session_id;
                active_session_id = session_id;
                {
                    let mut g = shared.lock();
                    g.recorded.clear();
                    if g.pre_roll_cap > 0 && !g.pre_roll.is_empty() {
                        let pre: Vec<f32> = g.pre_roll.drain(..).collect();
                        g.recorded.extend(pre);
                    }
                    g.analyzer.reset();
                    g.recording = true;
                }
                is_recording_flag.store(true, Ordering::Release);

                if active_stream.is_none() {
                    match open_input_stream(
                        &device_name,
                        Arc::clone(&shared),
                        Arc::clone(&on_level),
                    ) {
                        Ok(s) => {
                            active_stream = Some(s);
                            let _ = reply.send(Ok(()));
                        }
                        Err(e) => {
                            shared.lock().recording = false;
                            is_recording_flag.store(false, Ordering::Release);
                            active_session_id = 0;
                            let _ = reply.send(Err(e));
                        }
                    }
                } else {
                    let _ = reply.send(Ok(()));
                }
            }
            HostCommand::StopRecording { session_id, reply } => {
                if session_id > max_session_id {
                    max_session_id = session_id;
                }
                if session_id != 0 && active_session_id != session_id {
                    let _ = reply.send(Vec::new());
                    continue;
                }
                active_session_id = 0;
                let samples = {
                    let mut g = shared.lock();
                    g.recording = false;
                    g.analyzer.reset();
                    std::mem::take(&mut g.recorded)
                };
                is_recording_flag.store(false, Ordering::Release);
                maybe_release_stream(&mut active_stream, keep_mic_warm, &shared);
                let _ = reply.send(samples);
            }
            HostCommand::CancelRecording { session_id, reply } => {
                if session_id > max_session_id {
                    max_session_id = session_id;
                }
                if session_id != 0 && active_session_id != session_id {
                    let _ = reply.send(());
                    continue;
                }
                active_session_id = 0;
                {
                    let mut g = shared.lock();
                    g.recording = false;
                    g.recorded.clear();
                    g.analyzer.reset();
                }
                is_recording_flag.store(false, Ordering::Release);
                maybe_release_stream(&mut active_stream, keep_mic_warm, &shared);
                let _ = reply.send(());
            }
            HostCommand::SetMonitoring { enabled, reply } => {
                {
                    let mut g = shared.lock();
                    g.monitoring = enabled;
                    if !enabled {
                        g.analyzer.reset();
                    }
                }
                if enabled && active_stream.is_none() {
                    match open_input_stream(
                        &device_name,
                        Arc::clone(&shared),
                        Arc::clone(&on_level),
                    ) {
                        Ok(s) => {
                            active_stream = Some(s);
                            let _ = reply.send(Ok(()));
                        }
                        Err(e) => {
                            shared.lock().monitoring = false;
                            let _ = reply.send(Err(e));
                        }
                    }
                } else {
                    maybe_release_stream(&mut active_stream, keep_mic_warm, &shared);
                    let _ = reply.send(Ok(()));
                }
            }
            HostCommand::Reconfigure {
                device_name: new_dev,
                keep_mic_warm: new_warm,
                pre_roll_ms,
                reply,
            } => {
                let device_changed = device_name != new_dev;
                device_name = new_dev;
                keep_mic_warm = new_warm;
                let was_active = {
                    let mut g = shared.lock();
                    let cap = ((TARGET_SAMPLE_RATE as u64 * pre_roll_ms as u64) / 1000) as usize;
                    g.pre_roll_cap = cap;
                    if cap == 0 {
                        g.pre_roll.clear();
                    }
                    g.recording || g.monitoring
                };

                if device_changed {
                    active_stream.take();
                    shared.lock().pre_roll.clear();
                }

                let need_open = keep_mic_warm || was_active;
                if need_open && active_stream.is_none() {
                    match open_input_stream(
                        &device_name,
                        Arc::clone(&shared),
                        Arc::clone(&on_level),
                    ) {
                        Ok(s) => {
                            active_stream = Some(s);
                            let _ = reply.send(Ok(()));
                        }
                        Err(e) => {
                            // 换设备或重新开流失败时同步复位录音与测音状态，防止状态脱节
                            {
                                let mut g = shared.lock();
                                g.recording = false;
                                g.monitoring = false;
                                g.pre_roll.clear();
                                g.analyzer.reset();
                            }
                            is_recording_flag.store(false, Ordering::Release);
                            active_session_id = 0;
                            let _ = reply.send(Err(e));
                        }
                    }
                } else if !need_open {
                    active_stream.take();
                    shared.lock().pre_roll.clear();
                    let _ = reply.send(Ok(()));
                } else {
                    let _ = reply.send(Ok(()));
                }
            }
            HostCommand::Shutdown => {
                shared.lock().recording = false;
                shared.lock().monitoring = false;
                is_recording_flag.store(false, Ordering::Release);
                active_stream.take();
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_clean_device_name_and_resampler() {
        let bt = "@System32\\drivers\\bthhfenum.sys,#2;%1 Hands-Free AG Audio%\r\n;(AirPods Pro)";
        assert_eq!(clean_device_display_name(bt), "蓝牙免提（AirPods Pro）");
        assert_eq!(
            clean_device_display_name("麦克风阵列 (Realtek Audio)"),
            "麦克风阵列 (Realtek Audio)"
        );

        let mut rs = LinearResampler::new(48_000);
        let input: Vec<f32> = (0..480).map(|i| (i as f32 / 480.0).sin()).collect();
        let mut out = Vec::new();
        rs.process_mono(&input, &mut out);
        assert!((out.len() as isize - 160).abs() <= 2);
        assert!(out.iter().all(|v| v.is_finite()));
    }
}
