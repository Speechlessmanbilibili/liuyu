"""零等待抢跑录音器、环形预缓冲、异步液态玻璃提示音与实时音量电平推流。

核心设计目标（解决原版按下快捷键延迟约 400 ms 易吞第一字的痛点）：
1. 维护轻量级的常驻预缓冲输入流（仅保留最近 pre_roll_ms 毫秒的 PCM 环形队列），
   一旦按下快捷键，立即将开口前 200~240 ms 音频拼入本次录音开头，实现“开口即录零吞字”；
2. 开始与结束提示音全部通过内存合成清脆柔和的水滴玻璃正弦包络音效，并在独立线程异步播放，
   绝不阻塞麦克风采音；
3. 录音过程中以约 30 Hz 频率推送平滑后的 9 段频谱/能量电平给液态玻璃悬浮窗。
"""

from __future__ import annotations

import io
import math
import threading
import time
import wave
from collections import deque
from typing import Any, Callable

import numpy as np
import sounddevice as sd

# 语音识别标准采样率 16 kHz，单声道 32 位浮点采样
SAMPLE_RATE = 16000
CHANNELS = 1
# 每次音频回调块大小：32 ms（512 采样点），兼顾低延迟与低 CPU 占用
BLOCK_SIZE = 512


def _synthesize_glass_chime_wav(
    frequencies: tuple[float, ...],
    duration_sec: float,
    volume: float = 0.55,
    sample_rate: int = 44100,
) -> bytes:
    """合成清脆柔和的液态水滴玻璃提示音（无需外部音频资产文件，纯内存 WAV）。"""
    n_samples = int(sample_rate * duration_sec)
    t = np.linspace(0.0, duration_sec, n_samples, endpoint=False, dtype=np.float32)

    signal = np.zeros(n_samples, dtype=np.float32)
    for idx, freq in enumerate(frequencies):
        # 微微错开泛音起振时间，营造通透的玻璃共振质感
        delay = idx * 0.018
        local_t = np.maximum(0.0, t - delay)
        active = (t >= delay).astype(np.float32)
        env = np.exp(-local_t * (18.0 + idx * 5.0)) * np.minimum(1.0, local_t / 0.008)
        weight = 1.0 / (idx + 1.0)
        signal += active * env * weight * np.sin(2.0 * math.pi * freq * local_t)

    peak = float(np.max(np.abs(signal))) or 1.0
    normalized = (signal / peak) * max(0.0, min(1.0, volume)) * 0.65
    pcm16 = np.clip(normalized * 32767.0, -32768.0, 32767.0).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


class SoundFeedback:
    """异步无阻塞提示音播放器（Windows 下直接走内存 winsound 零延迟播放）。"""

    def __init__(self, enabled: bool = True, volume: float = 0.65) -> None:
        self.enabled = enabled
        self.volume = volume
        self._start_wav = _synthesize_glass_chime_wav((660.0, 990.0, 1320.0), 0.14, volume)
        self._stop_wav = _synthesize_glass_chime_wav((784.0, 587.3), 0.12, volume * 0.9)
        self._error_wav = _synthesize_glass_chime_wav((310.0, 260.0), 0.18, volume * 0.85)

    def update(self, enabled: bool, volume: float) -> None:
        self.enabled = enabled
        if abs(volume - self.volume) > 0.02:
            self.volume = volume
            self._start_wav = _synthesize_glass_chime_wav((660.0, 990.0, 1320.0), 0.14, volume)
            self._stop_wav = _synthesize_glass_chime_wav((784.0, 587.3), 0.12, volume * 0.9)
            self._error_wav = _synthesize_glass_chime_wav((310.0, 260.0), 0.18, volume * 0.85)

    def play(self, kind: str) -> None:
        """在后台守护线程异步触发提示音，调用方零等待立刻返回。"""
        if not self.enabled:
            return
        data = {
            "start": self._start_wav,
            "stop": self._stop_wav,
            "error": self._error_wav,
        }.get(kind)
        if not data:
            return

        def _worker() -> None:
            try:
                import winsound

                winsound.PlaySound(data, winsound.SND_MEMORY | winsound.SND_NODEFAULT)
            except Exception:
                pass

        threading.Thread(target=_worker, daemon=True).start()


class SystemVolumeDucker:
    """录音期间可选临时压低系统媒体音量，松手后自动恢复原音量。"""

    def __init__(self) -> None:
        self._saved_volume: float | None = None
        self._lock = threading.Lock()

    def duck(self, ratio: float) -> None:
        with self._lock:
            if self._saved_volume is not None:
                return
            try:
                from comtypes import CLSCTX_ALL  # type: ignore
                from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume  # type: ignore

                devices = AudioUtilities.GetSpeakers()
                interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
                endpoint = interface.QueryInterface(IAudioEndpointVolume)
                cur = float(endpoint.GetMasterVolumeLevelScalar())
                self._saved_volume = cur
                target = max(0.0, min(cur, cur * max(0.0, min(1.0, ratio))))
                endpoint.SetMasterVolumeLevelScalar(target, None)
            except Exception:
                self._saved_volume = None

    def restore(self) -> None:
        with self._lock:
            if self._saved_volume is None:
                return
            saved = self._saved_volume
            self._saved_volume = None
            try:
                from comtypes import CLSCTX_ALL  # type: ignore
                from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume  # type: ignore

                devices = AudioUtilities.GetSpeakers()
                interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
                endpoint = interface.QueryInterface(IAudioEndpointVolume)
                endpoint.SetMasterVolumeLevelScalar(saved, None)
            except Exception:
                pass


def list_input_devices() -> list[dict[str, Any]]:
    """列出本机可用的音频输入设备列表供前端选择。"""
    devices_out: list[dict[str, Any]] = []
    try:
        default_in = sd.default.device[0] if isinstance(sd.default.device, (tuple, list)) else sd.default.device
        all_devs = sd.query_devices()
        hostapis = sd.query_hostapis()
        seen_names: set[str] = set()
        for idx, dev in enumerate(all_devs):
            if int(dev.get("max_input_channels", 0)) <= 0:
                continue
            name = str(dev.get("name", "")).strip()
            api_name = hostapis[dev["hostapi"]]["name"] if dev.get("hostapi") is not None else ""
            # 优先保留 WASAPI / MME / DirectSound 中不重复的设备显示名
            key = name.lower()
            if key in seen_names:
                continue
            seen_names.add(key)
            devices_out.append(
                {
                    "index": idx,
                    "name": name,
                    "hostapi": api_name,
                    "is_default": idx == default_in,
                    "default_samplerate": int(dev.get("default_samplerate", SAMPLE_RATE)),
                }
            )
    except Exception:
        pass
    return devices_out


class ZeroLatencyAudioRecorder:
    """常驻预缓冲零等待音频采集器。

    待机状态下维持低负载环形预缓冲；一旦调用 start_recording()，
    立刻将最近 pre_roll_ms 毫秒音频无损拼接到当前录音缓冲，做到真正的按下零吞字。
    """

    def __init__(
        self,
        on_levels: Callable[[float, list[float]], None] | None = None,
        device_name: str = "",
        pre_roll_ms: int = 240,
    ) -> None:
        self._on_levels = on_levels
        self._device_name = device_name
        self._pre_roll_ms = pre_roll_ms
        self._lock = threading.Lock()
        self._stream: sd.InputStream | None = None
        self._recording = False
        self._recorded_chunks: list[np.ndarray] = []
        self._pre_roll_chunks: deque[np.ndarray] = deque(maxlen=self._calc_preroll_blocks(pre_roll_ms))
        self._last_level_emit = 0.0
        self._smoothed_rms = 0.0
        self._smoothed_bands = [0.0] * 9
        self._recording_started_at = 0.0

    @staticmethod
    def _calc_preroll_blocks(pre_roll_ms: int) -> int:
        if pre_roll_ms <= 0:
            return 1
        blocks = math.ceil((pre_roll_ms / 1000.0) * SAMPLE_RATE / BLOCK_SIZE)
        return max(1, min(blocks, 40))

    def _resolve_device_index(self) -> int | None:
        if not self._device_name:
            return None
        try:
            for idx, dev in enumerate(sd.query_devices()):
                if int(dev.get("max_input_channels", 0)) > 0 and dev.get("name") == self._device_name:
                    return idx
        except Exception:
            pass
        return None

    def ensure_armed(self) -> bool:
        """启动或维持常驻输入流以支撑零等待抢跑缓冲。"""
        with self._lock:
            if self._stream is not None and self._stream.active:
                return True
            self._close_stream_locked()
            device_idx = self._resolve_device_index()
            try:
                self._stream = sd.InputStream(
                    samplerate=SAMPLE_RATE,
                    channels=CHANNELS,
                    dtype="float32",
                    blocksize=BLOCK_SIZE,
                    device=device_idx,
                    callback=self._audio_callback,
                )
                self._stream.start()
                return True
            except Exception:
                self._stream = None
                return False

    def reconfigure(self, device_name: str, pre_roll_ms: int) -> None:
        """热更新麦克风设备与预缓冲时长。"""
        need_reopen = device_name != self._device_name
        with self._lock:
            self._device_name = device_name
            self._pre_roll_ms = pre_roll_ms
            new_max = self._calc_preroll_blocks(pre_roll_ms)
            self._pre_roll_chunks = deque(self._pre_roll_chunks, maxlen=new_max)
            if need_reopen:
                self._close_stream_locked()
        if need_reopen:
            self.ensure_armed()

    def _close_stream_locked(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

    def shutdown(self) -> None:
        """应用退出时安全释放音频流。"""
        with self._lock:
            self._recording = False
            self._close_stream_locked()

    def _audio_callback(self, indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
        mono = indata[:, 0].copy() if indata.ndim > 1 else indata.copy()

        with self._lock:
            if self._recording:
                self._recorded_chunks.append(mono)
            else:
                if self._pre_roll_ms > 0:
                    self._pre_roll_chunks.append(mono)
                return

        # 仅在录音中计算实时能量与 9 段音频频谱，供液态玻璃浮窗驱动波纹形变
        now = time.monotonic()
        if self._on_levels is not None and (now - self._last_level_emit) >= 0.032:
            self._last_level_emit = now
            rms = float(np.sqrt(np.mean(mono * mono)))
            # 对数感知映射，让正常说话音量在 0.15~0.92 之间呈现饱满动态
            norm_rms = min(1.0, max(0.0, math.log1p(rms * 28.0) / math.log1p(8.5)))
            self._smoothed_rms = self._smoothed_rms * 0.55 + norm_rms * 0.45

            # 计算 9 段人声频带能量（100 Hz ~ 4200 Hz）
            fft_mag = np.abs(np.fft.rfft(mono * np.hanning(len(mono))))
            # 16 kHz / 512 => 每 bin 约 31.25 Hz；取 3..135 覆盖核心人声与清辅音
            band_edges = [3, 6, 10, 15, 22, 32, 48, 72, 102, 136]
            bands: list[float] = []
            for i in range(9):
                seg = fft_mag[band_edges[i] : band_edges[i + 1]]
                val = float(np.mean(seg)) if len(seg) > 0 else 0.0
                norm_val = min(1.0, max(0.04, math.log1p(val * 1.45) / math.log1p(12.0)))
                self._smoothed_bands[i] = self._smoothed_bands[i] * 0.48 + norm_val * 0.52
                bands.append(round(self._smoothed_bands[i], 3))

            try:
                self._on_levels(round(self._smoothed_rms, 3), bands)
            except Exception:
                pass

    def start_recording(self) -> bool:
        """零等待开始采集：立即启用预缓冲并拼接开口前片段。"""
        if not self.ensure_armed():
            return False
        with self._lock:
            self._recorded_chunks = list(self._pre_roll_chunks) if self._pre_roll_ms > 0 else []
            self._pre_roll_chunks.clear()
            self._recording = True
            self._recording_started_at = time.monotonic()
            self._smoothed_rms = 0.0
            self._smoothed_bands = [0.06] * 9
        return True

    def stop_recording(self) -> tuple[np.ndarray, float]:
        """结束采集并返回 16 kHz float32 单声道音频数组及录制时长（秒）。"""
        with self._lock:
            self._recording = False
            chunks = self._recorded_chunks
            self._recorded_chunks = []
            elapsed = max(0.0, time.monotonic() - self._recording_started_at)

        if not chunks:
            return np.zeros(0, dtype=np.float32), 0.0

        audio = np.concatenate(chunks).astype(np.float32, copy=False)
        duration = len(audio) / float(SAMPLE_RATE)
        return audio, max(duration, elapsed)

    def cancel_recording(self) -> None:
        """取消当前录音并丢弃已采集音频。"""
        with self._lock:
            self._recording = False
            self._recorded_chunks = []

    @property
    def is_recording(self) -> bool:
        return self._recording
