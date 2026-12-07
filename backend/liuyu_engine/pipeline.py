"""流语听写流水线状态机协调器。

串联全局热键、零等待录音器、本地离线语音转写、情景路由、大语言模型润色、
无损剪贴板自动上屏以及向前端与液态玻璃浮窗的实时 WebSocket 事件广播。
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections import deque
from typing import Any, Callable

from .audio_capture import SoundFeedback, SystemVolumeDucker, ZeroLatencyAudioRecorder
from .config import ConfigManager, LiuyuConfig
from .context_router import ForegroundContext, resolve_context_profile
from .hotkeys import GlobalHotkeyManager
from .lexicon import LexiconManager
from .llm_polisher import LLMPolisher, PolishResult
from .stt_engine import LocalSTTEngine
from .text_injector import TextInjector

logger = logging.getLogger("liuyu.pipeline")

# 内存中保留最近 20 条会话听写摘要，仅供本次运行在控制台查看与一键复制（不落盘加密库）
MAX_RECENT_ITEMS = 20


class DictationPipeline:
    """流语核心状态机：idle -> recording -> transcribing -> polishing -> done -> idle。"""

    def __init__(
        self,
        config_manager: ConfigManager,
        broadcast_cb: Callable[[dict[str, Any]], None],
    ) -> None:
        self.config_manager = config_manager
        self._broadcast = broadcast_cb
        self._loop: asyncio.AbstractEventLoop | None = None

        cfg = self.config_manager.config
        self.lexicon = LexiconManager()
        self.stt = LocalSTTEngine(cfg)
        self.polisher = LLMPolisher(self.lexicon)
        self.injector = TextInjector()
        self.sound = SoundFeedback(enabled=cfg.audio_feedback, volume=cfg.audio_feedback_volume)
        self.ducker = SystemVolumeDucker()
        self.recorder = ZeroLatencyAudioRecorder(
            on_levels=self._handle_audio_levels,
            device_name=cfg.audio_input_device,
            pre_roll_ms=cfg.pre_roll_ms,
        )
        self.hotkeys = GlobalHotkeyManager(
            on_ptt_down=self.start_recording,
            on_ptt_up=self.stop_and_process,
            on_toggle=self.toggle_recording,
            on_cancel=self.cancel_recording,
            on_paste_last=self.paste_last_final,
            on_paste_last_raw=self.paste_last_raw,
        )

        self._state_lock = threading.Lock()
        self._phase: str = "idle"
        self._active_context: ForegroundContext | None = None
        self._last_final_text: str = ""
        self._last_raw_text: str = ""
        self._recent_items: deque[dict[str, Any]] = deque(maxlen=MAX_RECENT_ITEMS)
        self._toggle_timer: threading.Timer | None = None
        self._apply_hotkeys(cfg)

    @property
    def config(self) -> LiuyuConfig:
        return self.config_manager.config

    def attach_event_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        """绑定 FastAPI 主事件循环，供热键和音频线程调度异步大模型润色任务。"""
        self._loop = loop

    def startup(self) -> None:
        """启动麦克风预缓冲与全局热键监听，并在后台静默预热本地语音模型。"""
        self.recorder.ensure_armed()
        self.hotkeys.start()
        # 后台异步预热离线语音模型，避免首次按下快捷键时等待冷加载
        threading.Thread(target=self._warmup_stt_background, name="liuyu-stt-warmup", daemon=True).start()

    def shutdown(self) -> None:
        """应用退出时安全清理热键钩子、麦克风流与音量状态。"""
        self._clear_toggle_timer()
        self.hotkeys.stop()
        self.recorder.shutdown()
        self.ducker.restore()

    def _warmup_stt_background(self) -> None:
        self._emit({"type": "model.status", "status": "loading", "stt": self.stt.get_status()})
        ok = self.stt.ensure_loaded()
        self._emit(
            {
                "type": "model.status",
                "status": "ready" if ok else "not_ready",
                "stt": self.stt.get_status(),
            }
        )

    def _apply_hotkeys(self, cfg: LiuyuConfig) -> None:
        self.hotkeys.configure(
            recording_mode=cfg.recording_mode,
            push_to_talk_key=cfg.push_to_talk_key,
            toggle_key=cfg.toggle_key,
            paste_last_key=cfg.paste_last_key,
            paste_last_raw_key=cfg.paste_last_raw_key,
        )

    def apply_config_update(self, patch: dict[str, Any]) -> LiuyuConfig:
        """热更新配置并同步刷新热键、音频设备、音效与模型状态。"""
        cfg = self.config_manager.update(patch)
        self._apply_hotkeys(cfg)
        self.sound.update(cfg.audio_feedback, cfg.audio_feedback_volume)
        self.recorder.reconfigure(cfg.audio_input_device, cfg.pre_roll_ms)
        self.stt.update_config(cfg)
        self._emit({"type": "config.updated", "config": cfg.model_dump(mode="json"), "stt": self.stt.get_status()})
        return cfg

    def get_snapshot(self) -> dict[str, Any]:
        """返回供前端控制台与浮窗初始化所需的全量状态快照。"""
        return {
            "phase": self._phase,
            "context": self._active_context.to_dict() if self._active_context else None,
            "stt": self.stt.get_status(),
            "lexicon": self.lexicon.get_status(),
            "last_final_text": self._last_final_text,
            "last_raw_text": self._last_raw_text,
            "recent": list(self._recent_items),
        }

    def _emit(self, payload: dict[str, Any]) -> None:
        try:
            self._broadcast(payload)
        except Exception:
            pass

    def _set_phase(
        self,
        phase: str,
        label: str = "",
        detail: str = "",
        preview_text: str = "",
        mode: str = "",
        context: ForegroundContext | None = None,
    ) -> None:
        with self._state_lock:
            self._phase = phase
        self._emit(
            {
                "type": "dictation.state",
                "phase": phase,
                "label": label,
                "detail": detail,
                "preview_text": preview_text,
                "mode": mode,
                "show_overlay": self.config.show_overlay,
                "context": context.to_dict() if context else (self._active_context.to_dict() if self._active_context else None),
                "timestamp": int(time.time() * 1000),
            }
        )

    def _handle_audio_levels(self, rms: float, bands: list[float]) -> None:
        self._emit({"type": "audio.levels", "rms": rms, "bands": bands})

    def _clear_toggle_timer(self) -> None:
        if self._toggle_timer is not None:
            self._toggle_timer.cancel()
            self._toggle_timer = None

    def start_recording(self) -> bool:
        """零等待启动录音并即时唤起液态玻璃悬浮波纹。"""
        with self._state_lock:
            if self._phase != "idle":
                return False
            self._phase = "recording"

        # 1. 第一时间抢先开启音频采集（立刻接上环形预缓冲，绝不等待提示音）
        if not self.recorder.start_recording():
            self.sound.play("error")
            self._set_phase("error", label="麦克风打开失败", detail="请检查音频输入设备设置")
            self._schedule_idle_reset(1.8)
            return False

        # 2. 异步播放清脆水滴提示音，同时捕捉当前焦点应用情景
        self.sound.play("start")
        if self.config.duck_system_volume:
            self.ducker.duck(self.config.duck_volume_ratio)

        profile, ctx = resolve_context_profile(self.config)
        self._active_context = ctx
        self._set_phase(
            "recording",
            label="正在聆听",
            detail=f"{profile.name} · 松开即上屏" if self.config.recording_mode == "push_to_talk" else f"{profile.name} · 再按热键结束",
            context=ctx,
        )

        # 点按切换模式增加防忘关安全超时
        self._clear_toggle_timer()
        if self.config.recording_mode == "toggle":
            self._toggle_timer = threading.Timer(self.config.max_toggle_seconds, self.stop_and_process)
            self._toggle_timer.daemon = True
            self._toggle_timer.start()

        return True

    def toggle_recording(self) -> None:
        """点按切换：空闲时开始录音，录音中则停止并转写上屏。"""
        with self._state_lock:
            cur = self._phase
        if cur == "idle":
            self.start_recording()
        elif cur == "recording":
            self.stop_and_process()

    def cancel_recording(self) -> None:
        """随时取消当前录音并静默恢复待机态。"""
        with self._state_lock:
            if self._phase != "recording":
                return
        self._clear_toggle_timer()
        self.recorder.cancel_recording()
        self.ducker.restore()
        self._set_phase("idle", label="已取消")

    def stop_and_process(self) -> None:
        """结束录音，将采集到的语音送入离线识别 + 润色 + 无损上屏异步管线。"""
        with self._state_lock:
            if self._phase != "recording":
                return
            self._phase = "transcribing"

        self._clear_toggle_timer()
        audio, duration_sec = self.recorder.stop_recording()
        self.ducker.restore()
        self.sound.play("stop")

        if duration_sec < 0.22 or audio.size == 0:
            self._set_phase("idle", label="语音过短已忽略")
            return

        ctx = self._active_context
        self._set_phase("transcribing", label="本地转写中", detail=f"{duration_sec:.1f}秒 · 离线模型识别", context=ctx)

        if self._loop is not None:
            asyncio.run_coroutine_threadsafe(self._process_audio_async(audio, duration_sec, ctx), self._loop)
        else:
            threading.Thread(
                target=lambda: asyncio.run(self._process_audio_async(audio, duration_sec, ctx)),
                daemon=True,
            ).start()

    async def _process_audio_async(
        self,
        audio: Any,
        duration_sec: float,
        ctx: ForegroundContext | None,
    ) -> None:
        cfg = self.config
        profile = cfg.get_profile(ctx.profile_id if ctx else cfg.default_profile_id)

        try:
            # 1. 本地离线语音转写（放到线程池避免阻塞 WebSocket 广播与控制接口）
            stt_res = await asyncio.to_thread(self.stt.transcribe, audio)
            raw_text = str(stt_res.get("text", "")).strip()
            stt_ms = int(stt_res.get("elapsed_ms", 0))
            provider_used = str(stt_res.get("provider", ""))

            if not raw_text:
                self._set_phase("idle", label="未检测到有效人声")
                return

            # 2. 进入大语言模型润色（无网/无 Key 时内部毫秒级无感降级）
            if cfg.llm_enabled:
                self._set_phase(
                    "polishing",
                    label="大模型润色中" if (cfg.llm_api_key.strip() or cfg.llm_provider in ("ollama", "local_llama")) else "离线规整中",
                    detail=f"{profile.name} · 识别 {stt_ms} ms",
                    preview_text=raw_text[:80],
                    context=ctx,
                )

            polish_res: PolishResult = await self.polisher.polish(raw_text, cfg, profile)
            final_text = polish_res.final_text or raw_text

            self._last_raw_text = raw_text
            self._last_final_text = final_text

            # 3. 无损剪贴板注入上屏
            await asyncio.to_thread(
                self.injector.inject,
                final_text,
                cfg.input_method,
                cfg.restore_clipboard,
                cfg.clipboard_restore_delay_ms,
            )

            record = {
                "id": int(time.time() * 1000),
                "timestamp": int(time.time() * 1000),
                "duration_sec": round(duration_sec, 2),
                "stt_ms": stt_ms,
                "llm_ms": polish_res.elapsed_ms,
                "asr_engine": cfg.asr_engine,
                "asr_provider": provider_used,
                "profile_id": profile.id,
                "profile_name": profile.name,
                "app": ctx.process_name if ctx else "",
                "mode": polish_res.mode,
                "provider_label": polish_res.provider_label,
                "fallback_reason": polish_res.fallback_reason,
                "raw_text": raw_text,
                "final_text": final_text,
            }
            self._recent_items.appendleft(record)
            self._emit({"type": "dictation.result", "record": record})

            done_label = "已离线直出" if polish_res.mode in ("offline_fallback", "llm_disabled", "skipped_short") else "已润色上屏"
            self._set_phase(
                "done",
                label=done_label,
                detail=f"{polish_res.provider_label} · {stt_ms + polish_res.elapsed_ms} ms",
                preview_text=final_text[:90],
                mode=polish_res.mode,
                context=ctx,
            )
            self._schedule_idle_reset(1.35)
        except Exception as exc:
            logger.exception("语音转写或上屏过程出错: %s", exc)
            self.sound.play("error")
            self._set_phase("error", label="转写异常", detail=str(exc)[:100])
            self._schedule_idle_reset(2.6)

    def _schedule_idle_reset(self, delay_sec: float) -> None:
        def _reset() -> None:
            with self._state_lock:
                if self._phase in ("done", "error"):
                    self._phase = "idle"
                else:
                    return
            self._emit(
                {
                    "type": "dictation.state",
                    "phase": "idle",
                    "label": "",
                    "detail": "",
                    "preview_text": "",
                    "show_overlay": self.config.show_overlay,
                    "timestamp": int(time.time() * 1000),
                }
            )

        t = threading.Timer(delay_sec, _reset)
        t.daemon = True
        t.start()

    def paste_last_final(self) -> None:
        """救场热键：重贴最近一次最终结果。"""
        if self._last_final_text:
            self.injector.inject(
                self._last_final_text,
                self.config.input_method,
                self.config.restore_clipboard,
                self.config.clipboard_restore_delay_ms,
            )

    def paste_last_raw(self) -> None:
        """救场热键：重贴最近一次未经大模型润色的原始转写结果。"""
        if self._last_raw_text:
            self.injector.inject(
                self._last_raw_text,
                self.config.input_method,
                self.config.restore_clipboard,
                self.config.clipboard_restore_delay_ms,
            )
