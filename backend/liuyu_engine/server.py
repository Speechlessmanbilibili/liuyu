"""流语本地 FastAPI + WebSocket 引擎服务。

完全绑定在 127.0.0.1 本机回路，纯离线可用：
- WebSocket /ws：实时向主控制台与液态玻璃浮窗推送录音电平、阶段状态、模型加载进度与最新转写结果；
- HTTP /api/*：提供配置读写、麦克风列表、模型国内镜像下载、词库同步、大语言模型防归化连通测试，
  以及液态玻璃浮窗实时预览演示接口。
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from . import __version__
from .audio_capture import list_input_devices
from .backdrop_capture import capture_overlay_backdrop
from .config import ConfigManager, get_app_data_dir, get_config_path
from .pipeline import DictationPipeline
from .stt_engine import download_model_from_mirror

logger = logging.getLogger("liuyu.server")


class ConnectionHub:
    """线程安全的 WebSocket 多客户端广播中心（同时服务主窗口与液态玻璃悬浮窗）。"""

    def __init__(self) -> None:
        self._clients: set[WebSocket] = set()
        self._loop: asyncio.AbstractEventLoop | None = None

    def attach_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self._clients.add(ws)

    def disconnect(self, ws: WebSocket) -> None:
        self._clients.discard(ws)

    def broadcast_threadsafe(self, payload: dict[str, Any]) -> None:
        if not self._clients or self._loop is None or self._loop.is_closed():
            return
        text = json.dumps(payload, ensure_ascii=False)
        asyncio.run_coroutine_threadsafe(self._broadcast_text(text), self._loop)

    async def _broadcast_text(self, text: str) -> None:
        dead: list[WebSocket] = []
        for ws in list(self._clients):
            try:
                await ws.send_text(text)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._clients.discard(ws)


class ModelDownloadRequest(BaseModel):
    engine: str


class LexiconSyncRequest(BaseModel):
    custom_url: str = ""
    custom_name: str = ""
    selective: bool = True


class LlmTestRequest(BaseModel):
    test_local: bool = False


class OverlayDemoRequest(BaseModel):
    duration_sec: float = 3.2


def create_app() -> FastAPI:
    hub = ConnectionHub()
    cfg_mgr = ConfigManager()
    pipeline = DictationPipeline(cfg_mgr, broadcast_cb=hub.broadcast_threadsafe)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        loop = asyncio.get_running_loop()
        hub.attach_loop(loop)
        pipeline.attach_event_loop(loop)
        pipeline.startup()
        yield
        pipeline.shutdown()

    app = FastAPI(title="流语本地语音引擎", version=__version__, lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {
            "ok": True,
            "version": __version__,
            "data_dir": str(get_app_data_dir()),
            "config_path": str(get_config_path()),
        }

    @app.get("/api/state")
    async def get_state() -> dict[str, Any]:
        return {
            "config": pipeline.config.model_dump(mode="json"),
            "snapshot": pipeline.get_snapshot(),
            "devices": list_input_devices(),
        }

    @app.get("/api/config")
    async def get_config() -> dict[str, Any]:
        return pipeline.config.model_dump(mode="json")

    @app.put("/api/config")
    async def update_config(patch: dict[str, Any]) -> dict[str, Any]:
        try:
            updated = pipeline.apply_config_update(patch)
            return {"ok": True, "config": updated.model_dump(mode="json"), "stt": pipeline.stt.get_status()}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/devices")
    async def get_devices() -> dict[str, Any]:
        return {"devices": list_input_devices()}

    @app.get("/api/overlay/backdrop")
    async def get_overlay_backdrop() -> dict[str, Any]:
        """实时采样浮窗正下方真实桌面画面与平均亮度，供 WebGL 液态玻璃折射着色器使用。"""
        data = await asyncio.to_thread(capture_overlay_backdrop)
        return data or {"data_url": "", "luma": 0.25, "is_light": False}

    @app.post("/api/model/load")
    async def load_model() -> dict[str, Any]:
        ok = await asyncio.to_thread(pipeline.stt.ensure_loaded)
        status = pipeline.stt.get_status()
        hub.broadcast_threadsafe({"type": "model.status", "status": "ready" if ok else "not_ready", "stt": status})
        return {"ok": ok, "stt": status}

    @app.post("/api/model/download")
    async def download_model(req: ModelDownloadRequest) -> dict[str, Any]:
        def _on_prog(info: dict[str, Any]) -> None:
            hub.broadcast_threadsafe({"type": "model.download", **info})

        try:
            res = await download_model_from_mirror(req.engine, pipeline.config, on_progress=_on_prog)
            # 下载完毕后立即刷新模型状态
            pipeline.stt.update_config(pipeline.config)
            hub.broadcast_threadsafe({"type": "model.download", "engine": req.engine, "status": "done", "percent": 100})
            return {**res, "stt": pipeline.stt.get_status()}
        except Exception as exc:
            hub.broadcast_threadsafe({"type": "model.download", "engine": req.engine, "status": "error", "error": str(exc)})
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/lexicon/sync")
    async def sync_lexicon(req: LexiconSyncRequest) -> dict[str, Any]:
        sources = None
        if req.custom_url.strip():
            sources = [
                {
                    "id": f"custom_{abs(hash(req.custom_url.strip())) % 100000}",
                    "name": req.custom_name.strip() or "自定义远程热词源",
                    "url": req.custom_url.strip(),
                    "format": "auto",
                    "selective": "true" if req.selective else "false",
                }
            ]
        results = await pipeline.lexicon.sync_sources(sources)
        return {
            "ok": any(r.ok for r in results),
            "results": [r.__dict__ for r in results],
            "status": pipeline.lexicon.get_status(),
        }

    @app.post("/api/llm/test")
    async def test_llm(req: LlmTestRequest) -> dict[str, Any]:
        return await pipeline.polisher.test_connection(pipeline.config, test_local=req.test_local)

    @app.post("/api/dictation/start")
    async def api_start() -> dict[str, Any]:
        ok = pipeline.start_recording()
        return {"ok": ok}

    @app.post("/api/dictation/stop")
    async def api_stop() -> dict[str, Any]:
        pipeline.stop_and_process()
        return {"ok": True}

    @app.post("/api/dictation/cancel")
    async def api_cancel() -> dict[str, Any]:
        pipeline.cancel_recording()
        return {"ok": True}

    @app.post("/api/overlay/demo")
    async def demo_overlay(req: OverlayDemoRequest) -> dict[str, Any]:
        """在设置页触发一段液态玻璃悬浮特效的完整三阶段演示（录音波纹 -> 润色流光 -> 完成收起）。"""

        async def _run_demo() -> None:
            hub.broadcast_threadsafe(
                {
                    "type": "dictation.state",
                    "phase": "recording",
                    "label": "正在聆听",
                    "detail": "代码与技术 · 液态玻璃动效预览",
                    "show_overlay": True,
                }
            )
            steps = max(12, int(req.duration_sec * 25))
            for i in range(steps):
                t = i * 0.24
                rms = round(0.32 + 0.45 * abs(math.sin(t * 0.9)) + 0.12 * abs(math.cos(t * 1.7)), 3)
                bands = [
                    round(min(0.98, max(0.08, 0.25 + 0.65 * abs(math.sin(t + b * 0.55)))), 3)
                    for b in range(9)
                ]
                hub.broadcast_threadsafe({"type": "audio.levels", "rms": rms, "bands": bands})
                await asyncio.sleep(0.04)

            hub.broadcast_threadsafe(
                {
                    "type": "dictation.state",
                    "phase": "polishing",
                    "label": "大模型润色中",
                    "detail": "保留英文原词与 x.x 小数格式",
                    "preview_text": "升级到 v2.3.1，保留 three 与 FastAPI 原词",
                    "show_overlay": True,
                }
            )
            await asyncio.sleep(1.1)

            hub.broadcast_threadsafe(
                {
                    "type": "dictation.state",
                    "phase": "done",
                    "label": "已润色上屏",
                    "detail": "演示完成",
                    "preview_text": "升级到 v2.3.1，保留 three 与 FastAPI 原词",
                    "mode": "cloud_llm",
                    "show_overlay": True,
                }
            )
            await asyncio.sleep(1.2)
            hub.broadcast_threadsafe(
                {
                    "type": "dictation.state",
                    "phase": "idle",
                    "label": "",
                    "detail": "",
                    "preview_text": "",
                    "show_overlay": True,
                }
            )

        asyncio.create_task(_run_demo())
        return {"ok": True}

    @app.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket) -> None:
        await hub.connect(ws)
        try:
            await ws.send_text(
                json.dumps(
                    {
                        "type": "hello",
                        "version": __version__,
                        "config": pipeline.config.model_dump(mode="json"),
                        "snapshot": pipeline.get_snapshot(),
                    },
                    ensure_ascii=False,
                )
            )
            while True:
                # 维持连接并响应心跳 ping
                msg = await ws.receive_text()
                if msg == "ping":
                    await ws.send_text('{"type":"pong"}')
        except WebSocketDisconnect:
            hub.disconnect(ws)
        except Exception:
            hub.disconnect(ws)

    return app
