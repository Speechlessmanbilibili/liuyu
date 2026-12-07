"""本地离线语音识别引擎（RTX 显卡 CUDA 加速 + CPU 自动回退 + 多后端支持）。

支持三种本地离线推理后端：
1. qwen3_onnx（默认）：基于 sherpa-onnx 加载开源 Qwen3-ASR-0.6B INT8 模型，
   支持原生 hotwords 热词上下文引导与显卡 CUDA 加速，中英混说流畅自然；
2. faster_whisper：基于 CTranslate2 加载 Whisper large-v3-turbo / medium / small，
   在 RTX 显卡上以 FP16 极速逐字忠实听写，极少把口述英文单词（如 three）归化为中文；
3. parakeet_onnx：基于 sherpa-onnx 加载 NeMo Parakeet-TDT-0.6B-v2（纯英文极速）。

大体积模型权重下载严格优先走国内镜像源（默认 hf-mirror.com）并直连，不消耗代理流量；
若检测到本机已存在对应开源模型目录，则直接零下载复用。
"""

from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable

import httpx
import numpy as np

from .audio_capture import SAMPLE_RATE
from .config import LiuyuConfig, get_models_root_dir
from .cuda_runtime import detect_gpu_info, register_cuda_dll_directories

logger = logging.getLogger("liuyu.stt")

# 开源 Qwen3-ASR-0.6B ONNX 官方归档包（k2-fsa/sherpa-onnx asr-models Release）
QWEN3_ASR_ARCHIVE_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    "sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25.tar.bz2"
)
QWEN3_ASR_REQUIRED_FILES: tuple[str, ...] = (
    "conv_frontend.onnx",
    "encoder.int8.onnx",
    "decoder.int8.onnx",
    "tokenizer/vocab.json",
    "tokenizer/merges.txt",
    "tokenizer/tokenizer_config.json",
)

# Whisper 模型在 Hugging Face / hf-mirror 对应的 Systran / Mobiuslabs CTranslate2 仓库
WHISPER_REPOS: dict[str, str] = {
    "large-v3-turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
    "large-v3": "Systran/faster-whisper-large-v3",
    "medium": "Systran/faster-whisper-medium",
    "small": "Systran/faster-whisper-small",
}

# 单次推理超过 24 秒的长音频自动按静音低谷切分，兼顾准确率与显存/上下文窗口上限
MAX_SINGLE_CHUNK_SEC = 24.0
MIN_AUDIO_SEC = 0.22


def _has_qwen3_files(directory: Path) -> bool:
    """检查目标目录是否包含完整的 Qwen3-ASR ONNX 权重与分词器文件。"""
    if not directory.is_dir():
        return False
    return all((directory / rel).is_file() for rel in QWEN3_ASR_REQUIRED_FILES)


def resolve_qwen3_model_dir(custom_dir: str = "") -> Path | None:
    """按优先级查找本机已就位的 Qwen3-ASR-0.6B ONNX 开源模型目录。"""
    candidates: list[Path] = []
    if custom_dir.strip():
        candidates.append(Path(custom_dir.strip()))

    # 1. 流语自身模型目录
    models_root = get_models_root_dir()
    candidates.append(models_root / "qwen3-asr-0.6b-int8")
    candidates.append(models_root / "sherpa-onnx-qwen3-asr-0.6b-int8")

    # 2. 兼容检测本机已下载的同款开源权重缓存，避免重复下载近 1 GB 相同文件
    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        candidates.append(Path(local_app) / "Whisperstream" / "models" / "qwen3-asr-0.6b-int8")

    for cand in candidates:
        if _has_qwen3_files(cand):
            return cand
    return None


def split_audio_at_silence(
    audio: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    max_chunk_sec: float = MAX_SINGLE_CHUNK_SEC,
) -> list[np.ndarray]:
    """当录音超过单段上限时，在能量最低的静音停顿点智能切分，避免截断单词或撑爆解码上限。"""
    max_samples = int(max_chunk_sec * sample_rate)
    if len(audio) <= max_samples:
        return [audio]

    chunks: list[np.ndarray] = []
    start = 0
    total = len(audio)
    # 每次尽量在 [0.65 * max, 1.0 * max] 区间内找 120 ms 窗口能量最低点作为切点
    win = int(0.12 * sample_rate)

    while start < total:
        end = min(total, start + max_samples)
        if end >= total:
            chunks.append(audio[start:total])
            break

        search_lo = start + int(max_samples * 0.65)
        search_hi = max(search_lo + win, end - win)
        best_pos = end
        best_energy = float("inf")

        step = max(1, win // 2)
        for pos in range(search_lo, search_hi, step):
            seg = audio[pos : pos + win]
            energy = float(np.mean(seg * seg))
            if energy < best_energy:
                best_energy = energy
                best_pos = pos + win // 2

        chunks.append(audio[start:best_pos])
        start = best_pos

    return chunks


class LocalSTTEngine:
    """本地离线语音识别调度器，封装模型加载、CUDA 自动回退与反归化解码控制。"""

    def __init__(self, config: LiuyuConfig) -> None:
        self._config = config
        self._lock = threading.Lock()
        self._recognizer: Any = None
        self._active_engine: str = ""
        self._active_provider: str = ""
        self._active_model_path: str = ""
        self._loaded_hotwords_sig: str = ""
        self._loading = False
        self._last_error: str = ""
        self._gpu_info = detect_gpu_info()

    def get_status(self) -> dict[str, Any]:
        """返回引擎当前加载状态、运行设备、显卡信息与模型就位情况。"""
        qwen_dir = resolve_qwen3_model_dir(self._config.qwen_model_dir)
        whisper_dir = get_models_root_dir() / f"faster-whisper-{self._config.whisper_model_size}"
        return {
            "loaded": self._recognizer is not None,
            "loading": self._loading,
            "configured_engine": self._config.asr_engine,
            "active_engine": self._active_engine,
            "configured_device": self._config.compute_device,
            "active_provider": self._active_provider,
            "active_model_path": self._active_model_path,
            "last_error": self._last_error,
            "gpu": self._gpu_info,
            "models": {
                "qwen3_onnx_ready": qwen_dir is not None,
                "qwen3_onnx_dir": str(qwen_dir) if qwen_dir else "",
                "faster_whisper_local_ready": whisper_dir.is_dir() and (whisper_dir / "model.bin").is_file(),
                "faster_whisper_dir": str(whisper_dir),
            },
        }

    def update_config(self, config: LiuyuConfig) -> None:
        """更新配置；若切换了引擎、计算设备、模型目录或核心热词，则标记下次重新加载。"""
        old = self._config
        self._config = config
        hw_sig = self._hotwords_signature(config.hotwords)
        need_reload = (
            old.asr_engine != config.asr_engine
            or old.compute_device != config.compute_device
            or old.whisper_model_size != config.whisper_model_size
            or old.qwen_model_dir != config.qwen_model_dir
            or old.parakeet_model_dir != config.parakeet_model_dir
            or (config.asr_engine == "qwen3_onnx" and hw_sig != self._loaded_hotwords_sig)
        )
        if need_reload:
            with self._lock:
                self._recognizer = None
                self._active_engine = ""
                self._active_provider = ""

    @staticmethod
    def _hotwords_signature(hotwords: list[str]) -> str:
        # 控制送入解码器的热词数量在 120 个以内，防止干扰声学解码
        cleaned = [w.strip() for w in hotwords if w.strip()][:120]
        return ",".join(cleaned)

    def _choose_providers(self) -> list[str]:
        """按配置与硬件状态生成执行设备尝试序列（优先显卡 CUDA，异常时自动回退 CPU）。"""
        pref = self._config.compute_device
        if pref == "cpu":
            return ["cpu"]
        if self._gpu_info.get("cuda_available"):
            return ["cuda", "cpu"]
        return ["cpu"]

    def ensure_loaded(self) -> bool:
        """确保当前选定的语音识别引擎已完成加载，返回是否可用。"""
        with self._lock:
            if self._recognizer is not None and self._active_engine == self._config.asr_engine:
                return True

            self._loading = True
            self._last_error = ""
            register_cuda_dll_directories()
            t0 = time.perf_counter()

            try:
                if self._config.asr_engine == "qwen3_onnx":
                    self._load_qwen3_locked()
                elif self._config.asr_engine == "faster_whisper":
                    self._load_faster_whisper_locked()
                elif self._config.asr_engine == "parakeet_onnx":
                    self._load_parakeet_locked()
                else:
                    raise ValueError(f"不支持的语音引擎类型: {self._config.asr_engine}")

                elapsed = time.perf_counter() - t0
                logger.info(
                    "语音模型加载完成 engine=%s provider=%s latency=%.2fs path=%s",
                    self._active_engine,
                    self._active_provider,
                    elapsed,
                    self._active_model_path,
                )
                return True
            except Exception as exc:
                self._last_error = str(exc)
                logger.exception("加载语音模型失败: %s", exc)
                self._recognizer = None
                return False
            finally:
                self._loading = False

    def _load_qwen3_locked(self) -> None:
        import sherpa_onnx  # type: ignore

        model_dir = resolve_qwen3_model_dir(self._config.qwen_model_dir)
        if model_dir is None:
            raise FileNotFoundError(
                "未检测到 Qwen3-ASR-0.6B ONNX 本地模型，请在设置页点击“从国内镜像下载模型”或指定本地目录"
            )

        hotwords_str = self._hotwords_signature(self._config.hotwords)
        cpu_threads = max(2, min(8, (os.cpu_count() or 4) // 2))
        last_exc: Exception | None = None

        # 仅当 sherpa-onnx 的 CUDA Provider DLL 经探针实测可成功初始化时才选用 cuda，
        # 否则直接走多线程 CPU 并诚实上报运行设备，避免内部静默回退导致误报
        providers = (
            ["cuda", "cpu"]
            if (self._config.compute_device != "cpu" and self._gpu_info.get("sherpa_cuda"))
            else ["cpu"]
        )

        for provider in providers:
            try:
                rec = sherpa_onnx.OfflineRecognizer.from_qwen3_asr(
                    conv_frontend=str(model_dir / "conv_frontend.onnx"),
                    encoder=str(model_dir / "encoder.int8.onnx"),
                    decoder=str(model_dir / "decoder.int8.onnx"),
                    tokenizer=str(model_dir / "tokenizer"),
                    num_threads=1 if provider == "cuda" else cpu_threads,
                    provider=provider,
                    max_total_len=1024,
                    max_new_tokens=512,
                    hotwords=hotwords_str,
                    debug=False,
                )
                self._recognizer = rec
                self._active_engine = "qwen3_onnx"
                self._active_provider = "cuda" if provider == "cuda" else f"cpu ({cpu_threads}线程)"
                self._active_model_path = str(model_dir)
                self._loaded_hotwords_sig = hotwords_str
                return
            except Exception as exc:
                logger.warning("Qwen3-ASR 使用 provider=%s 初始化失败，尝试回退: %s", provider, exc)
                last_exc = exc

        raise RuntimeError(f"Qwen3-ASR 加载失败: {last_exc}")

    def _load_faster_whisper_locked(self) -> None:
        from faster_whisper import WhisperModel  # type: ignore

        size = self._config.whisper_model_size
        local_dir = get_models_root_dir() / f"faster-whisper-{size}"
        # 优先使用已下载的本地离线目录，做到彻底断网可用
        if local_dir.is_dir() and (local_dir / "model.bin").is_file():
            model_source = str(local_dir)
        else:
            # 若未提前下载到本地，尝试读取 Hugging Face 离线缓存或通过国内镜像直连下载
            model_source = WHISPER_REPOS.get(size, size)

        last_exc: Exception | None = None
        for provider in self._choose_providers():
            try:
                compute_type = "float16" if provider == "cuda" else "int8"
                model = WhisperModel(
                    model_source,
                    device=provider,
                    compute_type=compute_type,
                    local_files_only=local_dir.is_dir(),
                )
                self._recognizer = model
                self._active_engine = "faster_whisper"
                self._active_provider = f"{provider} ({compute_type})"
                self._active_model_path = model_source
                return
            except Exception as exc:
                logger.warning("faster-whisper 使用 %s 加载失败，尝试回退: %s", provider, exc)
                last_exc = exc

        raise RuntimeError(
            f"faster-whisper ({size}) 加载失败（断网时请先在设置页下载本地权重）: {last_exc}"
        )

    def _load_parakeet_locked(self) -> None:
        import sherpa_onnx  # type: ignore

        model_dir = Path(self._config.parakeet_model_dir.strip()) if self._config.parakeet_model_dir.strip() else (
            get_models_root_dir() / "nemo-parakeet-tdt-0.6b-v2-int8"
        )
        encoder = model_dir / "encoder.int8.onnx"
        decoder = model_dir / "decoder.int8.onnx"
        joiner = model_dir / "joiner.int8.onnx"
        tokens = model_dir / "tokens.txt"
        if not all(p.is_file() for p in (encoder, decoder, joiner, tokens)):
            raise FileNotFoundError(f"Parakeet 模型目录不完整: {model_dir}")

        cpu_threads = max(2, min(8, (os.cpu_count() or 4) // 2))
        last_exc: Exception | None = None
        for provider in self._choose_providers():
            try:
                rec = sherpa_onnx.OfflineRecognizer.from_transducer(
                    encoder=str(encoder),
                    decoder=str(decoder),
                    joiner=str(joiner),
                    tokens=str(tokens),
                    model_type="nemo_transducer",
                    num_threads=1 if provider == "cuda" else cpu_threads,
                    provider=provider,
                )
                self._recognizer = rec
                self._active_engine = "parakeet_onnx"
                self._active_provider = provider
                self._active_model_path = str(model_dir)
                return
            except Exception as exc:
                logger.warning("Parakeet 使用 %s 加载失败，尝试回退: %s", provider, exc)
                last_exc = exc

        raise RuntimeError(f"Parakeet 加载失败: {last_exc}")

    def transcribe(self, audio: np.ndarray) -> dict[str, Any]:
        """对 16 kHz 单声道浮点音频执行本地离线语音转写。"""
        if audio.size == 0 or (len(audio) / float(SAMPLE_RATE)) < MIN_AUDIO_SEC:
            return {"text": "", "elapsed_ms": 0, "provider": self._active_provider, "chunks": 0}

        if not self.ensure_loaded():
            raise RuntimeError(self._last_error or "语音识别模型尚未就绪")

        t0 = time.perf_counter()
        chunks = split_audio_at_silence(audio, SAMPLE_RATE, MAX_SINGLE_CHUNK_SEC)
        pieces: list[str] = []

        with self._lock:
            if self._active_engine in ("qwen3_onnx", "parakeet_onnx"):
                for chunk in chunks:
                    stream = self._recognizer.create_stream()
                    stream.accept_waveform(SAMPLE_RATE, chunk)
                    self._recognizer.decode_stream(stream)
                    seg_text = str(stream.result.text).strip()
                    if seg_text:
                        pieces.append(seg_text)
            elif self._active_engine == "faster_whisper":
                # 关键防归化设置：
                # 1. language_mode 为 auto 时传入 None，让 Whisper 忠实听写中英混说而不强锁纯中文；
                # 2. 通过 initial_prompt 给出自然简体中文加用户英文热词锚点，保留英文单词原貌与标点风格。
                lang_arg = None if self._config.language_mode == "auto" else self._config.language_mode
                hw_list = [w.strip() for w in self._config.hotwords if w.strip()][:60]
                prompt_hint = "以下是简体中文与英文混合口述，保留英文原词与阿拉伯小数："
                if hw_list:
                    prompt_hint += " " + ", ".join(hw_list)

                segments, _info = self._recognizer.transcribe(
                    audio,
                    language=lang_arg,
                    task="transcribe",
                    beam_size=5,
                    vad_filter=True,
                    vad_parameters={"min_silence_duration_ms": 450},
                    initial_prompt=prompt_hint,
                    condition_on_previous_text=True,
                )
                for seg in segments:
                    seg_text = seg.text.strip()
                    if seg_text:
                        pieces.append(seg_text)

        merged_text = "".join(pieces).strip()
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return {
            "text": merged_text,
            "elapsed_ms": elapsed_ms,
            "provider": self._active_provider,
            "engine": self._active_engine,
            "chunks": len(chunks),
        }


async def download_model_from_mirror(
    engine_name: str,
    config: LiuyuConfig,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """下载大体积语音模型权重到本地目录（Whisper 优先直连国内镜像源 hf-mirror.com，不走代理）。"""
    import shutil
    import tarfile

    mirror = config.model_mirror_url.rstrip("/") or "https://hf-mirror.com"
    models_root = get_models_root_dir()

    if engine_name == "qwen3_onnx":
        dest_dir = models_root / "qwen3-asr-0.6b-int8"
        if _has_qwen3_files(dest_dir):
            return {"ok": True, "engine": engine_name, "dest_dir": str(dest_dir)}

        dest_dir.mkdir(parents=True, exist_ok=True)
        archive_path = models_root / "qwen3-asr-0.6b-int8.tar.bz2.part"
        # GitHub Release 发布包按常规走源站下载
        async with httpx.AsyncClient(timeout=300.0, follow_redirects=True) as client:
            async with client.stream("GET", QWEN3_ASR_ARCHIVE_URL) as resp:
                resp.raise_for_status()
                total_bytes = int(resp.headers.get("content-length") or 0)
                downloaded = 0
                with archive_path.open("wb") as f:
                    async for chunk in resp.aiter_bytes(chunk_size=1024 * 256):
                        f.write(chunk)
                        downloaded += len(chunk)
                        if on_progress and total_bytes > 0:
                            on_progress(
                                {
                                    "engine": engine_name,
                                    "file": "sherpa-onnx-qwen3-asr-0.6B-int8.tar.bz2",
                                    "file_index": 1,
                                    "total_files": 1,
                                    "percent": min(95, int(downloaded * 100 / total_bytes)),
                                    "status": "downloading",
                                }
                            )

        if on_progress:
            on_progress({"engine": engine_name, "file": "正在解压模型权重", "file_index": 1, "total_files": 1, "percent": 96, "status": "extracting"})

        extract_tmp = models_root / "_qwen3_extract_tmp"
        if extract_tmp.exists():
            shutil.rmtree(extract_tmp, ignore_errors=True)
        extract_tmp.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive_path, "r:bz2") as tf:
            tf.extractall(extract_tmp)
        archive_path.unlink(missing_ok=True)

        # 找到解压后的根目录并迁入 dest_dir
        extracted_root = extract_tmp
        for p in extract_tmp.rglob("conv_frontend.onnx"):
            extracted_root = p.parent
            break
        if dest_dir.exists():
            shutil.rmtree(dest_dir, ignore_errors=True)
        shutil.move(str(extracted_root), str(dest_dir))
        shutil.rmtree(extract_tmp, ignore_errors=True)
        return {"ok": True, "engine": engine_name, "dest_dir": str(dest_dir)}

    if engine_name == "faster_whisper":
        size = config.whisper_model_size
        repo_id = WHISPER_REPOS.get(size, WHISPER_REPOS["large-v3-turbo"])
        dest_dir = models_root / f"faster-whisper-{size}"
        file_list = [
            "config.json",
            "model.bin",
            "preprocessor_config.json",
            "tokenizer.json",
            "vocabulary.json",
        ]
    else:
        raise ValueError(f"暂不支持自动下载引擎: {engine_name}")

    dest_dir.mkdir(parents=True, exist_ok=True)
    # trust_env=False 强制直连国内镜像源，不经过系统本地代理
    async with httpx.AsyncClient(timeout=180.0, follow_redirects=True, trust_env=False) as client:
        total_files = len(file_list)
        for idx, rel in enumerate(file_list, start=1):
            out_path = dest_dir / rel
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if out_path.is_file() and out_path.stat().st_size > 0:
                if on_progress:
                    on_progress(
                        {
                            "engine": engine_name,
                            "file": rel,
                            "file_index": idx,
                            "total_files": total_files,
                            "percent": 100,
                            "status": "skipped",
                        }
                    )
                continue

            url = f"{mirror}/{repo_id}/resolve/main/{rel}"
            tmp_path = out_path.with_suffix(out_path.suffix + ".part")
            async with client.stream("GET", url) as resp:
                if resp.status_code == 404 and rel in ("vocabulary.json", "preprocessor_config.json"):
                    continue
                resp.raise_for_status()
                total_bytes = int(resp.headers.get("content-length") or 0)
                downloaded = 0
                with tmp_path.open("wb") as f:
                    async for chunk in resp.aiter_bytes(chunk_size=1024 * 256):
                        f.write(chunk)
                        downloaded += len(chunk)
                        if on_progress and total_bytes > 0:
                            on_progress(
                                {
                                    "engine": engine_name,
                                    "file": rel,
                                    "file_index": idx,
                                    "total_files": total_files,
                                    "percent": min(99, int(downloaded * 100 / total_bytes)),
                                    "status": "downloading",
                                }
                            )
            tmp_path.replace(out_path)

    return {"ok": True, "engine": engine_name, "dest_dir": str(dest_dir)}
