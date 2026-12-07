"""Windows 显卡运行时 DLL 注册与本机 NVIDIA GPU 真实可用性检测工具。

同时兼顾两套显卡推理链：
1. 系统级 CUDA 13（如 CUDA v13.3/bin/x64），供最新版 onnxruntime-gpu 1.32+ 在 RTX 50 系列显卡上原生运行；
2. 虚拟环境内 pip 安装的 CUDA 12 与 cuDNN 9 运行时，供 ctranslate2（faster-whisper）与 sherpa-onnx 使用。
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

# 保存 Windows DLL 目录句柄，防止被垃圾回收后路径失效
_DLL_DIR_HANDLES: list[Any] = []
_CUDA_DIRS_REGISTERED = False


def register_cuda_dll_directories() -> list[str]:
    """扫描并注册系统 CUDA 13、虚拟环境 CUDA 12 及 cuDNN 9 运行时目录。"""
    global _CUDA_DIRS_REGISTERED
    registered: list[str] = []

    if sys.platform != "win32":
        return registered

    candidate_dirs: list[Path] = []

    # 1. 优先扫描当前虚拟环境 site-packages/nvidia/*/bin（CUDA 12 + cuDNN 9）
    for sp in sys.path:
        if not sp:
            continue
        nvidia_root = Path(sp) / "nvidia"
        if nvidia_root.is_dir():
            for pkg_dir in sorted(nvidia_root.iterdir()):
                bin_dir = pkg_dir / "bin"
                if bin_dir.is_dir():
                    candidate_dirs.append(bin_dir)

    # 2. 注册系统级 CUDA 13 与 CUDA 12 工具包 bin 目录（含 x64 子目录）
    cuda_root = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
    if cuda_root.is_dir():
        for ver_dir in sorted(cuda_root.iterdir(), reverse=True):
            for sub in (ver_dir / "bin" / "x64", ver_dir / "bin"):
                if sub.is_dir():
                    candidate_dirs.append(sub)

    # 3. 追加系统级 cuDNN 目录作为兜底
    cudnn_root = Path(r"C:\Program Files\NVIDIA\CUDNN")
    if cudnn_root.is_dir():
        for ver_dir in sorted(cudnn_root.iterdir(), reverse=True):
            for sub in (ver_dir / "bin" / "13.0", ver_dir / "bin" / "12.9", ver_dir / "bin" / "12.8", ver_dir / "bin"):
                if sub.is_dir():
                    candidate_dirs.append(sub)

    current_path = os.environ.get("PATH", "")
    path_parts = [p for p in current_path.split(os.pathsep) if p]
    seen_lower = {p.lower() for p in path_parts}
    new_prefix: list[str] = []

    for d in candidate_dirs:
        d_str = str(d.resolve())
        if d_str.lower() in {r.lower() for r in registered}:
            continue
        try:
            if hasattr(os, "add_dll_directory"):
                handle = os.add_dll_directory(d_str)
                _DLL_DIR_HANDLES.append(handle)
            registered.append(d_str)
            if d_str.lower() not in seen_lower:
                new_prefix.append(d_str)
                seen_lower.add(d_str.lower())
        except OSError:
            continue

    if new_prefix:
        os.environ["PATH"] = os.pathsep.join(new_prefix + path_parts)

    _CUDA_DIRS_REGISTERED = True
    return registered


def can_sherpa_load_cuda() -> bool:
    """实测验证 sherpa-onnx 自带的 onnxruntime_providers_cuda.dll 在当前机器上能否真正初始化成功。

    注意：sherpa-onnx 内部在 CUDA DLL 初始化失败（如 Error 1114）时会静默回退到 CPU 而不抛异常，
    因此必须通过此探针真实校验，避免界面虚报已开启显卡加速。
    """
    if sys.platform != "win32":
        return False
    if not _CUDA_DIRS_REGISTERED:
        register_cuda_dll_directories()
    try:
        import sherpa_onnx  # type: ignore

        lib_dir = Path(sherpa_onnx.__file__).resolve().parent / "lib"
        prov_dll = lib_dir / "onnxruntime_providers_cuda.dll"
        if not prov_dll.is_file():
            return False
        if hasattr(os, "add_dll_directory"):
            _DLL_DIR_HANDLES.append(os.add_dll_directory(str(lib_dir)))
        ctypes.WinDLL(str(prov_dll))
        return True
    except Exception:
        return False


def detect_gpu_info() -> dict[str, Any]:
    """查询本机 NVIDIA 显卡型号、总显存及各推理后端的真实 CUDA 可用性。"""
    if not _CUDA_DIRS_REGISTERED:
        register_cuda_dll_directories()

    info: dict[str, Any] = {
        "has_nvidia_gpu": False,
        "gpu_name": "",
        "vram_mb": 0,
        "cuda_available": False,
        "ctranslate2_cuda": False,
        "sherpa_cuda": False,
        "onnx_providers": [],
    }

    try:
        creationflags = 0x08000000 if sys.platform == "win32" else 0
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
            creationflags=creationflags,
        ).strip()
        if out:
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            if len(parts) >= 2:
                info["has_nvidia_gpu"] = True
                info["gpu_name"] = parts[0]
                info["vram_mb"] = int(float(parts[1]))
    except Exception:
        pass

    try:
        import ctranslate2  # type: ignore

        if int(ctranslate2.get_cuda_device_count()) > 0:
            info["ctranslate2_cuda"] = True
            info["cuda_available"] = True
    except Exception:
        pass

    try:
        import onnxruntime as ort  # type: ignore

        providers = list(ort.get_available_providers())
        info["onnx_providers"] = providers
        if "CUDAExecutionProvider" in providers:
            info["cuda_available"] = True
    except Exception:
        pass

    info["sherpa_cuda"] = can_sherpa_load_cuda()
    if info["sherpa_cuda"]:
        info["cuda_available"] = True

    return info
