"""流语本地语音引擎命令行启动入口。"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# 确保直接执行本脚本时能找到同级包
_BACKEND_ROOT = Path(__file__).resolve().parent
if str(_BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(_BACKEND_ROOT))

from liuyu_engine.cuda_runtime import register_cuda_dll_directories


def main() -> None:
    parser = argparse.ArgumentParser(description="启动流语本地实时语音听写与润色引擎")
    parser.add_argument("--host", default="127.0.0.1", help="监听主机地址，默认仅绑定本机回路")
    parser.add_argument("--port", type=int, default=38620, help="监听端口号，默认 38620")
    parser.add_argument("--log-level", default="info", help="日志级别")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    # 在导入任何 CUDA / ONNX 库之前优先注册显卡 DLL 路径
    register_cuda_dll_directories()

    import uvicorn

    from liuyu_engine.server import create_app

    app = create_app()
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)


if __name__ == "__main__":
    main()
