# 流语

一款面向 Windows 桌面的离线实时语音听写与大语言模型润色助手，采用缓和雾蓝原生桌面配色与实时物理声波悬浮胶囊，基于 Tauri v2 与 Python 本地推理引擎打造。

## 核心特性

- **零等待抢跑录音与无损自动上屏**：常驻低开销环形预缓冲（默认 240 ms），按下全局热键（默认右侧 Shift 按住说话，亦支持点按切换与 Esc 取消）即刻拼接开口前片段不吞第一字；异步合成水滴玻璃提示音；默认无损备份并自动还原系统剪贴板。
- **显卡加速与多后端离线语音识别**：
  - **Whisper `large-v3-turbo`**（推荐显卡运行）：基于 CTranslate2 原生运行于 NVIDIA RTX 显卡 CUDA FP16，长语音毫秒级出字，严格逐字听写，极强抗英文归化；
  - **Qwen3-ASR-0.6B INT8**：支持原生热词上下文引导与多线程 CPU 低开销运行，不占显卡显存；
  - **国内直连模型镜像**：模型权重下载默认直连 `hf-mirror.com`（不经代理），亦支持离线复用本地权重。
- **三层防归化与克制型数字规范**：
  1. 语音解码层默认采用自动中英混说模式并注入高频英文热词，不将口述英文单词（如 `three`）强行归化为中文；
  2. 本地离线克制型数字规范器，必将小数与多段版本号（如 3.14、v2.3.1）、百分比（如 95.5%）、四位年份（如 2026 年）及带西文单位符号的数值（如 60 Hz、16 GB）转为阿拉伯数字，同时保留“三个”“八点半”“第二步”等自然中文习惯；
  3. 大语言模型润色层内置反归化规则、精确中英词元计数（修复纯中文长句被误判为 1 词的问题）与防提示词注入输出护栏。
- **云端默认与断网无缝离线兜底**：默认调用云端大语言模型（支持 OpenAI 兼容接口、DeepSeek、Gemini、Anthropic）与按前台焦点应用自动切换情景模板（代码与技术、即时聊天、邮件与正式文档、通用日常）；断网、未配置密钥或云端超时时，可自动切换本机 Ollama 或 `llama-server`，未启用时零卡顿直接输出本地规整结果。
- **精选两级词库**：内置高价值科技专有名词离线大小写表，并支持一键订阅拉取雾凇拼音（`iDvel/rime-ice`）或自定义 GitHub Raw 链接，自动滤除基础常见词后本地缓存离线生效。
- **实时物理声波悬浮胶囊**：独立透明置顶无焦点悬浮窗（Win32 `WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW | WS_EX_TRANSPARENT`），深石板蓝紧凑机身配 1 px 雾蓝微边，深浅桌面均清晰柔和；内部双层平滑贝塞尔声波由麦克风 9 段实时频谱经二阶弹簧阻尼逐帧物理计算，无任何静态贴图。

## 目录结构

- `src/`：React 19 + TypeScript 缓和雾蓝主控制台与独立实时声波悬浮窗前端
- `src-tauri/`：Tauri v2 Rust 桌面宿主（系统托盘、后端子进程托管、Windows 无焦点穿透浮窗）
- `backend/`：Python 实时语音引擎（FastAPI、WebSocket、sounddevice、faster-whisper、sherpa-onnx、Win32 低级键盘钩子与无损剪贴板注入）

## 开发与运行

### 1. 安装前端依赖

```powershell
pnpm install
```

### 2. 初始化后端虚拟环境

```powershell
cd backend
uv venv .venv --python 3.13
uv pip install --python .venv\Scripts\python.exe -e ".[dev]" faster-whisper onnxruntime-gpu nvidia-cublas-cu12 nvidia-cuda-runtime-cu12 nvidia-cudnn-cu12 nvidia-cufft-cu12
```

### 3. 运行单元测试

```powershell
cd backend
.\.venv\Scripts\python.exe -X utf8 -m pytest -v
```

### 4. 启动桌面端开发模式或编译独立可执行文件

开发调试模式（自动启动 Vite 开发服务器与本地语音引擎）：

```powershell
pnpm tauri dev
```

编译可双击直接运行的独立发行版（内嵌全部前端静态资源，输出至 `src-tauri/target/release/liuyu.exe`）：

```powershell
pnpm build:exe
```

也可单独启动后端引擎与前端预览：

```powershell
# 启动本地语音引擎（默认端口 38620）
.\backend\.venv\Scripts\python.exe -X utf8 .\backend\run_engine.py

# 启动前端开发服务器（默认端口 14320）
pnpm dev
```
