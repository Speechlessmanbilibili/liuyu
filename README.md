# 流语

面向 Windows 桌面的纯浅色原生离线语音听写与大模型润色助手，基于纯 Rust 与 GPUI 构建。

## 核心特性

- **单键自适应快捷键**：默认右 `Shift` 一键双用——短按（小于 380 ms）进入免手按切换录音、再按即停，长按（满 380 ms）松手即停；按住主键同时配合其他键输入大写字母或标点时自动静默取消，录音中按 `Esc` 随时取消，亦可在设置中切回纯单击切换或纯长按说话。
- **场景智能分流与精准“的、地、得”校准**：
  - **AI 环境保留完整原话**：自动识别 Antigravity、Cursor、VS Code、终端及浏览器中的 AI 对话标签页（英文关键词按词边界精确匹配，不误伤普通网页或聊天软件），跳过整段改写以完整保留原始口述与思维过程；可选开启基于结构化编号定位的“的、地、得”校准，按精确字节坐标原位替换用错单字，不增删改写其他任何内容（句中无对应字时直接跳过请求）；
  - **日常环境大模型润色**：其余所有常规软件与网页自动按情景模板（通用日常、即时聊天、邮件与正式文档、代码与技术）走大模型顺句与纠错，支持 OpenAI 兼容接口、DeepSeek、Google Gemini、Anthropic Claude 及本机 Ollama 或 `llama-server`，未配置 API Key 或断网时自动保留原话。
- **离线千问识别与克制本地规整**：
  - 原生 FFI 直连本地离线**千问 Qwen3-ASR 0.6B** 模型（支持专有热词词库与自定义替换表）；默认说完按停后统一识别进框，也可按习惯切回边说边进框；
  - 本地离线规整明确的小数、多段版本号、百分比、四位年份、带“分”字的精确时刻（如“八点二十五分”转为 `8:25`）以及 3 类多字科技单位（频率 `Hz`、`kHz`、`MHz`、`GHz`，微尺度耗时 `ms`、`μs`、`ns`，电池容量 `mAh`、`Wh`），保护“八点半”“三个方案”“几十毫秒”等自然中文表达，日常与 AI 环境均生效。
- **三档防丢字剪贴板保护**：常见输入框上屏后自动还原原剪贴板；明确无输入框（桌面空白、任务栏、菜单态、只读页面等）直接留存剪贴板而不误发粘贴；特殊自绘窗口照常尝试输入并同步在剪贴板留底。
- **柔和浅色界面与原生满帧动效**：低饱和石板蓝纯浅色四页控制台，原生硬件垂直同步满刷新率平滑滚动；顶部极简大声纹波浪悬浮条紧跟真实音量实时跃动，待机与退场后彻底隐藏无痕；支持按需启停麦克风、单实例唤醒、系统托盘驻留与开机静默自启。

## 目录结构

- `rust/`：纯 Rust 核心源码与 GPUI 界面（`main.rs`、`config.rs`、`audio.rs`、`sherpa.rs`、`hotkeys.rs`、`context.rs`、`text_norm.rs`、`llm.rs`、`injector.rs`、`pipeline.rs`、`windows_app.rs`、`ui/`）
- `assets/`：低饱和石板蓝多尺寸应用与托盘图标（`icon.ico`）
- `vendor/sherpa-onnx/`：Windows 原生推理动态库（`sherpa-onnx-c-api.dll` 与 `onnxruntime.dll`）
- `installer/`：NSIS Windows 安装向导脚本（`liuyu.nsi`）
- `scripts/`：本地一键安装包构建脚本（`build-installer.ps1`）
- `Cargo.toml` 与 `build.rs`：依赖配置、图标资源嵌入与推理库同步脚本

## 安装与数据路径

- **默认安装目录**：`%LOCALAPPDATA%\Programs\Liuyu`（无需管理员权限，自动注册至 Windows“已安装的应用”与开始菜单）
- **配置与本地模型目录**：`%LOCALAPPDATA%\Liuyu`（覆盖升级自动保留配置、API Key、热词词库与已下载的千问模型）

## 开发、测试与本地打包

### 1. 运行全量单元测试

```powershell
cargo test --bin liuyu -- --nocapture
```

### 2. 编译发行版可执行文件

```powershell
cargo build --release
```

产物输出至 `target/release/liuyu.exe`（同级自动同步 `sherpa-onnx-c-api.dll` 与 `onnxruntime.dll`）。

### 3. 本地制作 Windows 安装程序

需本机已安装 [NSIS](https://nsis.sourceforge.io/)（`makensis.exe`），在项目根目录执行：

```powershell
.\scripts\build-installer.ps1
```

若已刚编译好发行版可执行文件，可跳过重复编译直接打包：

```powershell
.\scripts\build-installer.ps1 -SkipBuild
```

安装包输出至 `dist/Liuyu-Setup-0.3.0-x64.exe`。
