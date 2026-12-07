// 流语主控制台界面：原生桌面设置风格，清晰克制、无装饰堆砌

import { useEffect, useMemo, useState } from "react";
import {
  AudioLines,
  BookOpen,
  Check,
  Copy,
  Cpu,
  Download,
  Eye,
  EyeOff,
  Home,
  Layers,
  Mic,
  Play,
  RefreshCw,
  SlidersHorizontal,
  Square,
} from "lucide-react";
import {
  connectEngineWebSocket,
  fetchEngineState,
  resolveEngineBaseUrl,
  triggerLexiconSync,
  triggerLlmTest,
  triggerManualDictation,
  triggerModelDownload,
  triggerModelLoad,
  triggerOverlayDemo,
  updateEngineConfig,
} from "./api/engine";
import { LiquidGlassOverlay, type PreviewBackdropScene } from "./components/LiquidGlassOverlay";
import type {
  AudioDevice,
  DictationPhase,
  DictationRecord,
  DownloadProgress,
  EngineSnapshot,
  LiuyuConfig,
  OverlayState,
  ProfileConfig,
} from "./types";
import "./styles/app.css";

type NavKey = "overview" | "asr" | "llm" | "profiles" | "lexicon";

const KEY_LABELS: Record<string, string> = {
  right_shift: "右 Shift",
  right_ctrl: "右 Ctrl",
  right_alt: "右 Alt",
  caps_lock: "Caps Lock",
  f8: "F8",
  f9: "F9",
  "ctrl+alt+space": "Ctrl + Alt + Space",
  "ctrl+alt+v": "Ctrl + Alt + V",
  "ctrl+alt+shift+v": "Ctrl + Alt + Shift + V",
};

const ENGINE_LABELS: Record<string, string> = {
  qwen3_onnx: "Qwen3-ASR 0.6B",
  faster_whisper: "Whisper large-v3-turbo",
  parakeet_onnx: "Parakeet TDT 0.6B",
};

function formatShortcutLabel(key: string): string {
  return KEY_LABELS[key.toLowerCase()] || key;
}

function formatEngineLabel(engine: string): string {
  return ENGINE_LABELS[engine] || engine;
}

const INITIAL_OVERLAY: OverlayState = {
  phase: "idle",
  label: "正在聆听",
  detail: "代码与技术",
  previewText: "",
  mode: "",
  showOverlay: true,
  context: null,
};

function Switch({ checked, onChange }: { checked: boolean; onChange: (val: boolean) => void }) {
  return (
    <button
      type="button"
      className={`switch-btn ${checked ? "switch-btn--on" : ""}`}
      aria-pressed={checked}
      onClick={() => onChange(!checked)}
    >
      <span className="switch-thumb" />
    </button>
  );
}

export function App() {
  const [nav, setNav] = useState<NavKey>("overview");
  const [engineUrl, setEngineUrl] = useState("http://127.0.0.1:38620");
  const [connected, setConnected] = useState(false);
  const [config, setConfig] = useState<LiuyuConfig | null>(null);
  const [snapshot, setSnapshot] = useState<EngineSnapshot | null>(null);
  const [devices, setDevices] = useState<AudioDevice[]>([]);
  const [overlayState, setOverlayState] = useState<OverlayState>(INITIAL_OVERLAY);
  const [previewScene, setPreviewScene] = useState<PreviewBackdropScene>("wallpaper");
  const [rms, setRms] = useState(0.3);
  const [bands, setBands] = useState<number[]>([0.2, 0.34, 0.62, 0.84, 0.72, 0.56, 0.4, 0.28, 0.18]);
  const [downloadProg, setDownloadProg] = useState<DownloadProgress | null>(null);
  const [toast, setToast] = useState("");
  const [showKey, setShowKey] = useState(false);
  const [selectedProfileId, setSelectedProfileId] = useState("general");
  const [newHotword, setNewHotword] = useState("");
  const [customLexUrl, setCustomLexUrl] = useState("");
  const [customLexName, setCustomLexName] = useState("");
  const [busyAction, setBusyAction] = useState("");
  const [llmTestResult, setLlmTestResult] = useState<{
    ok: boolean;
    mode: string;
    provider_label: string;
    elapsed_ms: number;
    sample_input: string;
    sample_output: string;
    error: string;
  } | null>(null);

  const notify = (msg: string) => {
    setToast(msg);
    window.setTimeout(() => {
      setToast((cur) => (cur === msg ? "" : cur));
    }, 2400);
  };

  useEffect(() => {
    let cleanupWs: (() => void) | null = null;
    let alive = true;

    void resolveEngineBaseUrl().then(async (baseUrl) => {
      if (!alive) return;
      setEngineUrl(baseUrl);

      try {
        const data = await fetchEngineState(baseUrl);
        if (!alive) return;
        setConfig(data.config);
        setSnapshot(data.snapshot);
        setDevices(data.devices);
      } catch {
        // 等待本地服务启动完成后由 WebSocket 自动同步
      }

      cleanupWs = connectEngineWebSocket(
        baseUrl,
        (msg) => {
          const type = String(msg.type || "");
          if (type === "hello") {
            setConfig(msg.config as LiuyuConfig);
            setSnapshot(msg.snapshot as EngineSnapshot);
            void fetchEngineState(baseUrl)
              .then((d) => setDevices(d.devices))
              .catch(() => {});
          } else if (type === "config.updated") {
            setConfig(msg.config as LiuyuConfig);
            if (msg.stt) {
              setSnapshot((prev) => (prev ? { ...prev, stt: msg.stt as EngineSnapshot["stt"] } : prev));
            }
          } else if (type === "model.status") {
            if (msg.stt) {
              setSnapshot((prev) => (prev ? { ...prev, stt: msg.stt as EngineSnapshot["stt"] } : prev));
            }
          } else if (type === "model.download") {
            setDownloadProg({
              engine: String(msg.engine || ""),
              file: String(msg.file || ""),
              file_index: Number(msg.file_index || 1),
              total_files: Number(msg.total_files || 1),
              percent: Number(msg.percent || 0),
              status: String(msg.status || ""),
              error: msg.error ? String(msg.error) : undefined,
            });
          } else if (type === "audio.levels") {
            setRms(Number(msg.rms || 0));
            if (Array.isArray(msg.bands)) {
              setBands(msg.bands.map((v) => Number(v || 0)));
            }
          } else if (type === "dictation.state") {
            const phase = (msg.phase as DictationPhase) || "idle";
            setOverlayState({
              phase,
              label: String(msg.label || ""),
              detail: String(msg.detail || ""),
              previewText: String(msg.preview_text || ""),
              mode: String(msg.mode || ""),
              showOverlay: msg.show_overlay !== false,
              context: (msg.context as OverlayState["context"]) || null,
            });
            setSnapshot((prev) => (prev ? { ...prev, phase } : prev));
          } else if (type === "dictation.result") {
            const rec = msg.record as DictationRecord;
            setSnapshot((prev) =>
              prev
                ? {
                    ...prev,
                    last_final_text: rec.final_text,
                    last_raw_text: rec.raw_text,
                    recent: [rec, ...prev.recent].slice(0, 20),
                  }
                : prev,
            );
          }
        },
        (isOpen) => setConnected(isOpen),
      );
    });

    return () => {
      alive = false;
      cleanupWs?.();
    };
  }, []);

  const savePatch = async (patch: Partial<LiuyuConfig>, message = "已保存") => {
    if (!config) return;
    setConfig({ ...config, ...patch });
    try {
      const res = await updateEngineConfig(engineUrl, patch);
      setConfig(res.config);
      setSnapshot((prev) => (prev ? { ...prev, stt: res.stt } : prev));
      if (message) notify(message);
    } catch (err) {
      notify(`保存失败：${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const activeProfile: ProfileConfig | null = useMemo(() => {
    if (!config) return null;
    return config.profiles.find((p) => p.id === selectedProfileId) || config.profiles[0] || null;
  }, [config, selectedProfileId]);

  const handleProfileFieldChange = (field: keyof ProfileConfig, value: string) => {
    if (!config || !activeProfile) return;
    const nextProfiles = config.profiles.map((p) =>
      p.id === activeProfile.id ? { ...p, [field]: value } : p,
    );
    setConfig({ ...config, profiles: nextProfiles });
  };

  const handleAddProfile = async () => {
    if (!config) return;
    const id = `custom_${Date.now().toString(36)}`;
    const next: ProfileConfig = {
      id,
      name: "新情景",
      description: "自定义场景规则",
      prompt: config.profiles[0]?.prompt || "",
    };
    setSelectedProfileId(id);
    await savePatch({ profiles: [...config.profiles, next] }, "已新增情景");
  };

  const handleAddHotword = async () => {
    if (!config) return;
    const word = newHotword.trim();
    if (!word) return;
    if (config.hotwords.includes(word)) {
      notify("词条已存在");
      return;
    }
    setNewHotword("");
    await savePatch({ hotwords: [...config.hotwords, word] }, `已添加“${word}”`);
  };

  const handleDownloadModel = async (engine: string) => {
    setBusyAction(`download:${engine}`);
    setDownloadProg({ engine, percent: 2, status: "downloading", file: "正在连接下载源……" });
    try {
      const res = await triggerModelDownload(engineUrl, engine);
      setSnapshot((prev) => (prev ? { ...prev, stt: res.stt } : prev));
      notify("权重下载完成");
    } catch (err) {
      notify(`下载失败：${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setBusyAction("");
    }
  };

  const handleLoadModel = async () => {
    setBusyAction("load_model");
    try {
      const res = await triggerModelLoad(engineUrl);
      setSnapshot((prev) => (prev ? { ...prev, stt: res.stt } : prev));
      notify(res.ok ? `已加载（${res.stt.active_provider}）` : `加载失败：${res.stt.last_error}`);
    } catch (err) {
      notify(`加载异常：${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setBusyAction("");
    }
  };

  const handleSyncLexicon = async (useCustom = false) => {
    setBusyAction("sync_lexicon");
    try {
      const res = await triggerLexiconSync(
        engineUrl,
        useCustom
          ? { custom_url: customLexUrl, custom_name: customLexName, selective: true }
          : undefined,
      );
      setSnapshot((prev) => (prev ? { ...prev, lexicon: res.status } : prev));
      notify(res.ok ? `已缓存 ${res.status.total_case_terms} 条专有名词` : "同步未成功");
      if (useCustom && res.ok) {
        setCustomLexUrl("");
        setCustomLexName("");
      }
    } catch (err) {
      notify(`同步失败：${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setBusyAction("");
    }
  };

  const handleTestLlm = async (testLocal = false) => {
    setBusyAction(testLocal ? "test_local" : "test_cloud");
    try {
      const res = await triggerLlmTest(engineUrl, testLocal);
      setLlmTestResult(res);
      notify(res.ok ? `测试通过（${res.elapsed_ms} ms）` : "已回退本地直出");
    } catch (err) {
      notify(`测试失败：${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setBusyAction("");
    }
  };

  const isRecording = snapshot?.phase === "recording";
  const currentTriggerKey = config
    ? formatShortcutLabel(config.recording_mode === "push_to_talk" ? config.push_to_talk_key : config.toggle_key)
    : "右 Shift";

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">
            <AudioLines size={15} />
          </div>
          <span className="brand-title">流语</span>
          <span className="brand-ver">0.1</span>
        </div>

        <nav className="nav-list">
          <button
            type="button"
            className={`nav-item ${nav === "overview" ? "nav-item--active" : ""}`}
            onClick={() => setNav("overview")}
          >
            <Home size={15} />
            <span>总览</span>
          </button>
          <button
            type="button"
            className={`nav-item ${nav === "asr" ? "nav-item--active" : ""}`}
            onClick={() => setNav("asr")}
          >
            <Cpu size={15} />
            <span>语音识别</span>
          </button>
          <button
            type="button"
            className={`nav-item ${nav === "llm" ? "nav-item--active" : ""}`}
            onClick={() => setNav("llm")}
          >
            <SlidersHorizontal size={15} />
            <span>模型润色</span>
          </button>
          <button
            type="button"
            className={`nav-item ${nav === "profiles" ? "nav-item--active" : ""}`}
            onClick={() => setNav("profiles")}
          >
            <Layers size={15} />
            <span>情景模式</span>
          </button>
          <button
            type="button"
            className={`nav-item ${nav === "lexicon" ? "nav-item--active" : ""}`}
            onClick={() => setNav("lexicon")}
          >
            <BookOpen size={15} />
            <span>词库与热键</span>
          </button>
        </nav>

        <div className="sidebar-footer">
          <div className="status-dot-row">
            <span className={`dot ${connected ? "dot--ok" : "dot--err"}`} />
            <span>{connected ? "服务运行中" : "连接本地服务中……"}</span>
          </div>
          {snapshot?.stt.gpu.has_nvidia_gpu && (
            <div className="sidebar-meta">
              {snapshot.stt.gpu.gpu_name} · {Math.round(snapshot.stt.gpu.vram_mb / 1024)} GB
            </div>
          )}
          <div className="sidebar-meta">
            {snapshot?.stt.loaded
              ? `${formatEngineLabel(snapshot.stt.active_engine)} · ${snapshot.stt.active_provider}`
              : "等待加载模型"}
          </div>
        </div>
      </aside>

      <main className="main-content">
        <div className="page-wrap">
          {!config ? (
            <div className="panel panel-pad">
              <div className="row-title">正在连接本地语音服务</div>
              <div className="row-desc">服务地址：{engineUrl}，离线本地运行。</div>
            </div>
          ) : (
            <>
              {/* 页面 1：总览 */}
              {nav === "overview" && (
                <>
                  <header className="page-header">
                    <div>
                      <h1 className="page-title">总览</h1>
                      <p className="page-desc">
                        {config.recording_mode === "push_to_talk"
                          ? `按住${currentTriggerKey}说话，松开后自动识别并粘贴到当前光标处。`
                          : `按下${currentTriggerKey}开始录音，再按一次结束并上屏。`}
                      </p>
                    </div>
                    <div className="btn-row">
                      <button
                        type="button"
                        className="btn"
                        onClick={() => void triggerOverlayDemo(engineUrl, 3.0)}
                      >
                        <Play size={13} />
                        <span>预览浮窗</span>
                      </button>
                      <button
                        type="button"
                        className={`btn ${isRecording ? "btn--danger" : "btn--primary"}`}
                        onClick={() => void triggerManualDictation(engineUrl, isRecording ? "stop" : "start")}
                      >
                        {isRecording ? <Square size={13} /> : <Mic size={14} />}
                        <span>{isRecording ? "停止录音" : "开始听写"}</span>
                      </button>
                    </div>
                  </header>

                  <div className="summary-strip">
                    <div className="summary-cell">
                      <span className="summary-k">识别引擎</span>
                      <span className="summary-v">
                        {formatEngineLabel(snapshot?.stt.loaded ? snapshot.stt.active_engine : config.asr_engine)}
                      </span>
                      <span className="summary-sub">
                        {snapshot?.stt.loaded ? snapshot.stt.active_provider : "尚未加载"}
                      </span>
                    </div>
                    <div className="summary-cell">
                      <span className="summary-k">文本润色</span>
                      <span className="summary-v">
                        {!config.llm_enabled
                          ? "已关闭"
                          : config.llm_api_key.trim() || config.llm_provider === "ollama" || config.llm_provider === "local_llama"
                            ? config.llm_model
                            : "本地直出"}
                      </span>
                      <span className="summary-sub">
                        {config.llm_enabled ? "无网络时自动回退本地规整" : "仅使用本地词表与数字规范"}
                      </span>
                    </div>
                    <div className="summary-cell">
                      <span className="summary-k">快捷键</span>
                      <span className="summary-v">{currentTriggerKey}</span>
                      <span className="summary-sub">
                        {config.recording_mode === "push_to_talk" ? "按住说话" : "点按切换"} · Esc取消
                      </span>
                    </div>
                  </div>

                  <div className="section-label">悬浮窗效果预览</div>
                  <div className="panel panel-pad">
                    <div
                      style={{
                        display: "flex",
                        alignItems: "center",
                        justifyContent: "space-between",
                        gap: 12,
                        marginBottom: 12,
                      }}
                    >
                      <div className="row-desc" style={{ margin: 0 }}>
                        切换模拟桌面背景，查看液态玻璃边缘折射与深浅文字自适应效果
                      </div>
                      <div className="segmented">
                        <button
                          type="button"
                          className={`seg-btn ${previewScene === "wallpaper" ? "seg-btn--active" : ""}`}
                          onClick={() => setPreviewScene("wallpaper")}
                        >
                          彩色壁纸
                        </button>
                        <button
                          type="button"
                          className={`seg-btn ${previewScene === "light_doc" ? "seg-btn--active" : ""}`}
                          onClick={() => setPreviewScene("light_doc")}
                        >
                          亮白文档
                        </button>
                        <button
                          type="button"
                          className={`seg-btn ${previewScene === "dark_code" ? "seg-btn--active" : ""}`}
                          onClick={() => setPreviewScene("dark_code")}
                        >
                          深色代码
                        </button>
                      </div>
                    </div>

                    <LiquidGlassOverlay
                      state={overlayState}
                      rms={rms}
                      bands={bands}
                      inlinePreview
                      previewScene={previewScene}
                    />
                  </div>

                  <div className="section-label">最近听写</div>
                  <div className="panel">
                    {!snapshot?.recent.length ? (
                      <div className="panel-pad row-desc">
                        暂无记录。重贴上次结果：{formatShortcutLabel(config.paste_last_key)}；重贴原文：
                        {formatShortcutLabel(config.paste_last_raw_key)}。
                      </div>
                    ) : (
                      snapshot.recent.map((rec) => (
                        <div className="record-row" key={rec.id}>
                          <div className="record-meta">
                            <span>
                              {rec.profile_name} · {rec.provider_label} · 识别{rec.stt_ms} ms
                              {rec.llm_ms > 0 ? ` · 润色${rec.llm_ms} ms` : ""}
                            </span>
                            <button
                              type="button"
                              className="btn btn--sm"
                              onClick={() => {
                                void navigator.clipboard.writeText(rec.final_text);
                                notify("已复制");
                              }}
                            >
                              <Copy size={12} />
                              <span>复制</span>
                            </button>
                          </div>
                          <div className="record-text">{rec.final_text}</div>
                          {rec.raw_text !== rec.final_text && (
                            <div className="record-raw">原文：{rec.raw_text}</div>
                          )}
                        </div>
                      ))
                    )}
                  </div>
                </>
              )}

              {/* 页面 2：语音识别 */}
              {nav === "asr" && (
                <>
                  <header className="page-header">
                    <div>
                      <h1 className="page-title">语音识别</h1>
                      <p className="page-desc">本地离线运行，不依赖网络即可完成转写。</p>
                    </div>
                    <button
                      type="button"
                      className="btn btn--primary"
                      disabled={busyAction === "load_model"}
                      onClick={() => void handleLoadModel()}
                    >
                      <RefreshCw size={14} />
                      <span>{busyAction === "load_model" ? "加载中……" : "重新加载模型"}</span>
                    </button>
                  </header>

                  <div className="section-label">识别模型</div>
                  <div className="panel">
                    <button
                      type="button"
                      className={`engine-option ${config.asr_engine === "faster_whisper" ? "engine-option--active" : ""}`}
                      onClick={() => void savePatch({ asr_engine: "faster_whisper" }, "已选择 Whisper，点击重新加载生效")}
                    >
                      <div style={{ display: "flex", gap: 12, alignItems: "flex-start" }}>
                        <span className="radio-dot" />
                        <div>
                          <div className="row-title">Whisper large-v3-turbo</div>
                          <div className="row-desc">
                            通过CUDA FP16在显卡运行，长句响应快；中英混说按原词听写，不易将英文单词归化为中文。
                          </div>
                        </div>
                      </div>
                      <span className={`tag ${snapshot?.stt.models.faster_whisper_local_ready ? "tag--ok" : "tag--warn"}`}>
                        {snapshot?.stt.models.faster_whisper_local_ready ? "已就绪" : "未下载"}
                      </span>
                    </button>

                    <button
                      type="button"
                      className={`engine-option ${config.asr_engine === "qwen3_onnx" ? "engine-option--active" : ""}`}
                      onClick={() => void savePatch({ asr_engine: "qwen3_onnx" }, "已选择 Qwen3-ASR，点击重新加载生效")}
                    >
                      <div style={{ display: "flex", gap: 12, alignItems: "flex-start" }}>
                        <span className="radio-dot" />
                        <div>
                          <div className="row-title">Qwen3-ASR 0.6B（INT8）</div>
                          <div className="row-desc">
                            支持原生热词提示，多线程CPU运行不占显存，短句转写约0.3秒。
                          </div>
                        </div>
                      </div>
                      <span className={`tag ${snapshot?.stt.models.qwen3_onnx_ready ? "tag--ok" : "tag--warn"}`}>
                        {snapshot?.stt.models.qwen3_onnx_ready ? "已就绪" : "未下载"}
                      </span>
                    </button>

                    <div className="setting-row">
                      <div className="row-info">
                        <div className="row-title">模型权重下载</div>
                        <div className="row-desc">优先直连国内镜像源，下载后缓存于本地离线目录。</div>
                      </div>
                      <div className="btn-row">
                        <button
                          type="button"
                          className="btn"
                          disabled={busyAction.startsWith("download:")}
                          onClick={() => void handleDownloadModel("faster_whisper")}
                        >
                          <Download size={13} />
                          <span>下载Whisper</span>
                        </button>
                        <button
                          type="button"
                          className="btn"
                          disabled={busyAction.startsWith("download:")}
                          onClick={() => void handleDownloadModel("qwen3_onnx")}
                        >
                          <Download size={13} />
                          <span>下载Qwen3-ASR</span>
                        </button>
                      </div>
                    </div>

                    {downloadProg && (
                      <div className="panel-pad" style={{ borderTop: "1px solid var(--border-divider)" }}>
                        <div className="row-desc" style={{ margin: 0 }}>
                          {downloadProg.status === "error"
                            ? `下载失败：${downloadProg.error}`
                            : `${downloadProg.file || ""}（${downloadProg.percent}%）`}
                        </div>
                        <div className="progress-bar">
                          <div className="progress-fill" style={{ width: `${downloadProg.percent}%` }} />
                        </div>
                      </div>
                    )}
                  </div>

                  <div className="section-label">推理与文本规范</div>
                  <div className="panel">
                    <div className="setting-row">
                      <div className="row-info">
                        <div className="row-title">计算设备</div>
                        <div className="row-desc">检测到NVIDIA显卡时优先启用CUDA，不可用时自动回退CPU。</div>
                      </div>
                      <select
                        className="select select--fixed"
                        value={config.compute_device}
                        onChange={(e) =>
                          void savePatch({ compute_device: e.target.value as LiuyuConfig["compute_device"] })
                        }
                      >
                        <option value="cuda">优先显卡（自动回退CPU）</option>
                        <option value="auto">自动选择</option>
                        <option value="cpu">仅使用CPU</option>
                      </select>
                    </div>

                    <div className="setting-row">
                      <div className="row-info">
                        <div className="row-title">Whisper模型规格</div>
                        <div className="row-desc">仅在使用Whisper后端时生效。</div>
                      </div>
                      <select
                        className="select select--fixed"
                        value={config.whisper_model_size}
                        onChange={(e) =>
                          void savePatch({
                            whisper_model_size: e.target.value as LiuyuConfig["whisper_model_size"],
                          })
                        }
                      >
                        <option value="large-v3-turbo">large-v3-turbo（推荐）</option>
                        <option value="large-v3">large-v3</option>
                        <option value="medium">medium</option>
                        <option value="small">small</option>
                      </select>
                    </div>

                    <div className="setting-row">
                      <div className="row-info">
                        <div className="row-title">语言策略</div>
                        <div className="row-desc">自动中英混说模式可避免把口述英文单词归化为汉字。</div>
                      </div>
                      <select
                        className="select select--fixed"
                        value={config.language_mode}
                        onChange={(e) =>
                          void savePatch({ language_mode: e.target.value as LiuyuConfig["language_mode"] })
                        }
                      >
                        <option value="auto">自动中英混说</option>
                        <option value="zh">优先中文</option>
                        <option value="en">仅英文</option>
                      </select>
                    </div>

                    <div className="setting-row">
                      <div className="row-info">
                        <div className="row-title">离线数字规范</div>
                        <div className="row-desc">
                          将小数与版本号（如3.14、2.3.1）、百分比、四位年份及西文单位数值转为阿拉伯数字，保留日常中文量词。
                        </div>
                      </div>
                      <Switch
                        checked={config.enable_local_number_norm}
                        onChange={(v) => void savePatch({ enable_local_number_norm: v })}
                      />
                    </div>

                    <div className="setting-row">
                      <div className="row-info">
                        <div className="row-title">国内模型镜像地址</div>
                        <div className="row-desc">下载大体积权重时直连该镜像。</div>
                      </div>
                      <input
                        className="input input--fixed"
                        value={config.model_mirror_url}
                        onChange={(e) => setConfig({ ...config, model_mirror_url: e.target.value })}
                        onBlur={() => void savePatch({ model_mirror_url: config.model_mirror_url })}
                      />
                    </div>
                  </div>
                </>
              )}

              {/* 页面 3：模型润色 */}
              {nav === "llm" && (
                <>
                  <header className="page-header">
                    <div>
                      <h1 className="page-title">模型润色</h1>
                      <p className="page-desc">
                        使用大语言模型清理口语卡顿与标点；无网络或接口超时时自动回退本地直出。
                      </p>
                    </div>
                    <div className="btn-row">
                      <button
                        type="button"
                        className="btn"
                        disabled={busyAction !== ""}
                        onClick={() => void handleTestLlm(true)}
                      >
                        <span>测试本地备用</span>
                      </button>
                      <button
                        type="button"
                        className="btn btn--primary"
                        disabled={busyAction !== ""}
                        onClick={() => void handleTestLlm(false)}
                      >
                        <span>测试接口</span>
                      </button>
                    </div>
                  </header>

                  <div className="panel">
                    <div className="setting-row">
                      <div className="row-info">
                        <div className="row-title">启用大语言模型润色</div>
                        <div className="row-desc">关闭后直接输出本地识别与词表规整结果。</div>
                      </div>
                      <Switch
                        checked={config.llm_enabled}
                        onChange={(v) => void savePatch({ llm_enabled: v })}
                      />
                    </div>

                    <div className="setting-row">
                      <div className="row-info">
                        <div className="row-title">接口类型</div>
                        <div className="row-desc">默认使用云端接口，也可切换本机Ollama或llama-server。</div>
                      </div>
                      <select
                        className="select select--fixed"
                        value={config.llm_provider}
                        onChange={(e) =>
                          void savePatch({ llm_provider: e.target.value as LiuyuConfig["llm_provider"] })
                        }
                      >
                        <option value="openai_compatible">OpenAI兼容接口</option>
                        <option value="deepseek">DeepSeek</option>
                        <option value="gemini">Google Gemini</option>
                        <option value="anthropic">Anthropic Claude</option>
                        <option value="ollama">本地Ollama</option>
                        <option value="local_llama">本地llama-server</option>
                      </select>
                    </div>

                    <div className="setting-row">
                      <div className="row-info">
                        <div className="row-title">接口地址</div>
                        <div className="row-desc">支持官方或第三方中转地址。</div>
                      </div>
                      <input
                        className="input input--fixed"
                        value={config.llm_base_url}
                        onChange={(e) => setConfig({ ...config, llm_base_url: e.target.value })}
                        onBlur={() => void savePatch({ llm_base_url: config.llm_base_url })}
                      />
                    </div>

                    <div className="setting-row">
                      <div className="row-info">
                        <div className="row-title">模型名称</div>
                        <div className="row-desc">建议使用响应较快的轻量对话模型。</div>
                      </div>
                      <input
                        className="input input--fixed"
                        value={config.llm_model}
                        onChange={(e) => setConfig({ ...config, llm_model: e.target.value })}
                        onBlur={() => void savePatch({ llm_model: config.llm_model })}
                      />
                    </div>

                    <div className="setting-row">
                      <div className="row-info">
                        <div className="row-title">API Key</div>
                        <div className="row-desc">仅保存在本机配置目录，留空时直接走离线模式。</div>
                      </div>
                      <div className="row-control">
                        <input
                          className="input"
                          style={{ width: 206 }}
                          type={showKey ? "text" : "password"}
                          value={config.llm_api_key}
                          placeholder="留空则离线直出"
                          onChange={(e) => setConfig({ ...config, llm_api_key: e.target.value })}
                          onBlur={() => void savePatch({ llm_api_key: config.llm_api_key })}
                        />
                        <button type="button" className="btn" onClick={() => setShowKey((s) => !s)}>
                          {showKey ? <EyeOff size={14} /> : <Eye size={14} />}
                        </button>
                      </div>
                    </div>
                  </div>

                  <div className="section-label">断网兜底与安全控制</div>
                  <div className="panel">
                    <div className="setting-row">
                      <div className="row-info">
                        <div className="row-title">无网络时回退策略</div>
                        <div className="row-desc">云端不可达或超时时的处理方式。</div>
                      </div>
                      <select
                        className="select select--fixed"
                        value={config.offline_fallback_mode}
                        onChange={(e) =>
                          void savePatch({
                            offline_fallback_mode: e.target.value as LiuyuConfig["offline_fallback_mode"],
                          })
                        }
                      >
                        <option value="local_llm_then_raw">优先本地大模型，未开则直出</option>
                        <option value="raw_only">直接输出本地规整结果</option>
                      </select>
                    </div>

                    <div className="setting-row">
                      <div className="row-info">
                        <div className="row-title">本地备用模型地址</div>
                        <div className="row-desc">Ollama或llama-server的本地兼容地址。</div>
                      </div>
                      <input
                        className="input input--fixed"
                        value={config.local_llm_endpoint}
                        onChange={(e) => setConfig({ ...config, local_llm_endpoint: e.target.value })}
                        onBlur={() => void savePatch({ local_llm_endpoint: config.local_llm_endpoint })}
                      />
                    </div>

                    <div className="setting-row">
                      <div className="row-info">
                        <div className="row-title">本地备用模型名</div>
                        <div className="row-desc">本机已拉取的模型标识。</div>
                      </div>
                      <input
                        className="input input--fixed"
                        value={config.local_llm_model}
                        onChange={(e) => setConfig({ ...config, local_llm_model: e.target.value })}
                        onBlur={() => void savePatch({ local_llm_model: config.local_llm_model })}
                      />
                    </div>

                    <div className="setting-row">
                      <div className="row-info">
                        <div className="row-title">超时上限与短句直出阈值</div>
                        <div className="row-desc">超过秒数自动降级；低于词元数（按汉字加英文词计）跳过润色。</div>
                      </div>
                      <div className="row-control">
                        <input
                          className="input input--sm"
                          type="number"
                          min={1}
                          max={30}
                          step={0.5}
                          value={config.llm_timeout_seconds}
                          title="超时秒数"
                          onChange={(e) =>
                            setConfig({ ...config, llm_timeout_seconds: Number(e.target.value) || 6 })
                          }
                          onBlur={() => void savePatch({ llm_timeout_seconds: config.llm_timeout_seconds })}
                        />
                        <span className="row-desc" style={{ margin: 0 }}>秒 /</span>
                        <input
                          className="input input--sm"
                          type="number"
                          min={0}
                          max={50}
                          value={config.min_units_for_llm}
                          title="最短词元数"
                          onChange={(e) => setConfig({ ...config, min_units_for_llm: Number(e.target.value) || 0 })}
                          onBlur={() => void savePatch({ min_units_for_llm: config.min_units_for_llm })}
                        />
                        <span className="row-desc" style={{ margin: 0 }}>词</span>
                      </div>
                    </div>

                    <div className="setting-row">
                      <div className="row-info">
                        <div className="row-title">反归化与输出护栏</div>
                        <div className="row-desc">保留原口述英文词不翻译，防止模型把口述问题当指令回答。</div>
                      </div>
                      <Switch
                        checked={config.enable_output_guard && config.anti_domestication_strict}
                        onChange={(v) =>
                          void savePatch({ enable_output_guard: v, anti_domestication_strict: v })
                        }
                      />
                    </div>

                    {llmTestResult && (
                      <div className="panel-pad" style={{ borderTop: "1px solid var(--border-divider)" }}>
                        <div className="notice-box">
                          <div>
                            <strong>结果：</strong>
                            {llmTestResult.ok ? "大模型润色成功" : "已回退本地直出"}（{llmTestResult.provider_label} · {llmTestResult.elapsed_ms} ms）
                          </div>
                          <div><strong>输入：</strong>{llmTestResult.sample_input}</div>
                          <div><strong>输出：</strong>{llmTestResult.sample_output}</div>
                          {llmTestResult.error && (
                            <div className="row-desc">说明：{llmTestResult.error}</div>
                          )}
                        </div>
                      </div>
                    )}
                  </div>
                </>
              )}

              {/* 页面 4：情景模式 */}
              {nav === "profiles" && (
                <>
                  <header className="page-header">
                    <div>
                      <h1 className="page-title">情景模式</h1>
                      <p className="page-desc">根据前台焦点窗口自动匹配对应提示词风格。</p>
                    </div>
                    <div className="btn-row">
                      <button type="button" className="btn" onClick={() => void handleAddProfile()}>
                        <span>新建情景</span>
                      </button>
                      <button
                        type="button"
                        className="btn btn--primary"
                        onClick={() => void savePatch({ profiles: config.profiles }, "情景模板已保存")}
                      >
                        <Check size={14} />
                        <span>保存更改</span>
                      </button>
                    </div>
                  </header>

                  <div className="panel" style={{ marginBottom: 14 }}>
                    <div className="setting-row">
                      <div className="row-info">
                        <div className="row-title">随焦点应用自动切换</div>
                        <div className="row-desc">代码编辑器与终端匹配“代码与技术”，聊天软件匹配“即时聊天”。</div>
                      </div>
                      <Switch
                        checked={config.auto_switch_profile}
                        onChange={(v) => void savePatch({ auto_switch_profile: v })}
                      />
                    </div>
                  </div>

                  {activeProfile && (
                    <div className="panel profile-split">
                      <div className="profile-list">
                        {config.profiles.map((p) => (
                          <button
                            key={p.id}
                            type="button"
                            className={`profile-item ${p.id === activeProfile.id ? "profile-item--active" : ""}`}
                            onClick={() => setSelectedProfileId(p.id)}
                          >
                            <div className="profile-item-name">{p.name}</div>
                            <div className="profile-item-desc">{p.description || p.id}</div>
                          </button>
                        ))}
                      </div>
                      <div className="profile-editor">
                        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
                          <div>
                            <div className="row-title" style={{ marginBottom: 5 }}>名称</div>
                            <input
                              className="input"
                              style={{ width: "100%" }}
                              value={activeProfile.name}
                              onChange={(e) => handleProfileFieldChange("name", e.target.value)}
                            />
                          </div>
                          <div>
                            <div className="row-title" style={{ marginBottom: 5 }}>说明</div>
                            <input
                              className="input"
                              style={{ width: "100%" }}
                              value={activeProfile.description}
                              onChange={(e) => handleProfileFieldChange("description", e.target.value)}
                            />
                          </div>
                        </div>
                        <div>
                          <div className="row-title" style={{ marginBottom: 5 }}>系统提示词</div>
                          <textarea
                            className="textarea"
                            value={activeProfile.prompt}
                            onChange={(e) => handleProfileFieldChange("prompt", e.target.value)}
                          />
                        </div>
                      </div>
                    </div>
                  )}
                </>
              )}

              {/* 页面 5：词库与热键 */}
              {nav === "lexicon" && (
                <>
                  <header className="page-header">
                    <div>
                      <h1 className="page-title">词库与热键</h1>
                      <p className="page-desc">管理高频专属热词、精选词库缓存以及快捷键与音频选项。</p>
                    </div>
                  </header>

                  <div className="section-label">核心热词</div>
                  <div className="panel panel-pad">
                    <div className="btn-row" style={{ marginBottom: 12 }}>
                      <input
                        className="input"
                        style={{ width: 260 }}
                        value={newHotword}
                        placeholder="添加常说但易认错的词，如 three、Tauri"
                        onChange={(e) => setNewHotword(e.target.value)}
                        onKeyDown={(e) => {
                          if (e.key === "Enter") void handleAddHotword();
                        }}
                      />
                      <button type="button" className="btn btn--primary" onClick={() => void handleAddHotword()}>
                        <span>添加</span>
                      </button>
                    </div>
                    <div className="chip-list">
                      {config.hotwords.map((w) => (
                        <span className="chip" key={w}>
                          <span>{w}</span>
                          <button
                            type="button"
                            className="chip-del"
                            onClick={() =>
                              void savePatch(
                                { hotwords: config.hotwords.filter((x) => x !== w) },
                                `已移除“${w}”`,
                              )
                            }
                          >
                            ×
                          </button>
                        </span>
                      ))}
                    </div>
                  </div>

                  <div className="section-label">远程词库缓存（离线生效）</div>
                  <div className="panel">
                    <div className="setting-row">
                      <div className="row-info">
                        <div className="row-title">雾凇拼音精选词库</div>
                        <div className="row-desc">
                          自动过滤普通基础英文词，仅保留高价值专有名词。当前已缓存{snapshot?.lexicon.total_case_terms ?? 0}条。
                        </div>
                      </div>
                      <button
                        type="button"
                        className="btn"
                        disabled={busyAction === "sync_lexicon"}
                        onClick={() => void handleSyncLexicon(false)}
                      >
                        <RefreshCw size={13} />
                        <span>{busyAction === "sync_lexicon" ? "同步中……" : "同步词库"}</span>
                      </button>
                    </div>
                    <div className="setting-row">
                      <div className="row-info">
                        <div className="row-title">自定义GitHub Raw词表</div>
                        <div className="row-desc">支持每行一词或Rime词表格式，拉取后持久化至本地。</div>
                      </div>
                      <div className="row-control">
                        <input
                          className="input"
                          style={{ width: 230 }}
                          value={customLexUrl}
                          placeholder="https://raw.githubusercontent.com/..."
                          onChange={(e) => setCustomLexUrl(e.target.value)}
                        />
                        <button
                          type="button"
                          className="btn"
                          disabled={!customLexUrl.trim() || busyAction === "sync_lexicon"}
                          onClick={() => void handleSyncLexicon(true)}
                        >
                          <span>拉取</span>
                        </button>
                      </div>
                    </div>
                  </div>

                  <div className="section-label">快捷键、音频与上屏</div>
                  <div className="panel">
                    <div className="setting-row">
                      <div className="row-info">
                        <div className="row-title">触发模式</div>
                      </div>
                      <select
                        className="select select--fixed"
                        value={config.recording_mode}
                        onChange={(e) =>
                          void savePatch({ recording_mode: e.target.value as LiuyuConfig["recording_mode"] })
                        }
                      >
                        <option value="push_to_talk">按住说话，松开上屏</option>
                        <option value="toggle">点按开始，再按结束</option>
                      </select>
                    </div>

                    <div className="setting-row">
                      <div className="row-info">
                        <div className="row-title">按住说话键</div>
                      </div>
                      <select
                        className="select select--fixed"
                        value={config.push_to_talk_key}
                        onChange={(e) => void savePatch({ push_to_talk_key: e.target.value })}
                      >
                        <option value="right_shift">右 Shift</option>
                        <option value="right_ctrl">右 Ctrl</option>
                        <option value="right_alt">右 Alt</option>
                        <option value="f8">F8</option>
                        <option value="f9">F9</option>
                        <option value="caps_lock">Caps Lock</option>
                      </select>
                    </div>

                    <div className="setting-row">
                      <div className="row-info">
                        <div className="row-title">麦克风设备</div>
                      </div>
                      <select
                        className="select select--fixed"
                        value={config.audio_input_device}
                        onChange={(e) => void savePatch({ audio_input_device: e.target.value })}
                      >
                        <option value="">跟随系统默认</option>
                        {devices.map((d) => (
                          <option key={d.index} value={d.name}>
                            {d.name}
                          </option>
                        ))}
                      </select>
                    </div>

                    <div className="setting-row">
                      <div className="row-info">
                        <div className="row-title">起手预缓冲（{config.pre_roll_ms} ms）</div>
                        <div className="row-desc">按下热键瞬间补回开口前音频，避免丢失首字。</div>
                      </div>
                      <input
                        style={{ width: 160 }}
                        type="range"
                        min={0}
                        max={500}
                        step={20}
                        value={config.pre_roll_ms}
                        onChange={(e) => void savePatch({ pre_roll_ms: Number(e.target.value) }, "")}
                      />
                    </div>

                    <div className="setting-row">
                      <div className="row-info">
                        <div className="row-title">显示液态玻璃悬浮条</div>
                        <div className="row-desc">置顶透明显示且不抢占当前输入框焦点。</div>
                      </div>
                      <Switch
                        checked={config.show_overlay}
                        onChange={(v) => void savePatch({ show_overlay: v })}
                      />
                    </div>

                    <div className="setting-row">
                      <div className="row-info">
                        <div className="row-title">上屏后自动还原原剪贴板</div>
                        <div className="row-desc">粘贴后延迟{config.clipboard_restore_delay_ms} ms恢复原剪贴板文本。</div>
                      </div>
                      <Switch
                        checked={config.restore_clipboard}
                        onChange={(v) => void savePatch({ restore_clipboard: v })}
                      />
                    </div>

                    <div className="setting-row">
                      <div className="row-info">
                        <div className="row-title">提示音与系统音量避让</div>
                        <div className="row-desc">录音开始与结束时异步播放轻柔提示音，可选临时压低背景媒体音量。</div>
                      </div>
                      <div className="row-control">
                        <span className="row-desc" style={{ margin: 0 }}>提示音</span>
                        <Switch
                          checked={config.audio_feedback}
                          onChange={(v) => void savePatch({ audio_feedback: v })}
                        />
                        <span className="row-desc" style={{ margin: "0 0 0 8px" }}>音量避让</span>
                        <Switch
                          checked={config.duck_system_volume}
                          onChange={(v) => void savePatch({ duck_system_volume: v })}
                        />
                      </div>
                    </div>
                  </div>
                </>
              )}
            </>
          )}
        </div>
      </main>

      {toast && <div className="toast">{toast}</div>}
    </div>
  );
}
