// 流语本地引擎 HTTP 与 WebSocket 通信客户端（纯本机回路，离线零依赖）

import type { AudioDevice, EngineSnapshot, LiuyuConfig, SttStatus } from "../types";

export const DEFAULT_ENGINE_BASE_URL = "http://127.0.0.1:38620";

/** 检测当前页面是否运行在 Tauri 桌面宿主环境中 */
export function isTauriRuntime(): boolean {
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

/** 安全调用 Tauri 后端命令（在普通浏览器调试时自动静默降级） */
export async function safeInvoke<T = unknown>(
  cmd: string,
  args?: Record<string, unknown>,
): Promise<T | null> {
  if (!isTauriRuntime()) return null;
  try {
    const { invoke } = await import("@tauri-apps/api/core");
    return await invoke<T>(cmd, args);
  } catch {
    return null;
  }
}

/** 获取本地语音引擎地址（优先向 Tauri 宿主询问，回退默认端口 38620） */
export async function resolveEngineBaseUrl(): Promise<string> {
  const fromTauri = await safeInvoke<string>("get_engine_url");
  return fromTauri || DEFAULT_ENGINE_BASE_URL;
}

export async function fetchEngineState(baseUrl: string): Promise<{
  config: LiuyuConfig;
  snapshot: EngineSnapshot;
  devices: AudioDevice[];
}> {
  const res = await fetch(`${baseUrl}/api/state`);
  if (!res.ok) throw new Error(`引擎状态获取失败 (${res.status})`);
  return res.json();
}

export async function updateEngineConfig(
  baseUrl: string,
  patch: Partial<LiuyuConfig>,
): Promise<{ ok: boolean; config: LiuyuConfig; stt: SttStatus }> {
  const res = await fetch(`${baseUrl}/api/config`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(patch),
  });
  if (!res.ok) {
    const msg = await res.text();
    throw new Error(msg || `保存配置失败 (${res.status})`);
  }
  return res.json();
}

export async function triggerModelLoad(baseUrl: string): Promise<{ ok: boolean; stt: SttStatus }> {
  const res = await fetch(`${baseUrl}/api/model/load`, { method: "POST" });
  if (!res.ok) throw new Error(`模型加载请求失败 (${res.status})`);
  return res.json();
}

export async function triggerModelDownload(
  baseUrl: string,
  engine: string,
): Promise<{ ok: boolean; dest_dir: string; stt: SttStatus }> {
  const res = await fetch(`${baseUrl}/api/model/download`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ engine }),
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || `下载失败 (${res.status})`);
  }
  return res.json();
}

export async function triggerLexiconSync(
  baseUrl: string,
  payload?: { custom_url?: string; custom_name?: string; selective?: boolean },
): Promise<{ ok: boolean; results: Array<Record<string, unknown>>; status: EngineSnapshot["lexicon"] }> {
  const res = await fetch(`${baseUrl}/api/lexicon/sync`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload || {}),
  });
  if (!res.ok) throw new Error(`词库同步失败 (${res.status})`);
  return res.json();
}

export async function triggerLlmTest(
  baseUrl: string,
  testLocal = false,
): Promise<{
  ok: boolean;
  mode: string;
  provider_label: string;
  elapsed_ms: number;
  sample_input: string;
  sample_output: string;
  error: string;
}> {
  const res = await fetch(`${baseUrl}/api/llm/test`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ test_local: testLocal }),
  });
  if (!res.ok) throw new Error(`模型测试请求失败 (${res.status})`);
  return res.json();
}

export async function triggerOverlayDemo(baseUrl: string, durationSec = 3.2): Promise<void> {
  await fetch(`${baseUrl}/api/overlay/demo`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ duration_sec: durationSec }),
  });
}

export async function triggerManualDictation(
  baseUrl: string,
  action: "start" | "stop" | "cancel",
): Promise<void> {
  await fetch(`${baseUrl}/api/dictation/${action}`, { method: "POST" });
}

/** 创建带自动重连与心跳保活的本地 WebSocket 客户端 */
export function connectEngineWebSocket(
  baseUrl: string,
  onEvent: (data: Record<string, unknown>) => void,
  onConnectionChange?: (connected: boolean) => void,
): () => void {
  const wsUrl = baseUrl.replace(/^http/, "ws") + "/ws";
  let socket: WebSocket | null = null;
  let closedByUser = false;
  let reconnectTimer: number | null = null;
  let pingTimer: number | null = null;

  const clearTimers = () => {
    if (reconnectTimer !== null) {
      window.clearTimeout(reconnectTimer);
      reconnectTimer = null;
    }
    if (pingTimer !== null) {
      window.clearInterval(pingTimer);
      pingTimer = null;
    }
  };

  const open = () => {
    if (closedByUser) return;
    try {
      socket = new WebSocket(wsUrl);
    } catch {
      onConnectionChange?.(false);
      reconnectTimer = window.setTimeout(open, 1200);
      return;
    }

    socket.onopen = () => {
      onConnectionChange?.(true);
      pingTimer = window.setInterval(() => {
        if (socket && socket.readyState === WebSocket.OPEN) {
          socket.send("ping");
        }
      }, 15000);
    };

    socket.onmessage = (ev) => {
      try {
        const parsed = JSON.parse(ev.data) as Record<string, unknown>;
        if (parsed.type !== "pong") {
          onEvent(parsed);
        }
      } catch {
        // 忽略非法帧
      }
    };

    socket.onclose = () => {
      clearTimers();
      onConnectionChange?.(false);
      if (!closedByUser) {
        reconnectTimer = window.setTimeout(open, 1200);
      }
    };

    socket.onerror = () => {
      try {
        socket?.close();
      } catch {
        // 忽略关闭错误
      }
    };
  };

  open();

  return () => {
    closedByUser = true;
    clearTimers();
    try {
      socket?.close();
    } catch {
      // 忽略关闭错误
    }
  };
}
