// 独立透明置顶液态玻璃悬浮窗入口：订阅本地引擎状态并在弹出瞬间采样底层真实桌面像素实现物理折射

import { StrictMode, useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { connectEngineWebSocket, resolveEngineBaseUrl, safeInvoke } from "./api/engine";
import { LiquidGlassOverlay } from "./components/LiquidGlassOverlay";
import type { DictationContext, DictationPhase, OverlayState } from "./types";

const INITIAL_OVERLAY: OverlayState = {
  phase: "idle",
  label: "",
  detail: "",
  previewText: "",
  mode: "",
  showOverlay: true,
  context: null,
};

function OverlayApp() {
  const [state, setState] = useState<OverlayState>(INITIAL_OVERLAY);
  const [rms, setRms] = useState(0);
  const [bands, setBands] = useState<number[]>([0.12, 0.2, 0.28, 0.34, 0.3, 0.22, 0.16, 0.12, 0.1]);
  const [backdropUrl, setBackdropUrl] = useState("");
  const [backdropIsLight, setBackdropIsLight] = useState(false);
  const hideTimerRef = useRef<number | null>(null);
  const baseUrlRef = useRef("http://127.0.0.1:38620");

  useEffect(() => {
    let cleanupWs: (() => void) | null = null;
    let active = true;

    const refreshRealDesktopBackdrop = async () => {
      // 在浏览器测试页里若已手工注入预览背景，则不覆盖测试背景
      if ((window as unknown as Record<string, unknown>).__LIUYU_TEST_BACKDROP__) {
        return;
      }
      try {
        const res = await fetch(`${baseUrlRef.current}/api/overlay/backdrop`);
        if (!res.ok) return;
        const data = (await res.json()) as { data_url?: string; is_light?: boolean };
        if (!active) return;
        if (data.data_url) setBackdropUrl(data.data_url);
        setBackdropIsLight(Boolean(data.is_light));
      } catch {
        // 采样失败时维持柔和暗透回退，不影响上屏
      }
    };

    const syncWindowVisibility = (phase: DictationPhase, showOverlay: boolean) => {
      if (hideTimerRef.current !== null) {
        window.clearTimeout(hideTimerRef.current);
        hideTimerRef.current = null;
      }
      if (showOverlay && phase !== "idle") {
        void refreshRealDesktopBackdrop().finally(() => {
          void safeInvoke("show_overlay");
        });
      } else {
        hideTimerRef.current = window.setTimeout(() => {
          void safeInvoke("hide_overlay");
        }, 240);
      }
    };

    // 暴露给自动化视觉测试挂钩，用于直接在多套模拟背景上实测物理折射
    (window as unknown as Record<string, unknown>).__setTestBackdrop = (
      dataUrl: string,
      isLight: boolean,
    ) => {
      (window as unknown as Record<string, unknown>).__LIUYU_TEST_BACKDROP__ = true;
      setBackdropUrl(dataUrl);
      setBackdropIsLight(isLight);
    };

    void resolveEngineBaseUrl().then((baseUrl) => {
      if (!active) return;
      baseUrlRef.current = baseUrl;
      cleanupWs = connectEngineWebSocket(baseUrl, (msg) => {
        const type = String(msg.type || "");
        if (type === "audio.levels") {
          setRms(Number(msg.rms || 0));
          if (Array.isArray(msg.bands)) {
            setBands(msg.bands.map((v) => Number(v || 0)));
          }
          return;
        }
        if (type === "dictation.state") {
          const nextPhase = (msg.phase as DictationPhase) || "idle";
          const show = msg.show_overlay !== false;
          setState({
            phase: nextPhase,
            label: String(msg.label || ""),
            detail: String(msg.detail || ""),
            previewText: String(msg.preview_text || ""),
            mode: String(msg.mode || ""),
            showOverlay: show,
            context: (msg.context as DictationContext | null) || null,
          });
          syncWindowVisibility(nextPhase, show);
        }
      });
    });

    return () => {
      active = false;
      if (hideTimerRef.current !== null) window.clearTimeout(hideTimerRef.current);
      cleanupWs?.();
    };
  }, []);

  return (
    <LiquidGlassOverlay
      state={state}
      rms={rms}
      bands={bands}
      backdropDataUrl={backdropUrl}
      backdropIsLight={backdropIsLight}
    />
  );
}

createRoot(document.getElementById("overlay-root")!).render(
  <StrictMode>
    <OverlayApp />
  </StrictMode>,
);
