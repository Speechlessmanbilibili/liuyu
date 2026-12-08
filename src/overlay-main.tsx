// 独立透明置顶灵动墨囊悬浮窗入口：订阅本地语音引擎实时频谱与状态，零静态假图

import { StrictMode, useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { connectEngineWebSocket, resolveEngineBaseUrl, safeInvoke } from "./api/engine";
import { DynamicPillOverlay } from "./components/DynamicPillOverlay";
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
  const [bands, setBands] = useState<number[]>(new Array<number>(9).fill(0));
  const hideTimerRef = useRef<number | null>(null);

  useEffect(() => {
    let cleanupWs: (() => void) | null = null;
    let active = true;

    const syncWindowVisibility = (phase: DictationPhase, showOverlay: boolean) => {
      if (hideTimerRef.current !== null) {
        window.clearTimeout(hideTimerRef.current);
        hideTimerRef.current = null;
      }
      if (showOverlay && phase !== "idle") {
        void safeInvoke("show_overlay");
      } else {
        hideTimerRef.current = window.setTimeout(() => {
          void safeInvoke("hide_overlay");
        }, 220);
      }
    };

    void resolveEngineBaseUrl().then((baseUrl) => {
      if (!active) return;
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

  return <DynamicPillOverlay state={state} rms={rms} bands={bands} />;
}

createRoot(document.getElementById("overlay-root")!).render(
  <StrictMode>
    <OverlayApp />
  </StrictMode>,
);
