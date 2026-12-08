// 灵动墨囊（Dynamic Ink Pill）组件：100% 实时物理二阶弹簧阻尼计算驱动的双层流体贝塞尔声波

import { useEffect, useRef } from "react";
import type { CSSProperties } from "react";
import type { OverlayState } from "../types";
import "./DynamicPillOverlay.css";

interface DynamicPillOverlayProps {
  state: OverlayState;
  rms: number;
  bands: number[];
  /** 内联模式：用于总览页直接展示与实时测试 */
  inlineTone?: "light" | "dark" | null;
}

const WAVE_W = 88;
const WAVE_H = 26;
const SAMPLE_POINTS = 28;

/** 根据 9 段实时音频频谱计算沿水平轴连续插值的局部声波能量 */
function sampleSpectrumAt(bands: number[], u: number): number {
  if (!bands.length) return 0;
  const scaled = u * (bands.length - 1);
  const i0 = Math.floor(scaled);
  const i1 = Math.min(bands.length - 1, i0 + 1);
  const frac = scaled - i0;
  return bands[i0] + (bands[i1] - bands[i0]) * frac;
}

export function DynamicPillOverlay({
  state,
  rms,
  bands,
  inlineTone = null,
}: DynamicPillOverlayProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const isInline = inlineTone !== null;

  const effectivePhase = isInline && state.phase === "idle" ? "recording" : state.phase;
  const visible = isInline || (state.showOverlay && state.phase !== "idle");
  const isRecording = effectivePhase === "recording";
  const isProcessing = effectivePhase === "transcribing" || effectivePhase === "polishing";

  // 实时物理模拟共享引用，避免高频音频推送重建动画循环
  const liveRef = useRef({
    rms: 0,
    bands: new Array<number>(9).fill(0),
    active: false,
  });
  liveRef.current.rms = isRecording ? rms : 0;
  liveRef.current.bands = isRecording && bands.length >= 9 ? bands : new Array<number>(9).fill(0);
  liveRef.current.active = isRecording && visible;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(WAVE_W * dpr);
    canvas.height = Math.round(WAVE_H * dpr);
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    // 每个频段独立的二阶弹簧阻尼状态（位移与速度）
    const springPos = new Float32Array(9);
    const springVel = new Float32Array(9);
    let smoothEnergy = 0;
    let phase = 0;
    let lastTs = performance.now();
    let rafId = 0;

    // 弹簧物理参数：清脆跟手、回落顺滑无生硬跳变
    const stiffness = 185;
    const damping = 17.5;

    const drawRibbon = (
      ampScale: number,
      freqMult: number,
      phaseShift: number,
      strokeColor: string,
      fillAlpha: number,
      lineWidth: number,
    ) => {
      const midY = WAVE_H * 0.5;
      const pts: Array<[number, number]> = [];

      for (let i = 0; i <= SAMPLE_POINTS; i++) {
        const u = i / SAMPLE_POINTS;
        const x = u * WAVE_W;
        // 汉宁窗包络，让声波左右两端自然零振幅贴合基线
        const env = Math.pow(Math.sin(Math.PI * u), 1.55);
        const spec = sampleSpectrumAt(Array.from(springPos), u);
        // 静默时留一丝极微弱呼吸基线，开口瞬间由实时频谱驱动大幅流畅起伏
        const activeAmp = (0.04 + spec * 0.92 + smoothEnergy * 0.25) * (WAVE_H * 0.44) * ampScale;
        const carrier =
          Math.sin(u * Math.PI * 2 * freqMult - phase + phaseShift) * 0.72 +
          Math.sin(u * Math.PI * 2 * (freqMult * 1.65) + phase * 1.25 - phaseShift) * 0.28;
        const y = midY + carrier * activeAmp * env;
        pts.push([x, y]);
      }

      ctx.beginPath();
      ctx.moveTo(pts[0][0], pts[0][1]);
      for (let i = 1; i < pts.length - 1; i++) {
        const cx = (pts[i][0] + pts[i + 1][0]) * 0.5;
        const cy = (pts[i][1] + pts[i + 1][1]) * 0.5;
        ctx.quadraticCurveTo(pts[i][0], pts[i][1], cx, cy);
      }
      const last = pts[pts.length - 1];
      ctx.lineTo(last[0], last[1]);

      if (fillAlpha > 0) {
        ctx.save();
        ctx.lineTo(WAVE_W, midY);
        ctx.lineTo(0, midY);
        ctx.closePath();
        const grad = ctx.createLinearGradient(0, 0, 0, WAVE_H);
        grad.addColorStop(0, `rgba(186, 230, 253, ${fillAlpha})`);
        grad.addColorStop(0.5, `rgba(255, 255, 255, ${fillAlpha * 0.35})`);
        grad.addColorStop(1, `rgba(186, 230, 253, ${fillAlpha})`);
        ctx.fillStyle = grad;
        ctx.fill();
        ctx.restore();
      }

      ctx.strokeStyle = strokeColor;
      ctx.lineWidth = lineWidth;
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      ctx.stroke();
    };

    const tick = (now: number) => {
      const dt = Math.min(0.05, Math.max(0.004, (now - lastTs) / 1000));
      lastTs = now;

      const { rms: targetRms, bands: targetBands, active } = liveRef.current;

      // 推进实时物理二阶弹簧积分
      smoothEnergy += (targetRms - smoothEnergy) * Math.min(1, dt * 14);
      for (let i = 0; i < 9; i++) {
        const target = active ? targetBands[i] : 0;
        const force = (target - springPos[i]) * stiffness - springVel[i] * damping;
        springVel[i] += force * dt;
        springPos[i] = Math.max(0, springPos[i] + springVel[i] * dt);
      }

      // 声音能量越大，声波行进速度越轻快
      phase += dt * (4.2 + smoothEnergy * 8.5);

      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, WAVE_W, WAVE_H);

      // 极淡雾蓝中心水平参考基线
      ctx.beginPath();
      ctx.moveTo(2, WAVE_H * 0.5);
      ctx.lineTo(WAVE_W - 2, WAVE_H * 0.5);
      ctx.strokeStyle = "rgba(186, 218, 255, 0.18)";
      ctx.lineWidth = 1;
      ctx.stroke();

      // 副谐波流体回声曲线（缓和天青蓝）
      drawRibbon(0.78, 1.85, 1.35, "rgba(124, 196, 250, 0.56)", 0.14, 1.2);
      // 主高频实时声波曲线（清润冰白蓝）
      drawRibbon(1.0, 2.35, 0, "rgba(241, 248, 255, 0.96)", 0, 1.75);

      ctx.restore();

      // 若录音已停止且弹簧已回落归零，则停止动画循环零耗电
      const residual = springPos.reduce((acc, v) => acc + v, 0) + smoothEnergy;
      if (active || residual > 0.015) {
        rafId = window.requestAnimationFrame(tick);
      } else {
        rafId = 0;
      }
    };

    if (liveRef.current.active) {
      rafId = window.requestAnimationFrame(tick);
    } else {
      tick(performance.now());
    }

    return () => {
      if (rafId) window.cancelAnimationFrame(rafId);
    };
  }, [isRecording, visible]);

  const labelText =
    state.label ||
    (effectivePhase === "recording"
      ? "正在聆听"
      : effectivePhase === "transcribing"
        ? "转写中"
        : effectivePhase === "polishing"
          ? "润色中"
          : effectivePhase === "done"
            ? "已上屏"
            : "待命中");

  const subText =
    state.previewText ||
    state.context?.profile_name ||
    (effectivePhase === "recording" ? "" : state.detail || "");

  const pillScale = isRecording ? 1 + Math.min(0.025, rms * 0.03) : 1;
  const stageClass =
    inlineTone === "light"
      ? "dp-stage dp-stage--inline-light"
      : inlineTone === "dark"
        ? "dp-stage dp-stage--inline-dark"
        : "dp-stage";

  return (
    <div className={stageClass}>
      <div
        className={`dp-pill ${visible ? "" : "dp-pill--hidden"}`}
        style={{ "--dp-scale": pillScale.toFixed(4) } as CSSProperties}
      >
        <div className="dp-indicator">
          {effectivePhase === "recording" && <span className="dp-rec-dot" />}
          {isProcessing && <span className="dp-spinner" />}
          {effectivePhase === "done" && <span className="dp-done-mark">✓</span>}
          {effectivePhase === "error" && <span className="dp-err-mark">!</span>}
        </div>

        {isRecording && <canvas ref={canvasRef} className="dp-wave-canvas" />}

        <div className="dp-text">
          <span className="dp-label">{labelText}</span>
          {subText && <span className="dp-sub">{subText}</span>}
        </div>

        {isProcessing && <div className="dp-progress-line" />}
      </div>
    </div>
  );
}
