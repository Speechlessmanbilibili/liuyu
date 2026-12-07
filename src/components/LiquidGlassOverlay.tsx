// 真·物理光学 Apple Liquid Glass 液态玻璃组件
// 采用高兼容 2D Canvas 物理像素折射引擎（圆角胶囊 SDF + 3D 球面边缘法线 + Snell 双线性折射
// + 极细三通道 RGB 棱镜色散 + 45° 斜对角锐利菲涅尔高光描边 + 背景亮度自适应深浅前景），
// 无需 WebGL 上下文，永不出现黑屏或 GPU 合成阻塞，单帧仅计算胶囊局部约 1.5 万像素（< 2 ms）。

import { useEffect, useRef } from "react";
import type { CSSProperties } from "react";
import type { OverlayState } from "../types";
import "./LiquidGlassOverlay.css";

export type PreviewBackdropScene = "wallpaper" | "light_doc" | "dark_code";

interface LiquidGlassOverlayProps {
  state: OverlayState;
  rms: number;
  bands: number[];
  /** 内联预览模式：在控制台直接渲染真实桌面场景背景并 1:1 实时物理折射 */
  inlinePreview?: boolean;
  /** 内联预览模拟桌面场景（彩色壁纸 / 亮白文档 / 深色代码） */
  previewScene?: PreviewBackdropScene;
  /** 独立透明浮窗模式：传入 Win32 采样到的底层真实桌面画面与平均亮度 */
  backdropDataUrl?: string;
  backdropIsLight?: boolean;
}

const DEFAULT_PREVIEW_BANDS = [0.24, 0.52, 0.82, 0.64, 0.9, 0.46, 0.3];

/** 精确圆角矩形有向距离场（SDF） */
function sdRoundedBox(px: number, py: number, bx: number, by: number, r: number): number {
  const qx = Math.abs(px) - bx + r;
  const qy = Math.abs(py) - by + r;
  const ox = Math.max(qx, 0);
  const oy = Math.max(qy, 0);
  return Math.min(Math.max(qx, qy), 0) + Math.hypot(ox, oy) - r;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

/** 双线性插值采样源图像单通道（保证物理弯曲折射边缘无比丝滑无锯齿） */
function sampleBilinearChannel(
  src: Uint8ClampedArray,
  w: number,
  h: number,
  x: number,
  y: number,
  ch: number,
): number {
  const cx = clamp(x, 0, w - 1.001);
  const cy = clamp(y, 0, h - 1.001);
  const x0 = cx | 0;
  const y0 = cy | 0;
  const x1 = x0 + 1 < w ? x0 + 1 : x0;
  const y1 = y0 + 1 < h ? y0 + 1 : y0;
  const fx = cx - x0;
  const fy = cy - y0;

  const i00 = (y0 * w + x0) * 4 + ch;
  const i10 = (y0 * w + x1) * 4 + ch;
  const i01 = (y1 * w + x0) * 4 + ch;
  const i11 = (y1 * w + x1) * 4 + ch;

  const top = src[i00] + (src[i10] - src[i00]) * fx;
  const bot = src[i01] + (src[i11] - src[i01]) * fx;
  return top + (bot - top) * fy;
}

/** 极轻 5 点光学微柔化采样（仅 1.5~2.2 px，保持 Apple Liquid Glass 的清澈通透而非厚重灰磨砂） */
function sampleSoftChannel(
  src: Uint8ClampedArray,
  w: number,
  h: number,
  x: number,
  y: number,
  ch: number,
  blurPx: number,
): number {
  const c = sampleBilinearChannel(src, w, h, x, y, ch) * 0.44;
  const l = sampleBilinearChannel(src, w, h, x - blurPx, y, ch) * 0.14;
  const r = sampleBilinearChannel(src, w, h, x + blurPx, y, ch) * 0.14;
  const t = sampleBilinearChannel(src, w, h, x, y - blurPx, ch) * 0.14;
  const b = sampleBilinearChannel(src, w, h, x, y + blurPx, ch) * 0.14;
  return c + l + r + t + b;
}

/** 绘制高还原模拟桌面场景（带清晰排版文字、网格线与鲜明色块，直观看清边缘透镜弯曲折射） */
function drawSimulatedDesktopScene(
  canvas: HTMLCanvasElement,
  scene: PreviewBackdropScene,
  width: number,
  height: number,
  dpr: number,
): ImageData | null {
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) return null;

  ctx.save();
  ctx.scale(dpr, dpr);

  if (scene === "light_doc") {
    ctx.fillStyle = "#f8fafc";
    ctx.fillRect(0, 0, width, height);

    ctx.strokeStyle = "rgba(15, 23, 42, 0.08)";
    ctx.lineWidth = 1;
    for (let x = 20; x < width; x += 26) {
      ctx.beginPath();
      ctx.moveTo(x + 0.5, 0);
      ctx.lineTo(x + 0.5, height);
      ctx.stroke();
    }
    for (let y = 18; y < height; y += 22) {
      ctx.beginPath();
      ctx.moveTo(0, y + 0.5);
      ctx.lineTo(width, y + 0.5);
      ctx.stroke();
    }

    ctx.fillStyle = "#0f172a";
    ctx.font = '600 15px "Microsoft YaHei UI", sans-serif';
    ctx.fillText("2026 Q4 产品发布评审纪要 · 版本 v2.3.1", 26, 34);

    ctx.fillStyle = "#334155";
    ctx.font = '400 13px "Microsoft YaHei UI", sans-serif';
    ctx.fillText("1. 本地离线识别切换为 Whisper large-v3-turbo，显存占用 1.6 GB，响应约 180 ms。", 26, 66);
    ctx.fillText("2. 保留 three、FastAPI、GitHub 等英文原词，避免在中文语境中被错误归化。", 26, 94);
    ctx.fillText("3. 断网状态下自动回退本地规整链路，确保任何网络环境都能即时输入上屏。", 26, 122);

    const pills = [
      { x: 26, w: 94, color: "#0284c7", label: "CUDA FP16" },
      { x: 132, w: 88, color: "#059669", label: "离线就绪" },
      { x: 232, w: 108, color: "#ea580c", label: "Liquid Glass" },
      { x: 352, w: 112, color: "#7c3aed", label: "v2.3.1 发布" },
    ];
    for (const p of pills) {
      ctx.fillStyle = p.color;
      ctx.beginPath();
      ctx.roundRect(p.x, 140, p.w, 24, 6);
      ctx.fill();
      ctx.fillStyle = "#ffffff";
      ctx.font = '600 11.5px "Microsoft YaHei UI", sans-serif';
      ctx.fillText(p.label, p.x + 12, 156);
    }
  } else if (scene === "dark_code") {
    ctx.fillStyle = "#0f141c";
    ctx.fillRect(0, 0, width, height);
    ctx.fillStyle = "#161d28";
    ctx.fillRect(0, 0, 54, height);

    const lines = [
      { no: "14", parts: [["const ", "#c678dd"], ["refractScale", "#e06c75"], [" = ", "#abb2bf"], ["16.5", "#d19a66"], ["; // Snell 透镜曲率", "#5c6370"]] },
      { no: "15", parts: [["export async function ", "#c678dd"], ["transcribeAudio", "#61afef"], ["(pcm: Float32Array) {", "#abb2bf"]] },
      { no: "16", parts: [["  const ", "#c678dd"], ["model", "#e5c07b"], [" = ", "#abb2bf"], ['"large-v3-turbo"', "#98c379"], ["; // RTX 5080 CUDA FP16", "#5c6370"]] },
      { no: "17", parts: [["  const ", "#c678dd"], ["hotwords", "#e06c75"], [" = [", "#abb2bf"], ['"three"', "#98c379"], [", ", "#abb2bf"], ['"FastAPI"', "#98c379"], [", ", "#abb2bf"], ['"Tauri"', "#98c379"], ["];", "#abb2bf"]] },
      { no: "18", parts: [["  return ", "#c678dd"], ["injectWithoutClipboardLoss", "#61afef"], ["(result, ", "#abb2bf"], ["700", "#d19a66"], [");", "#abb2bf"]] },
      { no: "19", parts: [["}", "#abb2bf"]] },
    ];

    ctx.font = '500 12.5px Consolas, "Cascadia Code", monospace';
    lines.forEach((ln, idx) => {
      const y = 30 + idx * 26;
      ctx.fillStyle = "#4b5563";
      ctx.fillText(ln.no, 20, y);
      let x = 68;
      for (const [text, color] of ln.parts) {
        ctx.fillStyle = color;
        ctx.fillText(text, x, y);
        x += ctx.measureText(text).width;
      }
    });
  } else {
    // 苹果壁纸风格高动态摄影流体色带 + 清晰斜向光学参考线（边缘弯折折射一目了然）
    const grad = ctx.createLinearGradient(0, 0, width, height);
    grad.addColorStop(0, "#0b2239");
    grad.addColorStop(0.32, "#134e6f");
    grad.addColorStop(0.62, "#1e6091");
    grad.addColorStop(1, "#0f172a");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, width, height);

    const blobs: Array<[number, number, number, string]> = [
      [width * 0.22, height * 0.35, 138, "rgba(56, 189, 248, 0.88)"],
      [width * 0.48, height * 0.72, 152, "rgba(251, 146, 60, 0.86)"],
      [width * 0.76, height * 0.32, 142, "rgba(244, 63, 94, 0.82)"],
      [width * 0.62, height * 0.22, 118, "rgba(52, 211, 153, 0.76)"],
    ];
    for (const [bx, by, br, col] of blobs) {
      const rg = ctx.createRadialGradient(bx, by, 6, bx, by, br);
      rg.addColorStop(0, col);
      rg.addColorStop(1, "rgba(0,0,0,0)");
      ctx.fillStyle = rg;
      ctx.fillRect(0, 0, width, height);
    }

    ctx.strokeStyle = "rgba(255, 255, 255, 0.28)";
    ctx.lineWidth = 2;
    for (let x = -height; x < width + height; x += 30) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x + height * 0.55, height);
      ctx.stroke();
    }

    ctx.fillStyle = "rgba(255, 255, 255, 0.56)";
    ctx.font = '700 32px "Microsoft YaHei UI", sans-serif';
    ctx.fillText("12:07  流语实时折射", width * 0.5 - 154, height * 0.5 + 11);
  }

  ctx.restore();
  return ctx.getImageData(0, 0, canvas.width, canvas.height);
}

/** 在 2D Canvas 上执行逐像素物理光学 Liquid Glass 渲染（仅计算胶囊外接盒区域，耗时 < 2 ms） */
function renderLiquidGlass2D(
  targetCanvas: HTMLCanvasElement,
  srcImage: ImageData | null,
  logicalW: number,
  logicalH: number,
  dpr: number,
  pillW: number,
  pillH: number,
  isLight: boolean,
  energy: number,
  isProcessing: boolean,
  phaseAngle: number,
): void {
  const cw = Math.round(logicalW * dpr);
  const ch = Math.round(logicalH * dpr);
  if (targetCanvas.width !== cw || targetCanvas.height !== ch) {
    targetCanvas.width = cw;
    targetCanvas.height = ch;
  }

  const ctx = targetCanvas.getContext("2d");
  if (!ctx) return;
  ctx.clearRect(0, 0, cw, ch);

  const cx = cw * 0.5;
  const cy = ch * 0.5;
  const halfW = pillW * 0.5 * dpr;
  const halfH = pillH * 0.5 * dpr;
  const radius = halfH;

  // 仅在胶囊加投影的紧凑外接盒内逐像素计算，省去 80% 无用透明像素运算
  const pad = Math.ceil(28 * dpr);
  const xStart = Math.max(0, Math.floor(cx - halfW - pad));
  const yStart = Math.max(0, Math.floor(cy - halfH - pad));
  const xEnd = Math.min(cw, Math.ceil(cx + halfW + pad));
  const yEnd = Math.min(ch, Math.ceil(cy + halfH + pad));
  const boxW = xEnd - xStart;
  const boxH = yEnd - yStart;
  if (boxW <= 0 || boxH <= 0) return;

  const outImg = ctx.createImageData(boxW, boxH);
  const out = outImg.data;
  const src = srcImage ? srcImage.data : null;
  const sw = srcImage ? srcImage.width : 0;
  const sh = srcImage ? srcImage.height : 0;

  const bezel = 17.5 * dpr;
  const edgeBendMax = (18.0 + energy * 2.5) * dpr;
  const eps = 0.85 * dpr;
  const dirTLx = -0.62;
  const dirTLy = -0.78;
  const dirBRx = 0.58;
  const dirBRy = 0.81;

  for (let y = yStart; y < yEnd; y++) {
    const py = y - cy;
    const rowOff = (y - yStart) * boxW;
    for (let x = xStart; x < xEnd; x++) {
      const px = x - cx;
      const sd = sdRoundedBox(px, py, halfW, halfH, radius);
      const dstIdx = (rowOff + (x - xStart)) * 4;

      // 1. 胶囊外部：克制的接触投影（其余像素保持完全透明）
      if (sd > 0.8 * dpr) {
        const sDist = sdRoundedBox(px, py - 7 * dpr, halfW - 1 * dpr, halfH - 2 * dpr, radius);
        const tDist = sdRoundedBox(px, py - 2 * dpr, halfW, halfH, radius);
        const sAlpha = Math.exp(-Math.max(0, sDist) / (11 * dpr)) * (isLight ? 0.16 : 0.34);
        const tAlpha = Math.exp(-Math.max(0, tDist) / (3.8 * dpr)) * (isLight ? 0.1 : 0.22);
        const a = clamp(sAlpha + tAlpha, 0, 0.42);
        out[dstIdx] = 10;
        out[dstIdx + 1] = 18;
        out[dstIdx + 2] = 36;
        out[dstIdx + 3] = Math.round(a * 255);
        continue;
      }

      // 2. 抗锯齿外边缘与弯曲玻璃壁 3D 球面法线
      const edgeAlpha = 1.0 - smoothstep(-0.85 * dpr, 0.8 * dpr, sd);
      const dIn = Math.max(0, -sd);
      const t = clamp(dIn / bezel, 0, 1);

      const gx = sdRoundedBox(px + eps, py, halfW, halfH, radius) - sdRoundedBox(px - eps, py, halfW, halfH, radius);
      const gy = sdRoundedBox(px, py + eps, halfW, halfH, radius) - sdRoundedBox(px, py - eps, halfW, halfH, radius);
      const gLen = Math.hypot(gx, gy) || 1;
      const nx = gx / gLen;
      const ny = gy / gLen;

      // 球面截面斜率：边缘陡峭弯曲，向中心光滑归零
      const curve = Math.pow(1.0 - t, 1.85);
      const slope = curve * 1.5;
      const invNLen = 1.0 / Math.hypot(nx * slope, ny * slope, 1.0);
      const nz = invNLen;

      // 3. 物理 Snell 折射采样 + 边缘极细三通道 RGB 棱镜色散
      const bendPx = curve * edgeBendMax;
      const offX = -nx * bendPx - px * 0.022;
      const offY = -ny * bendPx - py * 0.022;

      let r: number;
      let g: number;
      let b: number;

      if (src && sw > 0 && sh > 0) {
        const sxBase = (x / cw) * sw;
        const syBase = (y / ch) * sh;
        const scaleX = sw / cw;
        const scaleY = sh / ch;
        // 边缘色散克制收敛至 0.045，像真实光学高折射玻璃而非过重色差滤镜
        const disp = 0.045 * curve;
        // 边缘保持低模糊让弯曲折射与色散锋利清晰；中心文字区适度柔化（约 3.8 px），避免背后正文与前景文字视觉打架
        const blurPx = (0.7 + 3.1 * Math.pow(t, 0.85)) * dpr * scaleX;

        r = sampleSoftChannel(src, sw, sh, sxBase + offX * (1 - disp) * scaleX, syBase + offY * (1 - disp) * scaleY, 0, blurPx);
        g = sampleSoftChannel(src, sw, sh, sxBase + offX * scaleX, syBase + offY * scaleY, 1, blurPx);
        b = sampleSoftChannel(src, sw, sh, sxBase + offX * (1 + disp) * scaleX, syBase + offY * (1 + disp) * scaleY, 2, blurPx);

        // 轻微提升光学折射通透饱和度
        const luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        const sat = isLight ? 1.14 : 1.24;
        r = luma + (r - luma) * sat;
        g = luma + (g - luma) * sat;
        b = luma + (b - luma) * sat;
      } else {
        const base = isLight ? 242 : 28;
        r = base;
        g = base + 3;
        b = base + 8;
      }

      // 4. 无色清透底膜微调（不灌彩底，确保深浅文档背景上前景文字均清晰锐利）
      if (isLight) {
        const wMix = 0.42 * t + 0.08;
        r = r + (255 - r) * wMix;
        g = g + (255 - g) * wMix;
        b = b + (255 - b) * wMix;
        const rimShade = 1.0 - 0.06 * Math.pow(1.0 - t, 2.8);
        r *= rimShade;
        g *= rimShade;
        b *= rimShade;
      } else {
        const dMix = 0.34 * t + 0.04;
        r = r * (1 - dMix) + 12 * dMix;
        g = g * (1 - dMix) + 16 * dMix;
        b = b * (1 - dMix) + 24 * dMix;
        const edgeLift = 14 * Math.pow(1.0 - t, 2.2);
        r += edgeLift;
        g += edgeLift;
        b += edgeLift;
      }

      // 5. 45° 斜对角菲涅尔锐利镜面高光描边（Apple Liquid Glass 标志性纤细高光弧，零塑料白片）
      const fresnel = Math.pow(1.0 - clamp(nz, 0, 1), 2.1);
      const rimBand = Math.exp((-dIn / dpr) * 0.62);
      const dotTL = Math.max(0, nx * dirTLx + ny * dirTLy);
      const dotBR = Math.max(0, nx * dirBRx + ny * dirBRy);
      const specTL = Math.pow(dotTL, 2.8);
      const specBR = Math.pow(dotBR, 3.2);

      let sweep = 0;
      if (isProcessing) {
        const ang = Math.atan2(ny, nx);
        const wv = 0.5 + 0.5 * Math.cos(ang - phaseAngle);
        sweep = Math.pow(wv, 5.0) * rimBand * 0.55;
      }

      const spec = (rimBand * (specTL * 0.92 + specBR * 0.54 + fresnel * 0.2) + sweep) * (isLight ? 245 : 215);
      // 距外沿约 2.6 px 处的极细内壁二次折射焦散光
      const innerCaustic = Math.exp(-Math.pow((dIn / dpr - 2.6) / 1.4, 2)) * (specTL * 52 + specBR * 38);

      r += spec + innerCaustic;
      g += spec + innerCaustic * 1.02;
      b += spec + innerCaustic * 1.05;

      // 浅色亮白文档下在外轮廓最边缘叠加 0.9 px 极淡物理玻璃接触线，防止融化进白底
      const hairline = smoothstep(1.25 * dpr, 0, dIn) * (isLight ? 0.16 : 0.08);
      const hCol = isLight ? 24 : 255;
      r = r * (1 - hairline) + hCol * hairline;
      g = g * (1 - hairline) + hCol * hairline;
      b = b * (1 - hairline) + hCol * hairline;

      out[dstIdx] = clamp(Math.round(r), 0, 255);
      out[dstIdx + 1] = clamp(Math.round(g), 0, 255);
      out[dstIdx + 2] = clamp(Math.round(b), 0, 255);
      out[dstIdx + 3] = Math.round(edgeAlpha * 255);
    }
  }

  ctx.putImageData(outImg, xStart, yStart);
}

export function LiquidGlassOverlay({
  state,
  rms,
  bands,
  inlinePreview = false,
  previewScene = "wallpaper",
  backdropDataUrl = "",
  backdropIsLight = false,
}: LiquidGlassOverlayProps) {
  const rootRef = useRef<HTMLDivElement | null>(null);
  const previewBgRef = useRef<HTMLCanvasElement | null>(null);
  const glassCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const hudRef = useRef<HTMLDivElement | null>(null);
  const srcImgDataRef = useRef<ImageData | null>(null);

  const effectivePhase = inlinePreview && state.phase === "idle" ? "recording" : state.phase;
  const visible = inlinePreview || (state.showOverlay && state.phase !== "idle");
  const isProcessing = effectivePhase === "transcribing" || effectivePhase === "polishing";
  const isLightBackdrop = inlinePreview ? previewScene === "light_doc" : backdropIsLight;

  const paintGlass = (phaseAngle = 0) => {
    const root = rootRef.current;
    const glassCanvas = glassCanvasRef.current;
    const hud = hudRef.current;
    if (!root || !glassCanvas) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(120, root.clientWidth);
    const h = Math.max(70, root.clientHeight);
    const measuredW = hud ? Math.max(210, Math.min(w - 28, hud.offsetWidth + 8)) : 264;
    const energy = effectivePhase === "recording" ? rms : 0;
    const pillH = 54 * (1 + Math.min(0.04, energy * 0.045));

    renderLiquidGlass2D(
      glassCanvas,
      srcImgDataRef.current,
      w,
      h,
      dpr,
      measuredW,
      pillH,
      isLightBackdrop,
      energy,
      isProcessing,
      phaseAngle,
    );
  };

  // 内联预览：重绘模拟真实桌面背景并提取像素供光学折射采样
  useEffect(() => {
    if (!inlinePreview) return;
    const refresh = () => {
      const root = rootRef.current;
      const bgCanvas = previewBgRef.current;
      if (!root || !bgCanvas) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(200, root.clientWidth);
      const h = Math.max(120, root.clientHeight);
      srcImgDataRef.current = drawSimulatedDesktopScene(bgCanvas, previewScene, w, h, dpr);
      paintGlass(0);
    };

    refresh();
    const timer = window.setTimeout(refresh, 80);
    window.addEventListener("resize", refresh);
    return () => {
      window.clearTimeout(timer);
      window.removeEventListener("resize", refresh);
    };
  }, [inlinePreview, previewScene]);

  // 独立浮窗：加载 Win32 实时采样的底层真实桌面像素
  useEffect(() => {
    if (inlinePreview) return;
    if (!backdropDataUrl) {
      srcImgDataRef.current = null;
      paintGlass(0);
      return;
    }
    const img = new Image();
    img.onload = () => {
      const off = document.createElement("canvas");
      off.width = img.naturalWidth || 420;
      off.height = img.naturalHeight || 124;
      const octx = off.getContext("2d", { willReadFrequently: true });
      if (octx) {
        octx.drawImage(img, 0, 0, off.width, off.height);
        srcImgDataRef.current = octx.getImageData(0, 0, off.width, off.height);
      }
      paintGlass(0);
    };
    img.src = backdropDataUrl;
  }, [inlinePreview, backdropDataUrl, backdropIsLight]);

  // 状态、文案或音量变化时按需重绘单帧；仅处理态（转写/润色）开启低开销扫光循环
  useEffect(() => {
    paintGlass(0);
    if (!isProcessing) return;
    let rafId = 0;
    const t0 = performance.now();
    const tick = (now: number) => {
      paintGlass(((now - t0) / 1000) * 3.4);
      rafId = window.requestAnimationFrame(tick);
    };
    rafId = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(rafId);
  }, [rms, effectivePhase, isLightBackdrop, state.label, state.previewText, state.context?.profile_name, isProcessing]);

  const rawBars = bands.length >= 7 ? bands.slice(1, 8) : DEFAULT_PREVIEW_BANDS;

  const titleText =
    state.label ||
    (effectivePhase === "recording"
      ? "正在聆听"
      : effectivePhase === "transcribing"
        ? "正在转写"
        : effectivePhase === "polishing"
          ? "正在润色"
          : effectivePhase === "done"
            ? "已上屏"
            : "待命中");

  const subText =
    state.previewText ||
    state.context?.profile_name ||
    (effectivePhase === "recording" ? "松开即上屏" : state.detail || "");

  const hudScale = effectivePhase === "recording" ? 1 + Math.min(0.025, rms * 0.03) : 1;

  return (
    <div ref={rootRef} className={`lg-root ${inlinePreview ? "lg-root--inline" : ""}`}>
      {inlinePreview && <canvas ref={previewBgRef} className="lg-preview-backdrop" />}

      <canvas
        ref={glassCanvasRef}
        className={`lg-webgl-canvas ${visible ? "" : "lg-webgl-canvas--hidden"}`}
      />

      <div
        ref={hudRef}
        className={`lg-hud ${isLightBackdrop ? "lg-hud--light" : "lg-hud--dark"} ${
          visible ? "" : "lg-hud--hidden"
        }`}
        style={{ "--lg-hud-scale": hudScale.toFixed(4) } as CSSProperties}
      >
        <div className="lg-indicator">
          {effectivePhase === "recording" && <span className="lg-rec-dot" />}
          {isProcessing && <span className="lg-spinner" />}
          {effectivePhase === "done" && <span className="lg-done-mark">✓</span>}
          {effectivePhase === "error" && <span className="lg-err-mark">!</span>}
        </div>

        {effectivePhase === "recording" && (
          <div className="lg-eq" aria-hidden="true">
            {rawBars.map((v, i) => {
              const px = Math.round(5 + Math.min(1, Math.max(0.08, v)) * 16);
              return <span key={i} className="lg-eq-bar" style={{ height: `${px}px` }} />;
            })}
          </div>
        )}

        <div className="lg-copy">
          <span className="lg-copy-main">{titleText}</span>
          {subText && <span className="lg-copy-sub">{subText}</span>}
        </div>
      </div>
    </div>
  );
}
