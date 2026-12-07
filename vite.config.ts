// Vite 多入口配置：同时构建主设置窗口与透明液态玻璃悬浮条窗口
import { resolve } from "node:path";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const host = process.env.TAURI_DEV_HOST;

export default defineConfig({
  plugins: [react()],
  clearScreen: false,
  server: {
    port: 14320,
    strictPort: true,
    host: host || "127.0.0.1",
    hmr: host
      ? {
          protocol: "ws",
          host,
          port: 14321,
        }
      : undefined,
    watch: {
      ignored: ["**/src-tauri/**", "**/backend/**"],
    },
  },
  build: {
    target: ["es2022", "chrome120", "safari16"],
    rollupOptions: {
      input: {
        main: resolve(__dirname, "index.html"),
        overlay: resolve(__dirname, "overlay.html"),
      },
    },
  },
});
