import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
export default defineConfig({
  plugins: [react()],
  build: {
    outDir: "../src/mahjong/web/static",
    emptyOutDir: true,
    rollupOptions: {
      output: {
        // Keep the scene graph and geometry separate from the WebGL renderer.
        manualChunks(id) {
          if (id.endsWith("/three/build/three.core.js")) return "three-core";
        },
      },
    },
  },
  server: {
    proxy: { "/api": { target: "http://127.0.0.1:8765", changeOrigin: true } },
  },
});
