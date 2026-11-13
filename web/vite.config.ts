import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// `npm run dev` proxies /api to the backend (scripts/viz_app.py, default port 8050).
const backend = process.env.VIZ_BACKEND ?? "http://127.0.0.1:8050";

export default defineConfig({
  plugins: [react()],
  server: { port: 5173, proxy: { "/api": backend } },
  build: { outDir: "dist", chunkSizeWarningLimit: 1500 },
});
