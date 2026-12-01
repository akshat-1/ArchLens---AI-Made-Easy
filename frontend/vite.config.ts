import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Built assets ship inside the Python wheel (src/archlens/web_dist).
export default defineConfig({
  plugins: [react()],
  base: "/",
  build: {
    outDir: "../src/archlens/web_dist",
    emptyOutDir: true,
    chunkSizeWarningLimit: 2000,
  },
  server: {
    proxy: { "/api": "http://127.0.0.1:8765" },
  },
});
