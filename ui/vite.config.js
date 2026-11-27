import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// base "./" keeps every URL relative, so the build works from any folder,
// from GitHub Pages under /Tabdiff/, and as a single inlined file.
export default defineConfig({
  base: "./",
  plugins: [react()],
  build: { outDir: "dist", assetsInlineLimit: 0, chunkSizeWarningLimit: 1500 },
  // classic (iife) worker: module workers are refused when the page is opened as a local file
  worker: { format: "iife" },
});
