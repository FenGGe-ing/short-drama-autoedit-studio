import path from "node:path";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import { liquidGlassTheme } from "./vite.liquid-glass-theme";
import { uiReceipt } from "./vite.ui-receipt";

export default defineConfig({
  base: "./",
  plugins: [
    liquidGlassTheme(path.resolve(__dirname, "src/components/liquid-glass/glass-layer.tsx")),
    react(),
    tailwindcss(),
    uiReceipt(__dirname),
  ],
  resolve: {
    alias: {
      "@": path.resolve(__dirname, "./src"),
    },
  },
  build: {
    outDir: "../ui_dist",
    emptyOutDir: true,
    sourcemap: false,
    target: "es2022",
    rollupOptions: {
      output: {
        assetFileNames(asset) {
          // An extensionless LICENSE otherwise gets a trailing dot, which Windows strips.
          return asset.names.includes("LICENSE") ? "assets/license-[hash].txt" : "assets/[name]-[hash][extname]";
        },
        manualChunks(id) {
          const file = id.replaceAll("\\", "/");
          if (file.includes("/src/components/liquid-glass/") || file.includes("/node_modules/@ui-sdk/")) return "liquid-glass";
          if (/\/node_modules\/(react|react-dom|scheduler)\//.test(file)) return "react-runtime";
          if (/\/node_modules\/(motion|framer-motion|motion-dom|motion-utils)\//.test(file)) return "motion";
          if (file.includes("/node_modules/@radix-ui/")) return "radix";
          if (file.includes("/node_modules/lucide-react/")) return "icons";
        },
      },
    },
  },
});
