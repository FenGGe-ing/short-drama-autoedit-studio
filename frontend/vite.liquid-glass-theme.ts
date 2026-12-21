import { createHash } from "node:crypto";
import path from "node:path";
import { normalizePath, type Plugin } from "vite";

const originalSha256 = "9d89d976522845d026efc7a69e82fda27c442901b6fdd7acd0101363447c0f42";
const popupSha256 = "1db04df9b4b2496684cdf486b44541f04ecc0d7ef4f736709ddff2642d692e14";
const engineRead = "    const engine = disabled ? null : getGlassEngine()";
// These surfaces are already excluded from page snapshots. Keep their children
// on the kit's CSS path too, outside the shared WebGL button-neighbour pass.
const isolatedEngine = '    const engine = disabled || host?.closest("[data-glass-skip]") ? null : getGlassEngine()';
// Select menus have their own canvas and morph. Give only the open card full coverage.
const popupCard = "const CARD = { tint: 0.6, darkTint: 0.6, dark: [0, 0, 0]";
const opaqueCard = "const CARD = { tint: 1, darkTint: 1, dark: [0.13, 0.15, 0.19]";
const sampleState = "    let sampled = false";
const lensRead = "      lens: (refresh) => {";
const themeRefresh = [
  lensRead,
  "        const theme = document.documentElement.dataset.theme",
  "        if (theme !== sampledTheme) {",
  "          sampledTheme = theme",
  "          sampled = false",
  "          page.stale = true",
  "          refresh = true",
  "        }",
].join("\n");

export function liquidGlassTheme(file: string): Plugin {
  const layerId = normalizePath(file);
  const popupId = normalizePath(path.join(path.dirname(file), "glass-popup.tsx"));
  return {
    name: "autoedit-liquid-glass-theme",
    enforce: "pre",
    transform(source, id) {
      if (id === popupId) {
        if (createHash("sha256").update(source).digest("hex") !== popupSha256 || source.split(popupCard).length !== 2) {
          this.error("Liquid Glass 下拉层适配与源码不匹配，请核对 UPSTREAM.json。");
        }
        return { code: source.replace(popupCard, opaqueCard), map: null, meta: { autoeditLiquidGlassPopup: true } };
      }
      if (id !== layerId) return null;
      if (createHash("sha256").update(source).digest("hex") !== originalSha256) {
        this.error("Liquid Glass GlassLayer 源码 SHA-256 与主题适配不匹配，请核对 UPSTREAM.json。");
      }
      for (const anchor of [engineRead, sampleState, lensRead]) {
        if (source.split(anchor).length !== 2) {
          this.error("Liquid Glass 主题适配缺少唯一的源码位置 " + anchor.trim());
        }
      }
      const code = source
        .replace(engineRead, isolatedEngine)
        .replace(sampleState, sampleState + "\n    let sampledTheme = document.documentElement.dataset.theme")
        .replace(lensRead, themeRefresh);
      return { code, map: null, meta: { autoeditLiquidGlassTheme: true } };
    },
    generateBundle() {
      if (this.getModuleInfo(popupId)?.meta.autoeditLiquidGlassPopup !== true) {
        this.error("Liquid Glass 下拉层适配未进入生产构建。");
      }
      if (this.getModuleInfo(layerId)?.meta.autoeditLiquidGlassTheme !== true) {
        this.error("Liquid Glass 主题适配未进入生产构建，请核对 GlassLayer 的导入路径。");
      }
    },
  };
}
