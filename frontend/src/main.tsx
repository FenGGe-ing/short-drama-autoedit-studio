import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "./App";
import { GlassStyles } from "./components/liquid-glass";
import liquidGlassLicense from "./components/liquid-glass/LICENSE?url&no-inline";
import liquidGlassSource from "./components/liquid-glass/UPSTREAM.json?url&no-inline";
import uiSdkLicense from "../node_modules/@ui-sdk/core/LICENSE?url&no-inline";
import { isDesktopHost } from "./lib/bridge";
import "./styles/globals.css";

function markNativeHost() {
  document.documentElement.dataset.nativeHost = "true";
}

if (isDesktopHost()) markNativeHost();
else window.addEventListener("pywebviewready", markNativeHost, { once: true });

for (const [rel, href] of [
  ["license", liquidGlassLicense],
  ["license", uiSdkLicense],
  ["describedby", liquidGlassSource],
]) {
  const link = document.createElement("link");
  link.rel = rel;
  link.href = href;
  document.head.append(link);
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <GlassStyles />
    <App />
  </StrictMode>
);
