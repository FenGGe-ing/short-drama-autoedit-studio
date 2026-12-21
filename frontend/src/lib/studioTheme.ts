import type { ThemeMode } from "./types";

function isPaletteProperty(property: string) {
  return property === "color" || property.endsWith("-color") || property.startsWith("background") ||
    property === "box-shadow" || property === "text-shadow" || property === "fill" || property === "stroke";
}

export function applyStudioTheme(mode: ThemeMode) {
  const root = document.documentElement;
  const body = document.body;
  const dark = mode === "dark";
  if (root.dataset.theme === mode && body.dataset.theme === mode && root.classList.contains("dark") === dark) {
    return;
  }

  root.classList.toggle("dark", dark);
  root.dataset.theme = mode;
  body.dataset.theme = mode;

  // The glass engine samples computed styles once when the palette changes. Resolve the
  // color transitions in this commit, while leaving springs and geometric transitions running.
  for (const animation of document.getAnimations()) {
    if (animation instanceof CSSTransition && animation.playbackRate > 0 &&
        isPaletteProperty(animation.transitionProperty)) {
      animation.finish();
    }
  }
}
