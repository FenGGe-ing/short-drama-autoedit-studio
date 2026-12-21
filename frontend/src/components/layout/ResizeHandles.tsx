import type React from "react";
import { bridge } from "@/lib/bridge";
import { useAppStore } from "@/store/appStore";
import type { ResizeEdge } from "@/lib/types";

const HANDLES: Array<{ edge: ResizeEdge; className: string }> = [
  { edge: "n", className: "top-0 inset-x-[var(--shell-radius)] h-[5px] cursor-ns-resize" },
  { edge: "s", className: "bottom-0 inset-x-[var(--shell-radius)] h-[6px] cursor-ns-resize" },
  { edge: "w", className: "left-0 inset-y-[var(--shell-radius)] w-[6px] cursor-ew-resize" },
  { edge: "e", className: "right-0 inset-y-[var(--shell-radius)] w-[6px] cursor-ew-resize" },
  { edge: "nw", className: "top-0 left-0 size-[var(--corner-hit-size)] cursor-nwse-resize" },
  { edge: "ne", className: "top-0 right-0 size-[var(--close-corner-hit-size)] cursor-nesw-resize" },
  { edge: "sw", className: "bottom-0 left-0 size-[var(--corner-hit-size)] cursor-nesw-resize" },
  { edge: "se", className: "bottom-0 right-0 size-[var(--corner-hit-size)] cursor-nwse-resize" },
];

export function ResizeHandles() {
  const { isMaximized } = useAppStore();

  if (isMaximized) {
    return null;
  }

  const handleMouseDown = (edge: ResizeEdge) => (event: React.MouseEvent) => {
    if (event.button !== 0) return;
    event.preventDefault();
    void bridge.window_start_resize(edge);
  };

  return (
    <>
      {HANDLES.map(({ edge, className }) => (
        <div
          key={edge}
          data-resize-edge={edge}
          onMouseDown={handleMouseDown(edge)}
          className={`window-resize-handle fixed z-[60] ${className}`}
          aria-hidden="true"
        />
      ))}
    </>
  );
}
