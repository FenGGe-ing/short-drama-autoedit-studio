import type React from "react";
import { Copy, FolderClock, Minus, Moon, Square, Sun, X } from "lucide-react";
import { GlassButton } from "@/components/liquid-glass/glass-button";
import { AppLogo } from "@/components/ui/app-logo";
import { Button } from "@/components/ui/button";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { useAppStore } from "@/store/appStore";

function WindowControl({ label, onClick, close = false, children }: {
  label: string;
  onClick: () => Promise<void>;
  close?: boolean;
  children: React.ReactNode;
}) {
  return (
    <div className="window-caption-slot flex h-full w-[46px] shrink-0 overflow-clip" data-close={close || undefined}>
      <GlassButton
        type="button"
        data-window-control=""
        aria-label={label}
        title={label}
        onClick={onClick}
        material="tinted"
        pull={false}
        size="sm"
        className="h-full! w-full rounded-[2px] border-0 px-0! focus-visible:ring-0!"
      >
        {children}
      </GlassButton>
    </div>
  );
}

// A stable button face shows the selected theme on the first frame of the new palette.
function ThemeIndicator() {
  const { theme } = useAppStore();
  return (
    <span className="inline-flex items-center gap-1.5">
      {theme === "dark" ? <Moon aria-hidden="true" /> : <Sun aria-hidden="true" />}
      {theme === "dark" ? "深色" : "浅色"}
    </span>
  );
}

function WindowSizeGlyph() {
  const { isMaximized } = useAppStore();
  return isMaximized ? (
    <Copy aria-hidden="true" className="h-3 w-3 -scale-x-100" strokeWidth={1.75} />
  ) : (
    <Square aria-hidden="true" className="h-3 w-3" strokeWidth={1.75} />
  );
}

export function TitleBar({ scoreBusy }: { scoreBusy: boolean }) {
  const {
    version,
    theme,
    toggleTheme,
    runtime,
    ready,
    activity,
    isMaximized,
    loadExistingTask,
    minimizeWindow,
    toggleMaximizeWindow,
    startWindowDrag,
    requestCloseWindow,
  } = useAppStore();

  const handleDragMouseDown = (event: React.MouseEvent) => {
    if (event.button !== 0) return;
    if (event.detail >= 2) {
      event.preventDefault();
      void toggleMaximizeWindow();
      return;
    }

    const startX = event.screenX;
    const startY = event.screenY;

    const cleanup = () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", cleanup);
      window.removeEventListener("blur", cleanup);
    };

    const onMove = (moveEvent: MouseEvent) => {
      if (Math.abs(moveEvent.screenX - startX) >= 4 || Math.abs(moveEvent.screenY - startY) >= 4) {
        cleanup();
        void startWindowDrag();
      }
    };

    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", cleanup);
    window.addEventListener("blur", cleanup);
  };

  return (
    <header className="glass-titlebar relative z-30 flex h-[48px] shrink-0 items-center justify-between select-none">
      {/* Brand + Draggable Left/Center Region */}
      <div
        onMouseDown={handleDragMouseDown}
        className="flex h-full min-w-0 flex-1 items-center gap-2.5 pl-4 pr-3 cursor-default"
      >
        <AppLogo className="h-[22px] w-[22px] drop-shadow-sm" />
        <div className="flex items-baseline gap-1.5 truncate">
          <span className="text-[13.5px] font-semibold tracking-[-0.015em] text-[var(--text-primary)]">
            自动剪辑
          </span>
          <span className="text-[13px] font-light tracking-[0.015em] text-[var(--text-secondary)]">
            Studio
          </span>
        </div>
        <span className="ml-0.5 rounded-full border border-[var(--border-subtle)] bg-[var(--surface-subtle)] px-2 py-0.5 text-[10.5px] font-medium tracking-[0.02em] text-[var(--text-muted)] tabular-nums">
          {version}
        </span>
      </div>

      {/* Right Utility Actions + Native-style Window Controls */}
      <div className="flex h-full shrink-0 items-center">
        <div className="flex items-center gap-2 pr-2.5">
          <Tooltip>
            <TooltipTrigger asChild>
              <span>
                <Button
                  variant="glass"
                  size="xs"
                  disabled={!ready || activity.blocked || runtime.busy || scoreBusy}
                  onClick={loadExistingTask}
                  className="gap-1.5 px-3 disabled:pointer-events-none"
                >
                  <FolderClock className="h-3.5 w-3.5 opacity-80" />
                  <span>载入已有任务</span>
                </Button>
              </span>
            </TooltipTrigger>
            <TooltipContent>
              {activity.notice || (runtime.busy || scoreBusy || activity.subtitle === "running" ? "任务运行期间无法载入其他任务" : "载入已有 status.json 的历史任务目录")}
            </TooltipContent>
          </Tooltip>

          <Tooltip>
            <TooltipTrigger asChild>
              <Button
                size="xs"
                onClick={toggleTheme}
                aria-label={theme === "dark" ? "切换浅色液态水晶主题" : "切换深色液态水晶主题"}
              >
                <ThemeIndicator />
              </Button>
            </TooltipTrigger>
            <TooltipContent>
              {theme === "dark" ? "点击切换浅色液态水晶" : "点击切换深色液态水晶"}
            </TooltipContent>
          </Tooltip>
        </div>

        <span className="h-4 w-px bg-[var(--border-subtle)]" />

        {/* Window Controls */}
        <div role="group" aria-label="窗口控制" className="flex h-full items-stretch">
          <WindowControl label="最小化" onClick={minimizeWindow}>
            <Minus className="h-3.5 w-3.5" strokeWidth={1.75} />
          </WindowControl>

          <WindowControl
            label={isMaximized ? "还原窗口" : "最大化窗口"}
            onClick={toggleMaximizeWindow}
          >
            <WindowSizeGlyph />
          </WindowControl>

          <WindowControl label="关闭窗口" onClick={requestCloseWindow} close>
            <X className="h-4 w-4" strokeWidth={1.75} />
          </WindowControl>
        </div>
      </div>
    </header>
  );
}
