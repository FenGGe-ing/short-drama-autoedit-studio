import { Activity, AlertCircle, Captions, CheckCircle2, Clapperboard, Cpu, Layers, Music2 } from "lucide-react";
import { BlurSwap, RollingNumber } from "@/components/motion/primitives";
import { Button } from "@/components/ui/button";
import { StudioGlassCard } from "@/components/ui/studio-glass-card";
import { cn } from "@/lib/utils";
import { useAppStore } from "@/store/appStore";
import type { NavView } from "@/lib/types";

interface NavItemConfig {
  id: NavView;
  label: string;
  shortcut: string;
  icon: typeof Clapperboard;
}

const NAV_ITEMS: NavItemConfig[] = [
  { id: "new-job", label: "新建剪辑", shortcut: "1", icon: Clapperboard },
  { id: "subtitle-tail", label: "新建字幕尾帧", shortcut: "5", icon: Captions },
  { id: "score", label: "自动配乐音效", shortcut: "6", icon: Music2 },
  { id: "progress", label: "进度与日志", shortcut: "2", icon: Activity },
  { id: "assets", label: "素材与模板", shortcut: "3", icon: Layers },
  { id: "environment", label: "环境与高级", shortcut: "4", icon: Cpu },
];

export function Sidebar() {
  const { activeView, setActiveView, values, environment, runtime } = useAppStore();

  const configuredAssetsCount = [
    values.subtitle_template,
    values.tail_template,
    values.music_file,
    values.sfx_file,
  ].filter((item) => item.trim().length > 0).length;

  const resolveRequired = !values.plan_only;
  const envReady =
    !environment.modelApi?.invalid &&
    environment.hasAsrRuntime &&
    environment.jobScriptExists &&
    (!resolveRequired || environment.hasResolve);

  const progressDotColor = runtime.busy
    ? runtime.cancelRequested
      ? "bg-[var(--status-warning)]"
      : "bg-[var(--status-running)]"
    : runtime.state === "completed"
      ? "bg-[var(--status-success)]"
      : runtime.state === "failed"
        ? "bg-[var(--status-danger)]"
        : runtime.state === "partial" || runtime.state === "cancelled"
          ? "bg-[var(--status-warning)]"
          : null;

  return (
    <aside className="glass-sidebar flex w-[216px] shrink-0 flex-col justify-between p-3.5 select-none">
      {/* Primary Navigation */}
        <nav className="space-y-1 pt-0.5" aria-label="主导航">
          <div className="px-2.5 pb-1.5 text-[11px] font-medium tracking-[0.04em] text-[var(--text-muted)]">
            工作区
          </div>

          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeView === item.id;
            const hasStatusColumn = item.id !== "subtitle-tail" && item.id !== "score";

            return (
              <Button
                key={item.id}
                size="md"
                aria-current={active ? "page" : undefined}
                aria-keyshortcuts={`Control+${item.shortcut}`}
                material={active ? "tinted" : "clear"}
                tint={0.32}
                onClick={() => setActiveView(item.id)}
                className={cn(
                  "group w-full border px-3! text-[13.5px]! [&>[data-glass-in]]:w-full",
                  active && "border-transparent bg-[var(--surface-active)] text-[var(--text-primary)]"
                )}
              >
                <span className={cn(
                  "relative z-10 grid w-full min-w-0 items-center gap-x-1",
                  hasStatusColumn ? "grid-cols-[minmax(0,1fr)_auto_18px]" : "grid-cols-[minmax(0,1fr)_auto]"
                )}>
                  <span className="flex min-w-0 items-center gap-2">
                    <Icon
                      className={cn(
                        "h-[16px] w-[16px] transition-opacity duration-200",
                        active ? "opacity-100" : "opacity-70 group-hover:opacity-95"
                      )}
                      strokeWidth={1.85}
                    />
                    <span className="truncate">{item.label}</span>
                  </span>
                  <kbd className="inline-flex items-center rounded-full border border-[var(--border-subtle)] bg-[var(--surface-subtle)] px-0.5 py-0.5 font-mono-code text-[10px] leading-none text-[var(--text-muted)] opacity-0 transition-opacity duration-150 group-hover:opacity-85 group-focus-visible:opacity-85">
                    Ctrl+{item.shortcut}
                  </kbd>
                  {hasStatusColumn && <span className="grid size-[18px] place-items-center">
                    {item.id === "progress" && progressDotColor && (
                      <span className="relative flex h-2 w-2">
                        {runtime.busy && (
                          <span
                            className={cn(
                              "absolute inline-flex h-full w-full animate-ping rounded-full opacity-70",
                              progressDotColor
                            )}
                          />
                        )}
                        <span className={cn("relative inline-flex h-2 w-2 rounded-full", progressDotColor)} />
                      </span>
                    )}
                    {item.id === "assets" && configuredAssetsCount > 0 && (
                      <span className="grid size-full place-items-center rounded-full bg-[var(--surface-hover)] text-[11px] leading-none text-[var(--text-secondary)]">
                        <RollingNumber value={configuredAssetsCount} />
                      </span>
                    )}
                    {item.id === "environment" && !envReady && (
                      <span className="h-2 w-2 rounded-full bg-[var(--status-warning)]" />
                    )}
                  </span>}
                </span>
              </Button>
            );
          })}
        </nav>

      {/* Bottom Environment Readiness Summary */}
      <div className="border-t border-[var(--border-divider)] pt-3">
        <StudioGlassCard className="rounded-[22px]">
          <button
            type="button"
            onClick={() => setActiveView("environment")}
            className="block w-full cursor-pointer rounded-[inherit] px-4 py-3 text-left focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--border-focus)]"
          >
            <div className="flex items-center gap-2">
              <BlurSwap swapKey={envReady ? "ready" : "warn"} inline yOffset={3} blurPx={3}>
                {envReady ? (
                  <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-[var(--status-success)]" />
                ) : (
                  <AlertCircle className="h-3.5 w-3.5 shrink-0 text-[var(--status-warning)]" />
                )}
              </BlurSwap>
              <BlurSwap swapKey={envReady ? "ready-txt" : "warn-txt"} inline yOffset={3} blurPx={3}>
                <span className="text-[12.5px] font-medium text-[var(--text-primary)]">
                  {envReady ? "运行环境就绪" : "请核对运行环境"}
                </span>
              </BlurSwap>
            </div>

            <div className="mt-2 space-y-1 text-[11.5px] text-[var(--text-muted)]">
              <div className="flex items-center justify-between gap-2">
                <span>本地组件</span>
                <BlurSwap swapKey={environment.hasAsrRuntime ? "asr-ok" : "asr-no"} inline yOffset={2} blurPx={2}>
                  <span
                    className={cn(
                      "font-medium",
                      environment.hasAsrRuntime ? "text-[var(--text-secondary)]" : "text-[var(--status-warning)]"
                    )}
                  >
                    {environment.hasAsrRuntime ? "已识别" : "待配置"}
                  </span>
                </BlurSwap>
              </div>
              <div className="flex items-center justify-between gap-2">
                <span>Resolve</span>
                <BlurSwap
                  swapKey={environment.hasResolve ? "res-ok" : resolveRequired ? "res-no" : "res-opt"}
                  inline
                  yOffset={2}
                  blurPx={2}
                >
                  <span
                    className={cn(
                      "font-medium",
                      environment.hasResolve
                        ? "text-[var(--text-secondary)]"
                        : resolveRequired
                          ? "text-[var(--status-warning)]"
                          : "text-[var(--text-muted)]"
                    )}
                  >
                    {environment.hasResolve ? "已连接" : resolveRequired ? "未找到" : "计划可略"}
                  </span>
                </BlurSwap>
              </div>
            </div>
          </button>
        </StudioGlassCard>
      </div>
    </aside>
  );
}
