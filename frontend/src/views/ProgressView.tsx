import { useCallback, useEffect, useRef, useState } from "react";
import { useVirtualizer } from "@tanstack/react-virtual";
import { AnimatePresence, motion } from "motion/react";
import {
  ArrowDown,
  ChevronRight,
  Clapperboard,
  ExternalLink,
  FileText,
  FolderOpen,
  Maximize2,
  Minimize2,
  RotateCcw,
  Terminal,
} from "lucide-react";
import { GlassButtonGroup, GlassButtonGroupItem, GlassButtonGroupSeparator } from "@/components/liquid-glass/glass-button-group";
import { toast } from "@/components/liquid-glass/glass-toast";
import {
  BlurSwap,
  CopyMorphButton,
  RollingNumber,
  SegmentedProgressRing,
} from "@/components/motion/primitives";
import { Badge, stateToBadgeTone } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { ProgressBar } from "@/components/ui/progress";
import { SegmentedControl } from "@/components/ui/segmented-control";
import { Sheet, SheetContent, SheetDescription, SheetTitle } from "@/components/ui/sheet";
import { StudioGlassCard } from "@/components/ui/studio-glass-card";
import { SPRING_SMOOTH, SPRING_SNAPPY, VIEW_TRANSITION } from "@/lib/motion";
import { cn, copyTextToClipboard } from "@/lib/utils";
import { useAppStore } from "@/store/appStore";
import type { EpisodeItem } from "@/lib/types";

type ProgressTab = "episodes" | "log";

export function ProgressView() {
  const {
    runtime,
    logLines,
    logSeq,
    logTotalLines,
    logResetCount,
    logBaseLine,
    openFolder,
    openLogFile,
    resumeJob,
    ready,
    activity,
    modelApiSaving,
    modelApiDirty,
  } = useAppStore();

  const [tab, setTab] = useState<ProgressTab>("episodes");
  const [selectedEpisode, setSelectedEpisode] = useState<EpisodeItem | null>(null);
  const [expandedLog, setExpandedLog] = useState(false);
  const [isFollowing, setIsFollowing] = useState(true);
  const [unreadCount, setUnreadCount] = useState(0);
  const [detailWashNonce, setDetailWashNonce] = useState(0);
  const [logWashNonce, setLogWashNonce] = useState(0);

  const lastEpisodeRef = useRef<EpisodeItem | null>(null);
  if (selectedEpisode !== null) {
    lastEpisodeRef.current = selectedEpisode;
  }
  const drawerEpisode = selectedEpisode ?? lastEpisodeRef.current;
  const drawerText = drawerEpisode && [
    drawerEpisode.modelDetail,
    drawerEpisode.detail !== drawerEpisode.modelDetail && drawerEpisode.detail,
  ].filter(Boolean).join("\n\n");

  const logScrollRef = useRef<HTMLDivElement | null>(null);
  const prevLogStateRef = useRef({ totalLines: logTotalLines, resetCount: logResetCount });
  const programmaticScrollRef = useRef(false);
  const scrollFrameRef = useRef<number | null>(null);
  const scrollUnlockTimerRef = useRef<number | null>(null);

  const virtualizer = useVirtualizer({
    count: logLines.length,
    getScrollElement: () => logScrollRef.current,
    estimateSize: () => 22,
    overscan: 24,
  });

  // Reset drawer and log follow state when switching to a different job directory
  const lastJobDirRef = useRef<string | null>(runtime.jobDir);
  useEffect(() => {
    if (lastJobDirRef.current !== runtime.jobDir) {
      lastJobDirRef.current = runtime.jobDir;
      setSelectedEpisode(null);
      setIsFollowing(true);
      setUnreadCount(0);
    }
  }, [runtime.jobDir]);

  // Keep selectedEpisode synced with fresh runtime updates if the sheet is open
  useEffect(() => {
    setSelectedEpisode((current) => {
      if (!current) return null;
      const updated = runtime.episodes.find(
        (ep) => ep.episode === current.episode && ep.index === current.index
      );
      return updated ?? null;
    });
  }, [runtime.episodes]);

  const scrollToBottom = useCallback(() => {
    const el = logScrollRef.current;
    if (!el || logLines.length === 0) return;
    if (scrollFrameRef.current !== null) {
      window.cancelAnimationFrame(scrollFrameRef.current);
      scrollFrameRef.current = null;
    }
    if (scrollUnlockTimerRef.current !== null) {
      window.clearTimeout(scrollUnlockTimerRef.current);
      scrollUnlockTimerRef.current = null;
    }
    programmaticScrollRef.current = true;
    virtualizer.scrollToIndex(logLines.length - 1, { align: "end" });
    scrollFrameRef.current = window.requestAnimationFrame(() => {
      scrollFrameRef.current = null;
      if (logScrollRef.current) {
        logScrollRef.current.scrollTop = logScrollRef.current.scrollHeight;
      }
      scrollUnlockTimerRef.current = window.setTimeout(() => {
        scrollUnlockTimerRef.current = null;
        programmaticScrollRef.current = false;
      }, 40);
    });
  }, [logLines.length, virtualizer]);

  useEffect(() => {
    return () => {
      if (scrollFrameRef.current !== null) {
        window.cancelAnimationFrame(scrollFrameRef.current);
      }
      if (scrollUnlockTimerRef.current !== null) {
        window.clearTimeout(scrollUnlockTimerRef.current);
      }
    };
  }, []);

  // Follow bottom automatically when new log lines arrive (including past MAX_LOG_LINES),
  // or when switching into/expanding log view
  useEffect(() => {
    const prev = prevLogStateRef.current;
    prevLogStateRef.current = { totalLines: logTotalLines, resetCount: logResetCount };

    if (logLines.length === 0) {
      setUnreadCount(0);
      setIsFollowing(true);
      return;
    }

    if (prev.resetCount !== logResetCount) {
      setUnreadCount(0);
      setIsFollowing(true);
      if (tab === "log") {
        const frame = window.requestAnimationFrame(() => scrollToBottom());
        return () => window.cancelAnimationFrame(frame);
      }
      return;
    }

    const addedLines = Math.max(0, logTotalLines - prev.totalLines);
    if (isFollowing) {
      setUnreadCount(0);
      if (tab === "log") {
        const frame = window.requestAnimationFrame(() => scrollToBottom());
        return () => window.cancelAnimationFrame(frame);
      }
      return;
    }

    if (addedLines > 0) {
      setUnreadCount((count) => count + addedLines);
    }
  }, [logSeq, logTotalLines, logResetCount, logLines.length, tab, expandedLog, isFollowing, scrollToBottom]);

  const handleLogScroll = () => {
    if (programmaticScrollRef.current) return;
    const el = logScrollRef.current;
    if (!el) return;
    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    if (distanceFromBottom <= 24) {
      if (!isFollowing) {
        setIsFollowing(true);
        setUnreadCount(0);
      }
    } else if (distanceFromBottom > 40 && isFollowing) {
      setIsFollowing(false);
    }
  };

  const handleResumeFollow = () => {
    setIsFollowing(true);
    setUnreadCount(0);
    scrollToBottom();
  };

  const copyText = async (
    text: string,
    label: string,
    options?: { silentSuccessToast?: boolean; onSuccess?: () => void }
  ): Promise<boolean> => {
    const ok = await copyTextToClipboard(text);
    if (ok) {
      options?.onSuccess?.();
      if (!options?.silentSuccessToast) {
        toast.success(`已复制${label}`);
      }
    } else {
      toast.error("复制失败");
    }
    return ok;
  };

  const badgeTone = stateToBadgeTone(runtime.state, runtime.cancelRequested);
  const progressTone =
    runtime.state === "failed"
      ? "danger"
      : runtime.state === "completed"
        ? "success"
        : runtime.cancelRequested || runtime.state === "partial" || runtime.state === "cancelled"
          ? "warning"
          : "default";

  const hasJob = Boolean(runtime.jobDir);
  const completedCount = runtime.episodes.filter((ep) => ep.rawState === "completed").length;
  const skippedCount = runtime.episodes.filter((ep) => ep.rawState === "skipped").length;
  const episodeRawStates = runtime.episodes.map((ep) => ep.rawState);

  return (
    <div className="mx-auto flex h-full w-full max-w-[920px] min-h-0 flex-col gap-4 pb-1">
      {/* Overview Card (hidden when log is expanded to full canvas) */}
      {!expandedLog && (
        <motion.div
          layout
          transition={SPRING_SMOOTH}
          className="shrink-0"
        >
          <StudioGlassCard role="region" aria-label="任务进度" className="space-y-3 px-5 py-4">
          <div className="flex items-start justify-between gap-4">
            <div className="min-w-0 flex-1 space-y-2">
              <div className="flex flex-wrap items-center gap-2.5">
                <BlurSwap swapKey={`${runtime.state}-${runtime.cancelRequested}`} inline yOffset={3} blurPx={3}>
                  <Badge tone={badgeTone} dot pulse={runtime.busy}>
                    {runtime.stateLabel}
                  </Badge>
                </BlurSwap>
                {runtime.jobDirName && (
                  <CopyMorphButton
                    size="pill"
                    title="点击复制任务文件夹完整路径"
                    onCopy={() =>
                      copyText(runtime.jobDir || runtime.jobDirName || "", "任务路径", {
                        silentSuccessToast: true,
                      })
                    }
                    className="font-mono-code"
                  >
                    <span className="max-w-[260px] truncate">{runtime.jobDirName}</span>
                  </CopyMorphButton>
                )}
              </div>

              <BlurSwap swapKey={runtime.message || "idle-msg"} yOffset={3} blurPx={3}>
                <p
                  data-selectable="true"
                  className="studio-scroll max-h-24 overflow-y-auto text-[13.5px] leading-relaxed text-[var(--text-secondary)] break-words"
                >
                  {runtime.message || "完成任务设置后即可运行。"}
                </p>
              </BlurSwap>
            </div>

            {/* Segmented Progress Ring + Rolling Percentage */}
            <div className="flex shrink-0 items-center gap-3.5">
              <div className="text-right">
                <div className="flex items-baseline justify-end text-[28px] font-semibold leading-none tracking-[-0.03em] text-[var(--text-primary)]">
                  <RollingNumber value={Math.round(runtime.progress)} />
                  <span className="ml-0.5 text-[14px] font-normal text-[var(--text-muted)]">%</span>
                </div>
                {runtime.episodes.length > 0 && (
                  <div className="mt-1.5 flex items-center justify-end gap-1 text-[11.5px] text-[var(--text-muted)] tabular-nums">
                    <RollingNumber value={completedCount + skippedCount} />
                    <span>/ {runtime.episodes.length} 集已完成</span>
                    {skippedCount > 0 && <span>（含跳过 {skippedCount}）</span>}
                  </div>
                )}
              </div>

              <SegmentedProgressRing
                progress={runtime.progress}
                episodeStates={episodeRawStates}
                state={runtime.state}
                cancelRequested={runtime.cancelRequested}
                size={46}
              />
            </div>
          </div>

          <ProgressBar value={runtime.progress} active={runtime.busy} tone={progressTone} />

          {/* Action Toolbar */}
          <div className="flex flex-wrap items-center justify-between gap-2.5 border-t border-[var(--border-subtle)] pt-2">
            <GlassButtonGroup aria-label="任务文件" size="sm" material="clear">
              <GlassButtonGroupItem
                disabled={!hasJob}
                onClick={openFolder}
              >
                <FolderOpen aria-hidden="true" />
                {runtime.hasResultDir ? "打开成品目录" : "打开任务目录"}
              </GlassButtonGroupItem>

              <GlassButtonGroupSeparator />
              <GlassButtonGroupItem
                reveal="打开完整日志"
                title="打开完整日志"
                disabled={!hasJob || !runtime.hasLogFile}
                onClick={openLogFile}
              >
                <FileText aria-hidden="true" />
              </GlassButtonGroupItem>
            </GlassButtonGroup>

            <AnimatePresence>
              {runtime.recoveryAction && !runtime.busy && (
                <motion.div
                  key={runtime.recoveryAction.flag}
                  initial={{ opacity: 0, scale: 0.94, filter: "blur(4px)" }}
                  animate={{ opacity: 1, scale: 1, filter: "blur(0px)" }}
                  exit={{ opacity: 0, scale: 0.94, filter: "blur(4px)" }}
                  transition={SPRING_SNAPPY}
                >
                  <Button
                    variant="primary"
                    size="sm"
                    disabled={!ready || activity.blocked || modelApiSaving || modelApiDirty}
                    onClick={resumeJob}
                  >
                    {runtime.recoveryAction.flag === "--resume-native" ? (
                      <Clapperboard className="h-3.5 w-3.5" />
                    ) : (
                      <RotateCcw className="h-3.5 w-3.5" />
                    )}
                    <span>{runtime.recoveryAction.label}</span>
                  </Button>
                </motion.div>
              )}
            </AnimatePresence>
          </div>
          </StudioGlassCard>
        </motion.div>
      )}

      {/* Episodes & Live Log Panel */}
      <StudioGlassCard role="region" aria-label="分集和实时日志" className="flex min-h-0 flex-1 flex-col px-5 py-4">
        <div className="mb-3.5 flex shrink-0 flex-wrap items-center justify-between gap-2">
          <div className="flex min-w-0 flex-wrap items-center gap-2">
            <SegmentedControl
              label="进度与日志视图"
              size="sm"
              value={tab}
              onChange={(next) => {
                setTab(next);
                if (next === "episodes") setExpandedLog(false);
              }}
              options={[
                { value: "episodes", label: "分集状态", badge: runtime.episodes.length },
                {
                  value: "log",
                  label: "实时日志",
                  badge: logTotalLines > 0 ? logTotalLines.toLocaleString() : 0,
                },
              ]}
            />

            {expandedLog && (
              <div className="flex shrink-0 items-center gap-2">
                <Badge
                  tone={badgeTone}
                  dot
                  pulse={runtime.busy}
                  title={runtime.stateLabel}
                  className="inline-flex min-[1080px]:hidden shrink-0 px-2 tabular-nums"
                >
                  {Math.round(runtime.progress)}%
                </Badge>
                <Badge
                  tone={badgeTone}
                  dot
                  pulse={runtime.busy}
                  className="hidden min-[1080px]:inline-flex shrink-0"
                >
                  {runtime.stateLabel}
                </Badge>
                <span className="hidden min-[1080px]:inline text-[12.5px] font-semibold text-[var(--text-secondary)] tabular-nums">
                  <RollingNumber value={Math.round(runtime.progress)} format={(n) => `${n}%`} />
                </span>
              </div>
            )}
          </div>

          {tab === "log" && (
            <GlassButtonGroup aria-label="实时日志操作" size="sm" material="clear">
              {logLines.length > 0 && (
                <CopyMorphButton
                  grouped
                  onCopy={() =>
                    copyText(logLines.join("\n"), "全部日志", {
                      silentSuccessToast: true,
                      onSuccess: () => setLogWashNonce((n) => n + 1),
                    })
                  }
                />
              )}
              {logLines.length > 0 && <GlassButtonGroupSeparator />}
              {hasJob && runtime.hasLogFile && (
                <>
                  <GlassButtonGroupItem reveal="外部打开" title="外部打开日志" onClick={openLogFile}>
                    <ExternalLink aria-hidden="true" />
                  </GlassButtonGroupItem>
                  <GlassButtonGroupSeparator />
                </>
              )}
              <GlassButtonGroupItem
                onClick={() => setExpandedLog((prev) => !prev)}
                aria-pressed={expandedLog}
              >
                {expandedLog ? <Minimize2 aria-hidden="true" /> : <Maximize2 aria-hidden="true" />}
                {expandedLog ? "还原视图" : "放大日志"}
              </GlassButtonGroupItem>
            </GlassButtonGroup>
          )}
        </div>

        {/* Sub-view Content with Soft Optical Blur Reveal */}
        <motion.div
          key={tab}
          initial={{ opacity: 0, y: 5, filter: "blur(4px)" }}
          animate={{ opacity: 1, y: 0, filter: "blur(0px)" }}
          transition={VIEW_TRANSITION}
          className="flex min-h-0 flex-1 flex-col"
        >
          {tab === "episodes" ? (
            <div className="studio-scroll min-h-0 flex-1 overflow-y-auto rounded-[18px] border border-[var(--border-subtle)] bg-[var(--surface-solid)]">
              {runtime.episodes.length === 0 ? (
                <div className="flex h-full min-h-[160px] flex-col items-center justify-center gap-2 px-6 text-center">
                  <Clapperboard className="h-7 w-7 text-[var(--text-muted)] opacity-50" strokeWidth={1.5} />
                  <p className="text-[13px] font-medium text-[var(--text-secondary)]">
                    暂无分集处理记录
                  </p>
                  <p className="text-[12px] text-[var(--text-muted)]">
                    开始剪辑或载入历史任务后，各集状态与核对详情将完整展示在这里。
                  </p>
                </div>
              ) : (
                // Keep glass canvas shadows inside the padded stack. Only real rows should size the scroll area.
                <div className="space-y-1 overflow-clip p-1.5">
                  {runtime.episodes.map((ep) => {
                    const epTone = stateToBadgeTone(ep.rawState);
                    return (
                      <motion.div
                        key={`${ep.index}-${ep.episode}`}
                        layout="position"
                        transition={SPRING_SMOOTH}
                      >
                        <Button
                          variant="subtle"
                          aria-haspopup="dialog"
                          onClick={() => setSelectedEpisode(ep)}
                          className="group h-auto! min-h-12 w-full min-w-0 rounded-[18px] whitespace-normal! px-3! py-2.5! text-left [&>[data-glass-in]]:w-full"
                        >
                          <span className="grid w-full min-w-0 grid-cols-[60px_84px_minmax(0,1fr)_auto] items-center gap-3">
                            <span className="text-[13px] font-semibold text-[var(--text-primary)] tabular-nums [overflow-wrap:anywhere]">
                              {ep.name}
                            </span>

                            <span>
                              <Badge tone={epTone} dot pulse={ep.rawState === "running"}>
                                {ep.stateLabel}
                              </Badge>
                            </span>
                            <span className="min-w-0 space-y-0.5 text-[12.5px] font-normal leading-relaxed [overflow-wrap:anywhere]">
                              {ep.modelDetail && (
                                <span className="block font-medium whitespace-pre-line text-[var(--text-primary)]">{ep.modelDetail}</span>
                              )}
                              {(!ep.modelDetail || (ep.detail && ep.detail !== ep.modelDetail)) && (
                                <span className={ep.rawState === "failed"
                                  ? "block text-[#991b1b] dark:text-[var(--status-danger)]"
                                  : "line-clamp-2 text-[var(--text-secondary)]"}>
                                  {ep.detail || `${ep.name} · ${ep.stateLabel}`}
                                </span>
                              )}
                            </span>

                            <span className="flex shrink-0 items-center gap-0.5 text-[12px] text-[var(--text-secondary)] group-hover:text-[var(--text-primary)]">
                              <span>详情</span>
                              <ChevronRight className="h-3.5 w-3.5" />
                            </span>
                          </span>
                        </Button>
                      </motion.div>
                    );
                  })}
                </div>
              )}
            </div>
          ) : (
            /* Sub-view 2: Virtualized Real-Time Log Terminal */
            <div className="relative flex min-h-0 flex-1 flex-col">
              <div
                ref={logScrollRef}
                onScroll={handleLogScroll}
                data-selectable="true"
                className="surface-terminal studio-scroll relative min-h-0 flex-1 overflow-y-auto rounded-[18px] px-3 py-2.5 text-[12px] leading-[1.6] text-[var(--text-primary)]"
              >
                {logWashNonce > 0 && (
                  <span
                    key={logWashNonce}
                    aria-hidden="true"
                    className="animate-confirm-wash pointer-events-none sticky top-0 left-0 right-0 z-10 -mx-3 -mt-2.5 block h-1 bg-[var(--status-success)]"
                  />
                )}
                {logLines.length === 0 ? (
                  <div className="flex h-full min-h-[160px] flex-col items-center justify-center gap-2 text-center font-sans">
                    <Terminal className="h-6 w-6 text-[var(--text-muted)] opacity-50" strokeWidth={1.5} />
                    <p className="text-[13px] text-[var(--text-secondary)]">
                      {runtime.busy ? "正在等待程序写入日志…" : "开始运行后，这里会逐行实时显示运行日志。"}
                    </p>
                  </div>
                ) : (
                  <div
                    style={{
                      height: `${virtualizer.getTotalSize()}px`,
                      width: "100%",
                      position: "relative",
                    }}
                  >
                    {virtualizer.getVirtualItems().map((virtualRow) => {
                      const line = logLines[virtualRow.index] ?? "";
                      const isErrorLine =
                        line.includes("Traceback") ||
                        line.includes("Error:") ||
                        line.includes("失败") ||
                        line.includes("错误");
                      const isBannerLine =
                        line.startsWith("[") && (line.includes("续跑") || line.includes("写入达芬奇"));

                      return (
                        <div
                          key={virtualRow.key}
                          data-index={virtualRow.index}
                          ref={virtualizer.measureElement}
                          style={{
                            position: "absolute",
                            top: 0,
                            left: 0,
                            width: "100%",
                            transform: `translateY(${virtualRow.start}px)`,
                          }}
                          className={cn(
                            "flex gap-3 px-1.5 py-[1px]",
                            isErrorLine && "text-[var(--status-danger)]",
                            isBannerLine && "text-[var(--status-running)] font-medium"
                          )}
                        >
                          <span className="min-w-10 shrink-0 select-none text-right text-[11px] text-[var(--text-muted)] opacity-55 tabular-nums">
                            {logBaseLine + virtualRow.index}
                          </span>
                          <span className="min-w-0 flex-1 whitespace-pre-wrap break-words">
                            {line || " "}
                          </span>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>

              {/* Floating "Jump to Bottom" Frosted Pill when user scrolled up */}
              <AnimatePresence>
                {!isFollowing && logLines.length > 0 && (
                  <motion.div
                    initial={{ opacity: 0, y: 12, scale: 0.94, filter: "blur(4px)" }}
                    animate={{ opacity: 1, y: 0, scale: 1, filter: "blur(0px)" }}
                    exit={{ opacity: 0, y: 8, scale: 0.94, filter: "blur(4px)" }}
                    transition={SPRING_SNAPPY}
                    className="absolute bottom-3.5 right-4 z-10"
                  >
                    <Button data-glass-skip="" className="studio-log-jump" size="sm" onClick={handleResumeFollow}>
                    <ArrowDown className="h-3.5 w-3.5" />
                    <span>回到底部</span>
                    {unreadCount > 0 && (
                      <span className="inline-flex items-center rounded-full bg-[var(--action-primary-bg)] px-1.5 py-0.5 text-[10.5px] font-semibold leading-none text-[var(--action-primary-fg)]">
                        +<RollingNumber value={unreadCount} />
                      </span>
                    )}
                    </Button>
                  </motion.div>
                )}
              </AnimatePresence>
            </div>
          )}
        </motion.div>
      </StudioGlassCard>

      {/* Episode Detail Slide-Out Frosted Glass Drawer */}
      <Sheet open={selectedEpisode !== null} onOpenChange={(open) => !open && setSelectedEpisode(null)}>
        <SheetContent>
          {drawerEpisode && (
            <div className="flex h-full min-h-0 flex-col gap-5">
              <div className="space-y-2 pr-8">
                <div className="flex items-center gap-2.5">
                  <SheetTitle className="tabular-nums">{drawerEpisode.name}</SheetTitle>
                  <Badge tone={stateToBadgeTone(drawerEpisode.rawState)} dot>
                    {drawerEpisode.stateLabel}
                  </Badge>
                </div>
                <SheetDescription>完整分集处理结果与核对摘要</SheetDescription>
              </div>

              <div className="studio-scroll min-h-0 flex-1 space-y-4 overflow-y-auto pr-1">
                <div className="space-y-2">
                  <div className="flex items-center justify-between">
                    <span className="text-[12px] font-medium text-[var(--text-muted)]">详细说明</span>
                    <CopyMorphButton
                      onCopy={() =>
                        copyText(drawerText || drawerEpisode.stateLabel, "分集详情", {
                          silentSuccessToast: true,
                          onSuccess: () => setDetailWashNonce((n) => n + 1),
                        })
                      }
                    />
                  </div>
                  <div
                    data-selectable="true"
                    className="surface-well relative overflow-hidden rounded-[18px] p-4 text-[13px] leading-[1.7] text-[var(--text-primary)] whitespace-pre-wrap [overflow-wrap:anywhere]"
                  >
                    {detailWashNonce > 0 && (
                      <span
                        key={detailWashNonce}
                        aria-hidden="true"
                        className="animate-confirm-wash pointer-events-none absolute inset-0 bg-[var(--confirm-wash)]"
                      />
                    )}
                    <span className="relative z-10">
                      {drawerText || `${drawerEpisode.name} · ${drawerEpisode.stateLabel}`}
                    </span>
                  </div>
                </div>

                {drawerEpisode.binding && (
                  <div className="space-y-2">
                    <span className="text-[12px] font-medium text-[var(--text-muted)]">
                      达芬奇工程绑定记录
                    </span>
                    <div className="surface-well divide-y divide-[var(--border-subtle)] rounded-[18px] text-[12.5px]">
                      {drawerEpisode.binding.project && (
                        <div className="flex items-start justify-between gap-4 px-3.5 py-2.5">
                          <span className="shrink-0 text-[var(--text-muted)]">工程名称</span>
                          <span
                            data-selectable="true"
                            className="text-right font-mono-code text-[var(--text-primary)] break-all"
                          >
                            {drawerEpisode.binding.project}
                          </span>
                        </div>
                      )}
                      {drawerEpisode.binding.timeline && (
                        <div className="flex items-center justify-between gap-4 px-3.5 py-2.5">
                          <span className="shrink-0 text-[var(--text-muted)]">时间线</span>
                          <span className="font-mono-code text-[var(--text-primary)] tabular-nums">
                            {drawerEpisode.binding.timeline}
                          </span>
                        </div>
                      )}
                      {drawerEpisode.binding.creation_date && (
                        <div className="flex items-center justify-between gap-4 px-3.5 py-2.5">
                          <span className="shrink-0 text-[var(--text-muted)]">写入时间</span>
                          <span className="font-mono-code text-[var(--text-secondary)] tabular-nums">
                            {drawerEpisode.binding.creation_date}
                          </span>
                        </div>
                      )}
                    </div>
                  </div>
                )}
              </div>
            </div>
          )}
        </SheetContent>
      </Sheet>
    </div>
  );
}
