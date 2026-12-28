import { motion } from "motion/react";
import { ArrowRight, Folder, Loader2, Play, Sparkles, Square } from "lucide-react";
import { GlassButtonGroup, GlassButtonGroupItem } from "@/components/liquid-glass/glass-button-group";
import { BlurSwap, RollingNumber } from "@/components/motion/primitives";
import { Badge, stateToBadgeTone } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { ProgressBar } from "@/components/ui/progress";
import { StudioGlassCard } from "@/components/ui/studio-glass-card";
import { modelBlockReason } from "@/lib/modelApi";
import { SPRING_SMOOTH } from "@/lib/motion";
import { useAppStore } from "@/store/appStore";

export function FloatingDock({ subtitleBusy, scoreBusy }: { subtitleBusy: boolean; scoreBusy: boolean }) {
  const {
    activeView,
    ready,
    activity,
    setActiveView,
    values,
    environment,
    runtime,
    modelApiSaving,
    modelApiDirty,
    startJob,
    requestStop,
  } = useAppStore();

  const runLabel = values.plan_only ? "生成计划" : "开始剪辑";
  const modelIssue = modelBlockReason(environment.modelApi, values.analysis_mode);
  const showCompactProgress = runtime.busy && activeView !== "progress";
  const badgeTone = stateToBadgeTone(runtime.state, runtime.cancelRequested);

  const footerIsDistinct =
    Boolean(runtime.footerNotice) &&
    (!runtime.jobDirName || !runtime.footerNotice.includes(runtime.jobDirName));
  const secondarySummary = footerIsDistinct
    ? runtime.footerNotice
    : runtime.message;

  const progressTone =
    runtime.state === "failed"
      ? "danger"
      : runtime.state === "completed"
        ? "success"
        : runtime.cancelRequested
          ? "warning"
          : "default";

  const leftModeKey = showCompactProgress
    ? "compact-progress"
    : runtime.jobDirName
      ? `job-${runtime.jobDirName}`
      : "idle-notice";

  return (
    <div className="pointer-events-none absolute inset-x-0 bottom-0 z-20 px-6 pb-4 pt-4">
      <motion.div
        layout
        transition={SPRING_SMOOTH}
        className="pointer-events-auto mx-auto max-w-[920px]"
      >
        <StudioGlassCard surface="floating" className="flex items-center justify-between gap-4 px-4 py-2.5">
        {/* Left Status / Task Info */}
        <div className="min-w-0 flex-1">
          <BlurSwap swapKey={leftModeKey} yOffset={4} blurPx={4}>
            {activity.notice && !runtime.busy ? (
              <p role="status" className="pl-1 text-[12.5px] font-medium">{activity.notice}</p>
            ) : (modelApiDirty || modelIssue) && !modelApiSaving && !runtime.busy && !scoreBusy ? (
              <p role="status" className="pl-1 text-[12.5px] font-medium text-[var(--text-primary)]">
                {modelApiDirty ? "请先完成模型设置，再开始剪辑。" : modelIssue}
              </p>
            ) : scoreBusy && !runtime.busy ? (
              <Button variant="subtle" size="sm" onClick={() => setActiveView("score")}>
                <Loader2 aria-hidden className="size-3.5 motion-safe:animate-spin" /> 查看配乐音效进度
              </Button>
            ) : showCompactProgress ? (
              <Button
                variant="subtle"
                onClick={() => setActiveView("progress")}
                className="h-auto! w-full min-w-0 max-w-[440px] flex-col items-stretch! gap-1.5 rounded-[16px] px-3! py-1.5! text-left"
              >
                <div className="flex items-center justify-between gap-3">
                  <span className="flex min-w-0 items-center gap-2 text-[12.5px] font-medium text-[var(--text-primary)]">
                    <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-[var(--status-running)]" />
                    <span className="truncate">
                      {runtime.stateLabel} · {runtime.message}
                    </span>
                  </span>
                  <span className="flex shrink-0 items-center gap-1 text-[12px] font-semibold text-[var(--text-secondary)]">
                    <RollingNumber value={Math.round(runtime.progress)} format={(n) => `${n}%`} />
                    <ArrowRight className="h-3 w-3 opacity-60" />
                  </span>
                </div>
                <ProgressBar
                  value={runtime.progress}
                  active={runtime.busy}
                  tone={progressTone}
                  size="sm"
                />
              </Button>
            ) : runtime.jobDirName ? (
              <div className="flex items-center gap-2.5 min-w-0 pl-1">
                <span className="flex size-7 shrink-0 items-center justify-center rounded-full border border-[var(--border-subtle)] bg-[var(--surface-subtle)] text-[var(--text-secondary)]">
                  <Folder className="h-3.5 w-3.5" />
                </span>
                <div className="min-w-0 flex-1">
                  <div className="flex items-center gap-2 min-w-0">
                    <span className="truncate font-mono-code text-[12.5px] font-medium text-[var(--text-primary)]">
                      {runtime.jobDirName}
                    </span>
                    <Badge
                      tone={badgeTone}
                      dot
                      pulse={runtime.busy}
                      className="shrink-0 px-2 py-0 text-[11px] leading-[18px]"
                    >
                      {runtime.stateLabel}
                    </Badge>
                    {activeView !== "progress" && (
                      <Button
                        variant="subtle"
                        size="xs"
                        onClick={() => setActiveView("progress")}
                        className="h-7! shrink-0 px-2! text-[11.5px]!"
                      >
                        查看进度
                      </Button>
                    )}
                  </div>
                  {secondarySummary && (
                    <p className="truncate text-[11.5px] text-[var(--text-muted)]">
                      {secondarySummary}
                    </p>
                  )}
                </div>
              </div>
            ) : (
              <p className="truncate pl-1 text-[12.5px] text-[var(--text-secondary)]">
                {runtime.footerNotice}
              </p>
            )}
          </BlurSwap>
        </div>

        <GlassButtonGroup aria-label="剪辑任务操作" size="md">
          <GlassButtonGroup
            size="md"
            material={runtime.busy && !runtime.cancelRequested ? "tinted" : "clear"}
            className={runtime.busy && !runtime.cancelRequested ? "bg-[#a3212c] text-white" : ""}
          >
            <GlassButtonGroupItem
              disabled={!runtime.busy || runtime.cancelRequested}
              onClick={requestStop}
            >
              {runtime.cancelRequested ? <Loader2 aria-hidden="true" className="animate-spin" /> : <Square aria-hidden="true" className="fill-current" />}
              {runtime.cancelRequested ? "正在停止" : "安全停止"}
            </GlassButtonGroupItem>
          </GlassButtonGroup>
          <GlassButtonGroup
            size="md"
            className="bg-[var(--action-primary-bg)] text-[var(--action-primary-fg)] hover:bg-[var(--action-primary-hover)]"
          >
            <GlassButtonGroupItem disabled={!ready || activity.blocked || runtime.busy || subtitleBusy || scoreBusy || modelApiSaving || modelApiDirty || !!modelIssue} onClick={startJob} className="min-w-[118px]">
              {runtime.busy
                ? <Loader2 aria-hidden="true" className="animate-spin" />
                : values.plan_only
                  ? <Sparkles aria-hidden="true" />
                  : <Play aria-hidden="true" className="fill-current" />}
              {runtime.busy ? "运行中…" : activity.submitting ? "请稍候…" : subtitleBusy ? "字幕尾帧制作中" :
                activity.score === "unknown" ? "状态待确认" : scoreBusy ? "配乐音效制作中" : modelApiSaving ? "保存设置中…" : runLabel}
            </GlassButtonGroupItem>
          </GlassButtonGroup>
        </GlassButtonGroup>
        </StudioGlassCard>
      </motion.div>
    </div>
  );
}
