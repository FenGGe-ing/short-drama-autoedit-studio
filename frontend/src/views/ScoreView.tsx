import { memo, useEffect, useRef, useState } from "react";
import { CheckCircle2, ChevronRight, Film, Loader2, Play, RefreshCw, Square, TriangleAlert } from "lucide-react";
import { AnalysisModeControl } from "@/components/ui/analysis-mode";
import { Badge, stateToBadgeTone } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { WorkspaceScriptField } from "@/components/ui/workspace-script-field";
import { ProgressBar } from "@/components/ui/progress";
import { StudioGlassCard } from "@/components/ui/studio-glass-card";
import { API_DATA_NOTICE, apiModelSummary, redactModelText } from "@/lib/modelApi";
import { librarySource, librarySourceHint, type LibraryState } from "@/lib/virtualLibrary";
import { scoreSourceMarks, type ScoreItem, type ScoreJob, type ScoreResult } from "@/lib/scoreWorkspace";
import { cn } from "@/lib/utils";
import { useAppStore } from "@/store/appStore";
import type { ScoreWorkspaceState } from "@/store/scoreWorkspace";
import { ScoreCheckbox } from "./ScoreCheckbox";
import { ScoreSourceMark } from "./ScoreSourceMark";
import { ScoreTimelineList } from "./ScoreTimelineList";

const stateLabels: Record<ScoreJob["state"], string> = {
  queued: "启动中",
  running: "运行中",
  completed: "已完成",
  partial: "部分成功",
  failed: "失败",
  cancelled: "已取消",
};

const itemLabels: Record<ScoreItem["state"], string> = {
  ...stateLabels,
  pending: "等待处理",
  queued: "等待处理",
  completed: "已保存",
  skipped: "未执行",
};

function countItems(items: ScoreItem[]) {
  const counts = { completed: 0, failed: 0, cancelled: 0, skipped: 0, running: 0, queued: 0 };
  for (const { state } of items) counts[state === "pending" ? "queued" : state]++;
  return counts;
}

const stageLabels: Record<string, string> = {
  preflight: "检查模型与素材",
  snapshot: "复制时间线",
  evidence: "分析成片证据",
  planning: "分析与选材",
  preparing_write: "校验轨道与媒体",
  source_check: "核对原声音效落点",
  writing: "写入副本",
};

// Status-only polls preserve the log array. Skip rebuilding up to 5,000 rows.
const ScoreLog = memo(function ScoreLog({ lines, busy }: { lines: string[]; busy: boolean }) {
  const scrollRef = useRef<HTMLDivElement>(null);
  const [following, setFollowing] = useState(true);

  useEffect(() => {
    const panel = scrollRef.current;
    if (following && panel) panel.scrollTop = panel.scrollHeight;
  }, [following, lines]);

  return (
    <StudioGlassCard role="region" aria-labelledby="score-log-title" className="min-w-0 space-y-2.5 px-5 py-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 id="score-log-title" className="text-[15px] font-semibold">运行日志</h2>
        {!following && (
          <Button size="xs" variant="subtle" onClick={() => {
            setFollowing(true);
            scrollRef.current?.focus({ preventScroll: true });
          }}>转到最新</Button>
        )}
      </div>
      <div ref={scrollRef} role="log" aria-labelledby="score-log-title" aria-live="off"
        tabIndex={0} data-selectable="true"
        onScroll={(event) => {
          const { scrollHeight, scrollTop, clientHeight } = event.currentTarget;
          setFollowing(scrollHeight - scrollTop - clientHeight < 24);
        }}
        className="surface-terminal studio-scroll max-h-[280px] min-w-0 overflow-y-auto overscroll-contain rounded-[16px] px-3 py-2.5 text-[12px] leading-relaxed focus-visible:outline-2 focus-visible:outline-blue-500">
        {lines.length ? lines.map((line, index) => (
          <div key={index} className="whitespace-pre-wrap [overflow-wrap:anywhere]">{line || "\u00a0"}</div>
        )) : (
          <p className="text-[var(--text-muted)]">{busy ? "正在等待工作进程输出…" : "本次任务没有日志。"}</p>
        )}
      </div>
    </StudioGlassCard>
  );
});

function ScoreCopyDetails({ result, job }: { result: ScoreResult; job: ScoreJob }) {
  // Use the submitted options, even if the user has since changed the next task.
  const music = job.include_music !== false;
  const sfx = job.include_sfx !== false;
  const metrics = [
    { label: "乐曲", count: music && result.music_songs, unit: "首" },
    { label: "配乐片段", count: music && result.music_clips, unit: "段" },
    { label: "音效", count: sfx && result.sound_effects, unit: "个" },
  ];
  const notes = [
    { label: "配乐说明", text: music && result.music_note },
    { label: "音效说明", text: sfx && result.sfx_note },
  ];
  return (
    <div data-selectable="true" className="flex min-w-0 items-start gap-2">
      <CheckCircle2 aria-hidden className="mt-0.5 size-4 shrink-0 text-[var(--status-success)]" />
      <div className="min-w-0 flex-1 space-y-1">
        <p className="flex flex-wrap items-baseline gap-x-2 text-[12px]">
          <span className="font-medium text-[var(--status-success)]">副本已核验</span>
          <span className="text-[var(--text-secondary)]">仅统计新增内容，不含保留片段</span>
        </p>
        <p className="text-[13px] font-semibold [overflow-wrap:anywhere]">{result.timeline_name}</p>
        <dl className="flex flex-wrap gap-x-4 gap-y-1 text-[12px] text-[var(--text-secondary)] empty:hidden">
          {metrics.map(({ label, count, unit }) => typeof count === "number" && Number.isSafeInteger(count) && count >= 0 && (
            <div key={label} className="flex items-baseline gap-1.5 whitespace-nowrap">
              <dt>{label}</dt>
              <dd className="font-semibold text-[var(--text-primary)] tabular-nums">{count} {unit}</dd>
            </div>
          ))}
        </dl>
        <dl className="space-y-0.5 text-[12px] leading-relaxed text-[var(--text-secondary)] empty:hidden">
          {notes.map(({ label, text }) => typeof text === "string" && text.trim() && (
            <div key={label} className="flex items-baseline gap-2">
              <dt className="shrink-0 font-medium">{label}</dt>
              <dd className="min-w-0 whitespace-pre-line [overflow-wrap:anywhere]">{redactModelText(text.trim())}</dd>
            </div>
          ))}
        </dl>
      </div>
    </div>
  );
}

function itemSource(item: ScoreItem) {
  return item.source_timeline_name || item.source_timeline_id;
}

function duration(seconds: number) {
  const total = Math.floor(seconds);
  const parts = [Math.floor(total / 60) % 60, total % 60];
  if (total >= 3600) parts.unshift(Math.floor(total / 3600));
  return parts.map((part) => String(part).padStart(2, "0")).join(":");
}

function ScoreTimers({ item, group }: { item: ScoreItem; group?: ScoreJob["window_progress"] }) {
  // Existing status polls re-render this row, including while the current request is waiting.
  // Use the worker's start times so navigation and re-attaching to a live job don't reset it.
  const now = Date.now();
  const groupStart = group && group.done < group.total ? group.started_at_ms : undefined;
  return (
    <span role="timer" aria-live="off" className="flex flex-wrap gap-x-3 text-[12px] font-normal tabular-nums text-[var(--text-secondary)] empty:hidden">
      {typeof item.started_at_ms === "number" && item.started_at_ms > 0 && item.started_at_ms <= now && (
        <span className="whitespace-nowrap">本条已用 {duration((now - item.started_at_ms) / 1000)}</span>
      )}
      {typeof groupStart === "number" && groupStart > 0 && groupStart <= now && (
        <span className="whitespace-nowrap">本组已用 {duration((now - groupStart) / 1000)}</span>
      )}
    </span>
  );
}

function ScoreBatchResults({ items, counts, job, sourceMarks }: {
  items: ScoreItem[];
  counts: ReturnType<typeof countItems>;
  job: ScoreJob;
  sourceMarks: ReadonlyMap<string, string>;
}) {
  const states = Object.keys(counts) as (keyof typeof counts)[];
  return (
    <section aria-labelledby="score-items-title" className="min-w-0 space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 id="score-items-title" className="text-[13px] font-semibold">逐条结果</h3>
        {items.length > 1 && (
          <div className="flex flex-wrap gap-x-3 gap-y-1 text-[12px] text-[var(--text-secondary)] tabular-nums">
            <span>共 {items.length} 条</span>
            {states.filter((key) => counts[key] > 0).map((key) => (
              <span key={key} className="whitespace-nowrap">{itemLabels[key]} {counts[key]}</span>
            ))}
          </div>
        )}
      </div>
      <ol className="studio-scroll max-h-[288px] space-y-1.5 overflow-y-auto rounded-[14px] pr-1" tabIndex={0}
        aria-label="按提交顺序排列的时间线结果">
        {items.map((item) => {
          const copy = item.result ?? (job.result?.source_timeline_id === item.source_timeline_id ? job.result : undefined);
          return (
            <li key={item.source_timeline_id} className="min-w-0 space-y-2 rounded-[13px] border border-[var(--border-subtle)] bg-[var(--surface-subtle)] px-3 py-2">
              <div className="flex min-w-0 items-start justify-between gap-2">
                <div title={`源时间线 ID ${item.source_timeline_id}`} className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1 text-[13px] font-medium">
                  <span className="min-w-0 [overflow-wrap:anywhere]">{itemSource(item)}</span>
                  <ScoreSourceMark id={item.source_timeline_id} code={sourceMarks.get(item.source_timeline_id)} />
                  {typeof item.elapsed_seconds === "number" && Number.isFinite(item.elapsed_seconds) && item.elapsed_seconds >= 0 && (
                    <span className="whitespace-nowrap text-[12px] font-normal tabular-nums text-[var(--text-secondary)]">耗时 {duration(item.elapsed_seconds)}</span>
                  )}
                </div>
                <Badge className="shrink-0" dot tone={stateToBadgeTone(item.state)}>{itemLabels[item.state]}</Badge>
              </div>
              {item.model_detail && (
                <p data-selectable="true" className="text-[12px] leading-relaxed text-[var(--text-secondary)] [overflow-wrap:anywhere]">
                  {redactModelText(item.model_detail)}
                </p>
              )}
              {item.state === "completed" && copy?.timeline_name && <ScoreCopyDetails result={copy} job={job} />}
              {item.error && (
                <p data-selectable="true" className="text-[12px] leading-relaxed text-[#991b1b] dark:text-[var(--status-danger)] [overflow-wrap:anywhere]">{redactModelText(item.error)}</p>
              )}
              {item.state === "failed" && !item.error && (
                <p className="text-[12px] text-[var(--text-secondary)]">详细原因见运行日志。</p>
              )}
            </li>
          );
        })}
      </ol>
    </section>
  );
}

function ScoreWarnings({ warnings }: { warnings: string[] }) {
  return (
    <div data-selectable="true" className="flex min-w-0 items-start gap-2.5 rounded-[16px] border border-[var(--status-warning-border)] bg-[var(--status-warning-bg)] px-3 py-2.5">
      <TriangleAlert aria-hidden className="mt-0.5 size-4 shrink-0 text-[var(--status-warning)]" />
      <div className="min-w-0 space-y-1">
        <h3 className="text-[12px] font-medium text-[var(--status-warning)]">分析警告</h3>
        <ul className="list-disc space-y-0.5 pl-4 text-[12px] leading-relaxed text-[var(--text-primary)] [overflow-wrap:anywhere]">
          {warnings.map((warning, index) => <li key={index}>{redactModelText(warning)}</li>)}
        </ul>
      </div>
    </div>
  );
}

function ScoreRun({ workspace, sourceName, sourceMarks }: {
  workspace: ScoreWorkspaceState;
  sourceName?: string;
  sourceMarks: ReadonlyMap<string, string>;
}) {
  const { job, busy, pending, stopping, blockedReason, canStart } = workspace;
  const startLabel = workspace.includeMusic
    ? workspace.includeSfx ? "开始配乐音效" : "开始配乐"
    : workspace.includeSfx ? "开始音效" : "开始任务";
  const activeJob = job?.state === "queued" || job?.state === "running";
  const uncertain = workspace.statusIssue?.blocking;
  const items = job?.items ?? [];
  const counts = countItems(items);
  const activeIndex = activeJob && !uncertain ? items.findIndex((item) => item.state === "running") : -1;
  const activeItem = items[activeIndex];
  const stopRequested = activeJob && job.cancel_requested;
  const stopInProgress = activeJob && (stopping || stopRequested);
  // A stopped worker may retain the last stage and percentage. Only saved copies count as successes.
  const mixed = !activeJob && counts.completed > 0 && counts.completed < items.length;
  const state = mixed ? "partial" : job?.state;
  const stage = activeJob && !stopInProgress && job.stage ? stageLabels[job.stage] : undefined;
  const progress = (activeJob || state === "completed") && typeof job?.progress === "number" && Number.isFinite(job.progress)
    ? Math.round(Math.max(0, Math.min(100, job.progress)))
    : undefined;
  const stateLabel = mixed && job?.state === "cancelled" ? "部分成功 · 已取消"
    : state === "failed" && items.length > 0 && counts.skipped === items.length ? "任务未执行"
    : state && stateLabels[state];
  const mode = job?.include_sfx === false ? "仅配乐" : job?.include_music === false ? "仅音效" :
    job?.include_music && job.include_sfx ? "配乐＋音效" : "";
  const tone = state ? stateToBadgeTone(state, stopInProgress) : "neutral";
  const progressTone = tone === "danger" || tone === "success" || tone === "warning" ? tone : "default";
  const jobMessage = job?.state === "failed" ? job.error || job.message : job?.message;
  const status = stopRequested
    ? "已提交停止请求，正在等待当前步骤到达安全停止点。"
    : stopping && activeJob
      ? "正在提交停止请求…"
      : jobMessage;

  return (
    <>
      <StudioGlassCard role="region" aria-labelledby="score-run-title" className="min-w-0 space-y-3 px-5 py-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 id="score-run-title" className="text-[15px] font-semibold">配乐音效任务</h2>
          <div className="flex flex-wrap items-center gap-2">
            {activeJob && (
              <Button size="sm" disabled={stopping || stopRequested || uncertain} onClick={() => void workspace.cancel()}>
                {stopInProgress ? <Loader2 aria-hidden className="size-4 motion-safe:animate-spin" /> : <Square aria-hidden className="size-3.5" />}
                {stopInProgress ? "正在停止" : "安全停止"}
              </Button>
            )}
            <Button size="sm" variant="primary" disabled={!canStart || busy || pending}
              onClick={() => void workspace.start()}>
              {busy ? <Loader2 aria-hidden className="size-4 motion-safe:animate-spin" /> : <Play aria-hidden className="size-4 fill-current" />}
              {uncertain ? "状态待确认" : busy ? "任务进行中" : startLabel}
            </Button>
          </div>
        </div>
        {!busy && blockedReason && (
          <p role="status" className="text-[12px] text-[var(--text-secondary)] [overflow-wrap:anywhere]">{blockedReason}</p>
        )}
        {job && (
          <div className="min-w-0 space-y-2.5 border-t border-[var(--border-subtle)] pt-3">
            <div role="status" className="min-w-0 space-y-1.5">
              <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1 text-[13px]">
                <span className="font-medium">{uncertain ? "上次读取的状态" : activeJob ? "当前任务" : "上一次任务"}</span>
                <Badge dot tone={tone}>{stopInProgress ? "停止中" : stateLabel}</Badge>
                {mode && <span className="text-[12px] text-[var(--text-muted)]">{mode}</span>}
                {stage && <span className="font-medium">{stage}</span>}
                {progress !== undefined && <span className="ml-auto tabular-nums text-[var(--text-secondary)]">{progress}%</span>}
              </div>
              {status && (
                <p data-selectable="true" className="text-[12.5px] leading-relaxed text-[var(--text-secondary)] [overflow-wrap:anywhere]">{redactModelText(status)}</p>
              )}
              {activeItem && (
                <div title={`源时间线 ID ${activeItem.source_timeline_id}`} className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1 text-[13px] font-medium">
                  <span className="min-w-0 [overflow-wrap:anywhere]">正在处理第 {activeIndex + 1} / {items.length} 条「{itemSource(activeItem)}」</span>
                  <ScoreSourceMark id={activeItem.source_timeline_id} code={sourceMarks.get(activeItem.source_timeline_id)} />
                  <ScoreTimers item={activeItem} group={!stopInProgress && job.stage === "planning" ? job.window_progress : undefined} />
                </div>
              )}
            </div>
            {progress !== undefined && (
              <div role="group" aria-label="配乐音效任务进度">
                <ProgressBar value={progress} active={activeJob && !uncertain} tone={progressTone} size="sm" />
              </div>
            )}
            {items.length > 0 ? <ScoreBatchResults items={items} counts={counts} job={job} sourceMarks={sourceMarks} /> : sourceName && job.source_timeline_id && (
              <div data-selectable="true" title={`源时间线 ID ${job.source_timeline_id}`} className="flex flex-wrap items-center gap-2 text-[12px] text-[var(--text-muted)]">
                <span className="min-w-0 [overflow-wrap:anywhere]">本次源时间线「{sourceName}」</span>
                <ScoreSourceMark id={job.source_timeline_id} code={sourceMarks.get(job.source_timeline_id)} />
              </div>
            )}
            {items.length === 0 && job.state === "completed" && (
              job.result?.timeline_name ? (
                <div className="rounded-[16px] border border-[var(--status-success-border)] bg-[var(--status-success-bg)] px-3 py-2.5">
                  <ScoreCopyDetails result={job.result} job={job} />
                </div>
              ) : <p className="text-[12px] text-[var(--text-secondary)]">副本名称待确认，请查看运行日志。</p>
            )}
            {!!job.warnings?.length && <ScoreWarnings warnings={job.warnings} />}
          </div>
        )}
      </StudioGlassCard>
      {job && <ScoreLog key={job.job_id} lines={workspace.logLines} busy={activeJob} />}
    </>
  );
}

export function ScoreView({ workspace, library }: { workspace: ScoreWorkspaceState; library: LibraryState | null }) {
  const { values, environment, runtime, setActiveView, setEnvPathsExpanded } = useAppStore();
  const { overview, knownTimelines, timelineIds, includeMusic, includeSfx, job, busy, pending, error, message } = workspace;
  const timelines = overview?.timelines ?? [];
  const current = timelines.find((timeline) => timeline.id === overview?.current_timeline);
  const configLocked = busy || pending || runtime.busy || workspace.catalogReady === false;
  const projectId = overview?.project_id;
  const jobProjectId = job?.project_id;
  const sameProject = Boolean(projectId && projectId === jobProjectId);
  const submitted = job?.items?.map(({ source_timeline_id, source_timeline_name }) => ({
    id: source_timeline_id, name: source_timeline_name,
  })) ?? [];
  const visibleSources = [...(projectId ? knownTimelines.get(projectId) ?? [] : []), ...timelines];
  const selectionMarks = scoreSourceMarks(sameProject ? [...visibleSources, ...submitted] : visibleSources);
  const taskSources = jobProjectId ? knownTimelines.get(jobProjectId) ?? [] : [];
  const taskMarks = sameProject ? selectionMarks : scoreSourceMarks([...taskSources, ...submitted]);
  const sourceName = sameProject ? timelines.find(({ id }) => id === job?.source_timeline_id)?.name : undefined;
  const displayMusic = busy ? job?.include_music ?? includeMusic : includeMusic;
  const displaySfx = busy ? job?.include_sfx ?? includeSfx : includeSfx;
  const music = librarySource(library, "music", values.music_file);
  const sfx = librarySource(library, "sfx", values.sfx_file);
  const showSourceHint = (displayMusic && !music.path) || (displaySfx && !sfx.path);
  function audioSource(label: string, source: ReturnType<typeof librarySource>, enabled: boolean) {
    const description = [source.path && source.label, source.note].filter(Boolean).join(" · ");
    return { label, value: source.path || source.label, description: enabled ? description : "", skipped: !enabled };
  }
  const sources: { label: string; value: string; description?: string; skipped?: boolean }[] = [
    audioSource("音乐素材", music, displayMusic),
    audioSource("音效素材", sfx, displaySfx),
    environment.modelApi?.invalid
      ? { label: "决策模型", value: "模型设置异常", description: "请在「环境与高级」重新填写 API 配置或清除密钥。" }
      : environment.modelApi?.enabled
      ? { label: "决策模型 · API", value: apiModelSummary(environment.modelApi),
          description: API_DATA_NOTICE }
      : { label: "决策模型", value: values.model_profile_file.trim() || environment.bundledModelLabel || "默认 Qwen4" },
  ];

  return (
    <div className="mx-auto w-full min-w-0 max-w-[920px] space-y-4">
      <header className="space-y-1">
        <h1 className="text-[21px] font-semibold tracking-[-0.025em]">自动配乐音效</h1>
        <p className="text-[13px] text-[var(--text-secondary)]">依次为选中的时间线创建独立副本，原时间线不变。副本中所选类别的旧片段可能被替换。</p>
      </header>
      {error && (
        <div role="alert" data-selectable="true"
          className="rounded-[18px] border border-[var(--status-danger-border)] bg-[var(--status-danger-bg)] px-4 py-3 text-[13px] text-[var(--text-primary)] [overflow-wrap:anywhere]">
          {workspace.statusIssue?.blocking && "配乐音效状态待确认，已暂停新任务并自动重试。"}{error}
          {workspace.statusIssue && <Button size="xs" className="ml-2" disabled={workspace.checking}
            onClick={workspace.retryStatus}>{workspace.checking ? "正在核对…" : "重新核对"}</Button>}
        </div>
      )}
      <StudioGlassCard role="region" aria-labelledby="score-project-title" className="min-w-0 space-y-3 px-5 py-4">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="flex min-w-0 items-start gap-2">
            <Film aria-hidden className="mt-0.5 size-4 shrink-0 text-[var(--text-secondary)]" />
            <div className="min-w-0">
              <h2 id="score-project-title" className="text-[15px] font-semibold">当前达芬奇工程</h2>
              {overview?.project_name && (
                <p data-selectable="true" className="mt-1 text-[13px] text-[var(--text-secondary)] [overflow-wrap:anywhere]">{overview.project_name}</p>
              )}
            </div>
          </div>
          <Button size="sm" disabled={workspace.refreshLocked ?? configLocked} onClick={() => void workspace.refresh()}>
            <RefreshCw aria-hidden className="size-4" /> 刷新时间线
          </Button>
        </div>
        <div className="min-w-0 space-y-2 border-t border-[var(--border-subtle)] pt-3">
          {timelines.length ? (
            <>
              <ScoreTimelineList key={overview?.project_id} timelines={timelines}
                currentTimelineId={overview?.current_timeline ?? null} selectedIds={timelineIds}
                sourceMarks={selectionMarks}
                onSelectionChange={workspace.setTimelineIds} disabled={configLocked} busy={busy} />
              {!current && (
                <p className="text-[12px] text-[var(--text-muted)]">
                  {overview?.current_timeline ? "达芬奇当前打开的时间线不在列表中，可手动选择或刷新。" : "达芬奇当前没有打开时间线，可手动选择。"}
                </p>
              )}
            </>
          ) : (
            <p role="status" className="text-[13px] text-[var(--text-secondary)]">
              {workspace.statusIssue?.blocking ? "核对任务状态后再读取时间线。" : pending ? "正在读取达芬奇工程与时间线…"
                : overview?.project_id ? "当前工程没有时间线。" : "打开达芬奇工程后，刷新时间线。"}
            </p>
          )}
          {message && <p role="status" className="text-[12px] text-[var(--text-secondary)] [overflow-wrap:anywhere]">{message}</p>}
          <div className="flex flex-wrap items-center justify-between gap-x-5 gap-y-2 border-t border-[var(--border-subtle)] pt-2.5">
            <fieldset className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1" disabled={configLocked}
              aria-labelledby="score-options-label">
              <span id="score-options-label" className="text-[13px] font-semibold">处理内容</span>
              <ScoreCheckbox checked={displayMusic} disabled={configLocked} onChange={(event) => workspace.setIncludeMusic(event.currentTarget.checked)}
                className="rounded-full px-2.5 py-1 hover:bg-[var(--surface-hover)]">配乐</ScoreCheckbox>
              <ScoreCheckbox checked={displaySfx} disabled={configLocked} onChange={(event) => workspace.setIncludeSfx(event.currentTarget.checked)}
                className="rounded-full px-2.5 py-1 hover:bg-[var(--surface-hover)]">音效</ScoreCheckbox>
            </fieldset>
            {!busy && <AnalysisModeControl score disabled={configLocked} />}
          </div>
          {!busy && (displayMusic || displaySfx) && (
            <p className="text-[12px] leading-relaxed text-[var(--text-secondary)]">
              {displayMusic && "普通短剧按情绪选曲，每集以 2–3 首为主，片长或可用曲目有限时可能更少。"}
              {displaySfx && "只新增烘托剧情或人物心理的设计音效，不加拟音或环境声。"}
            </p>
          )}
          {displayMusic && !busy && (
            <div className="min-w-0 pt-1.5">
              <WorkspaceScriptField id="score-script" binding={workspace.scriptBinding} locked={configLocked || !projectId} />
            </div>
          )}
        </div>
      </StudioGlassCard>

      <StudioGlassCard role="region" aria-labelledby="score-sources-title" className="min-w-0 space-y-3 px-5 py-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 id="score-sources-title" className="text-[15px] font-semibold">素材与模型</h2>
          <div className="flex flex-wrap items-center gap-2">
            <Button size="xs" variant="subtle" onClick={() => setActiveView("assets")}>
              素材与模板 <ChevronRight aria-hidden className="size-3.5" />
            </Button>
            <Button size="xs" variant="subtle" onClick={() => {
              setEnvPathsExpanded(true);
              setActiveView("environment");
            }}>
              环境与高级 <ChevronRight aria-hidden className="size-3.5" />
            </Button>
          </div>
        </div>
        <dl className="grid grid-cols-[repeat(auto-fit,minmax(min(100%,10rem),1fr))] gap-2">
          {sources.map(({ label, value, skipped, description }) => (
            <div key={label} className="min-w-0 rounded-[16px] bg-[var(--surface-subtle)] px-3 py-2">
              <dt className="text-[12px] font-medium text-[var(--text-secondary)]">{label}</dt>
              <dd data-selectable="true" className={cn("mt-0.5 text-[13px] [overflow-wrap:anywhere]", skipped && "text-[var(--text-muted)]")}>
                {skipped ? "本次跳过" : value}
              </dd>
              {description && <dd className="mt-0.5 text-[12px] leading-relaxed text-[var(--text-muted)]">{description}</dd>}
            </div>
          ))}
        </dl>
        {showSourceHint && (
          <p className="text-[12px] leading-relaxed text-[var(--text-secondary)]">
            {librarySourceHint(library)}{library && "可在「素材与模板」中调整。"}
          </p>
        )}
      </StudioGlassCard>

      <ScoreRun workspace={workspace} sourceName={sourceName} sourceMarks={taskMarks} />
    </div>
  );
}
