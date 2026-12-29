import { useEffect, useRef, useState } from "react";
import { Captions, Check, Film, Loader2, Play, RefreshCw, Square } from "lucide-react";
import { GlassButtonGroup, GlassButtonGroupItem } from "@/components/liquid-glass/glass-button-group";
import { GlassSelect } from "@/components/liquid-glass/glass-select";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { SegmentedControl } from "@/components/ui/segmented-control";
import { StudioGlassCard } from "@/components/ui/studio-glass-card";
import { Switch } from "@/components/ui/switch";
import { WorkspaceScriptField } from "@/components/ui/workspace-script-field";
import { bridge } from "@/lib/bridge";
import { scoreSourceMarks } from "@/lib/scoreWorkspace";
import {
  SUBTITLE_MODES, SUBTITLE_STATES, type SaveLock, type SubtitleJob, type WorkspaceForm,
} from "@/lib/subtitleWorkspace";
import { acknowledged, lockKey, matchesPending } from "@/store/subtitleSaveLocks";
import { useAppStore } from "@/store/appStore";
import type { SubtitleWorkspaceState } from "@/store/subtitleWorkspace";
import { SubtitleTailResults } from "@/views/SubtitleTailResults";

function needsMapping(workspace: SubtitleWorkspaceState) {
  const { form, timelines } = workspace;
  return form.mode !== "endframe" && form.script && timelines.some((id) =>
    !(form.mapping[id] ?? form.script?.mapping[id]));
}

function canStart(workspace: SubtitleWorkspaceState, editBusy: boolean) {
  return !editBusy && !workspace.busy && !workspace.pending && !workspace.writesBlocked && workspace.catalogReady &&
    workspace.overview?.project_id && workspace.timelines.length > 0 && workspace.timelines.length <= 250 &&
    !workspace.autoWriteBlocked && !workspace.trackBlocked && !needsMapping(workspace) &&
    (workspace.form.mode === "endframe" || (!workspace.scriptBinding.blocked &&
      (!workspace.form.scriptPath.trim() || workspace.form.script)));
}

function TailPath({ label, value, placeholder, disabled, onChange }: {
  label: string;
  value: string;
  placeholder: string;
  disabled: boolean;
  onChange: (value: string) => void;
}) {
  return (
    <div className="min-w-0 space-y-2">
      <label htmlFor="workspace-tail_template" className="text-[13px] font-medium">{label}</label>
      <div className="flex min-w-0 items-center gap-2">
        <div className="min-w-0 flex-1">
          <Input id="workspace-tail_template" aria-label={label} value={value} clearable clearLabel="清空路径"
            leadingIcon={<Film className="size-4" />} disabled={disabled} placeholder={placeholder} onValueChange={onChange} />
        </div>
        <Button size="sm" className="shrink-0" aria-label={"选择" + label} disabled={disabled} onClick={async () => {
          const result = await bridge.pick_path("tail_template", "file", value);
          if (result.ok && result.path) {
            onChange(result.path);
          }
        }}>
          <Film className="size-4" /> 选择
        </Button>
      </div>
    </div>
  );
}

export function SubtitleTailView({ workspace, scoreBusy }: { workspace: SubtitleWorkspaceState; scoreBusy: boolean }) {
  const { runtime, activity } = useAppStore();
  const { overview, form, setForm, timelines, setTimelines, job } = workspace;
  const [confirmation, setConfirmation] = useState<{ lock: SaveLock; checked: boolean }>();
  const activeConfirmation = useRef<typeof confirmation>(undefined);
  const cancelConfirmation = () => {
    activeConfirmation.current = undefined;
    setConfirmation(undefined);
  };
  useEffect(() => {
    activeConfirmation.current = confirmation;
    return () => { activeConfirmation.current = undefined; };
  }, [confirmation]);
  useEffect(cancelConfirmation, [workspace.saveLocks, workspace.catalogReady, job?.job_id]);
  const visibleLocks = workspace.saveLocks.filter(lock =>
    lock.project_id === overview?.project_id || lock.project_id === job?.project_id || lock.job_id === job?.job_id);
  const refreshLocked = runtime.busy || scoreBusy || workspace.busy || workspace.pending ||
    activity.score !== "idle" || !!activity.submitting;
  const disabled = refreshLocked || !workspace.catalogReady;
  const includesSubtitles = form.mode !== "endframe";
  const includesTail = form.mode !== "subtitles";
  const originalIds = overview?.timelines.filter((row) => !row.kit_output).map((row) => row.id) ?? [];
  const { availableTracks, showOutputs, setShowOutputs } = workspace;
  const marks = scoreSourceMarks(overview?.timelines ?? []);
  const presets = [...new Set([overview?.fallback, ...(overview?.presets ?? [])].filter((name): name is string => Boolean(name)))];

  const set = <Key extends keyof WorkspaceForm>(key: Key, value: WorkspaceForm[Key]) =>
    setForm((prior) => ({ ...prior, [key]: value }));

  return (
    <div className="mx-auto w-full max-w-[920px] space-y-4">
      <header className="flex flex-wrap items-start justify-between gap-3">
        <div className="space-y-1">
          <h1 className="text-[21px] font-semibold tracking-[-0.025em]">新建字幕尾帧</h1>
          <p className="text-[13px] text-[var(--text-secondary)]">为当前 DaVinci Resolve 工程的时间线制作字幕和尾帧。</p>
        </div>
        <Button size="sm" onClick={workspace.refresh} disabled={refreshLocked} aria-label="刷新时间线">
          <RefreshCw className="size-4" /> 刷新时间线
        </Button>
      </header>

      {workspace.error && <div role="alert" className="rounded-[18px] border border-[var(--border-subtle)] bg-[var(--surface-subtle)] px-4 py-3 text-sm">
        {workspace.error}
      </div>}
      {workspace.historyError && <div role="alert" className="flex flex-wrap items-center gap-2 text-[13px] [overflow-wrap:anywhere]">
        未能恢复最近任务。{workspace.historyError}
        <Button size="xs" disabled={workspace.pending} onClick={workspace.retryHistory}>重新读取任务</Button>
        {!job && !!workspace.recent.length && <select aria-label="打开其他最近任务" value="" disabled={refreshLocked}
          onChange={event => void workspace.openJob(event.currentTarget.value)}>
          <option value="" disabled>打开其他任务</option>
          {workspace.recent.map(item => <option key={item.job_id} value={item.job_id}>
            {item.project_name} · {item.job_id.slice(-6)}
          </option>)}
        </select>}
      </div>}

      <StudioGlassCard className="space-y-3 px-5 py-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="min-w-0">
            <h2 className="truncate text-[15px] font-semibold">{overview?.project_name || "当前达芬奇工程"}</h2>
            <p className="mt-1 text-[12px] text-[var(--text-muted)]">
              {overview ? "已选 " + timelines.length + " 条时间线" : workspace.pending ? "正在读取时间线…" : "打开工程后刷新时间线。"}
              {overview && (workspace.refreshing ? " · 正在核对工程" : !workspace.catalogReady && !refreshLocked ? " · 尚未核实，请刷新时间线" : "")}
            </p>
          </div>
          <SegmentedControl label="制作内容" options={SUBTITLE_MODES} value={form.mode} onChange={(mode) => set("mode", mode)} disabled={disabled} />
        </div>
        {workspace.catalogNotice && <p role="status" className="text-[12px] text-[var(--text-secondary)]">{workspace.catalogNotice}</p>}
        {timelines.length > 250 && <p role="alert" className="text-[12px]">每次最多制作 250 条时间线，请分批选择。</p>}
        {overview && (
          <div className="border-t border-[var(--border-subtle)] pt-3">
            <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Button size="xs" disabled={disabled || !originalIds.length} onClick={() => setTimelines(originalIds)}>全选源时间线</Button>
                <Button size="xs" variant="subtle" disabled={disabled || !timelines.length} onClick={() => setTimelines([])}>清空</Button>
              </div>
              {overview.timelines.some((row) => row.kit_output) &&
                <Button size="xs" variant="subtle" aria-pressed={showOutputs} onClick={() => setShowOutputs((show) => !show)}>
                  {showOutputs ? "隐藏工具生成的时间线" : "显示工具生成的时间线"}
                </Button>}
            </div>
            <div aria-label="时间线列表" className="studio-scroll max-h-[226px] space-y-1.5 overflow-y-auto">
              {!overview.timelines.length && <p className="py-3 text-[13px] text-[var(--text-muted)]">当前工程没有时间线。</p>}
              {overview.timelines.filter((row) => showOutputs || !row.kit_output || timelines.includes(row.id)).map((row) => {
                const selected = timelines.includes(row.id);
                const mark = marks.get(row.id);
                const scriptEpisode = form.mapping[row.id] ?? form.script?.mapping[row.id] ?? "";
                return (
                  <div key={row.id} className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1 rounded-[16px] bg-[var(--surface-subtle)] px-3 py-1.5">
                    <label className="flex min-w-0 flex-1 items-center gap-2.5 text-[13px]">
                      <input type="checkbox" className="size-4 shrink-0 accent-blue-500" checked={selected} disabled={disabled} onChange={(event) => {
                        const checked = event.currentTarget.checked;
                        setTimelines((ids) => checked ? [...ids, row.id] : ids.filter((id) => id !== row.id));
                      }} />
                      <span className="truncate" title={row.name}>{row.name}</span>
                      {mark && <span title={row.id} className="max-w-[45%] text-[11.5px] text-[var(--text-muted)] [overflow-wrap:anywhere]">ID {mark}</span>}
                      {row.id === overview.current_timeline && <Badge className="shrink-0">当前</Badge>}
                    </label>
                    {!!row.fps && <span className="text-[11.5px] tabular-nums text-[var(--text-muted)]">{row.fps} fps</span>}
                    {selected && includesSubtitles && form.script &&
                      <select aria-label={row.name + (mark ? " ID " + mark : "") + "的剧本集数"} value={scriptEpisode} disabled={disabled || workspace.scriptBinding.blocked}
                        className="max-w-[165px] rounded-full border border-[var(--border-subtle)] bg-[var(--surface-subtle)] px-2.5 py-1 text-[12px]"
                        onChange={(event) => {
                          const episode = event.currentTarget.value;
                          setForm((prior) => ({ ...prior, mapping: { ...prior.mapping, [row.id]: episode } }));
                        }}>
                        <option value="" disabled>配对剧本集数</option>
                        <option value="__transcribe">仅听写</option>
                        {form.script.episodes.map((episode) => <option value={episode.key} key={episode.key}>{episode.title}</option>)}
                      </select>}
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </StudioGlassCard>

      {(includesSubtitles || includesTail) && <StudioGlassCard className="space-y-4 px-5 py-4">
        {includesSubtitles && <>
          <WorkspaceScriptField id="workspace-script" binding={workspace.scriptBinding} locked={disabled} />
          {form.script && <p className="flex items-center gap-1.5 text-[12px] text-[var(--text-secondary)]">
            <Check className="size-3.5 text-[var(--status-success)]" /> 已读取 {form.script.episodes.length} 集剧本
            {needsMapping(workspace) && "，请配对未匹配的时间线。"}
          </p>}
          <div className="flex flex-wrap gap-x-4 gap-y-3">
            <GlassSelect label="对白音轨" disabled={disabled} value={form.track} onValueChange={(value) => set("track", value || "0")}
              className="min-w-[152px] flex-1 [&>button]:h-9 [&>button]:text-[13px]"
              options={[{ value: "0", label: "自动识别" },
                ...(workspace.manualUnavailable ? [{ value: form.track, label: "A" + form.track + " · 待核对" }] : []),
                ...availableTracks.map((track) => ({
                value: String(track.index), label: "A" + track.index + (track.name ? " · " + track.name : ""),
              }))]} />
            <GlassSelect label="字幕预设" disabled={disabled} value={form.preset || overview?.fallback || ""}
              onValueChange={(value) => set("preset", value || "")} className="min-w-[180px] flex-1 [&>button]:h-9 [&>button]:text-[13px]"
              options={presets.map((name) => ({ value: name, label: name }))} placeholder="默认字幕预设" />
          </div>
          {workspace.catalogReady && timelines.length > 0 && (workspace.detailsError
            ? <div role="alert" className="flex flex-wrap items-center gap-2 text-[12px] [overflow-wrap:anywhere]">
                {workspace.detailsError} 可改用自动识别，或刷新时间线。
                <Button size="xs" disabled={disabled} onClick={workspace.retryDetails}>重试读取音轨</Button>
              </div>
            : workspace.detailsPending
              ? <p role="status" className="text-[12px] text-[var(--text-muted)]">正在核对所选时间线的音轨…</p>
              : workspace.trackBlocked && <p role="alert" className="text-[12px]">部分所选时间线无法使用 A{form.track}，请重选对白音轨或改用自动识别。</p>)}
          <Switch checked={form.separateVoice} disabled={disabled} label="识别前分离人声" onCheckedChange={(next) => set("separateVoice", next)} />
        </>}
        {includesTail && <div className={includesSubtitles ? "space-y-3 border-t border-[var(--border-subtle)] pt-4" : "space-y-3"}>
          <TailPath label="尾帧模板（选填）" value={form.tailPath}
            placeholder="自动采用工程内尾帧或内置模板" disabled={disabled} onChange={(value) => set("tailPath", value)} />
          <div className="flex flex-wrap items-center justify-between gap-2">
            <label htmlFor="tail-preroll" className="text-[13px] font-medium">尾帧叠画提前（秒）</label>
            <Input id="tail-preroll" className="max-w-[106px]" type="number" min="0" max="5" step="0.04"
              value={form.preRoll} disabled={disabled} onChange={(event) => set("preRoll", event.currentTarget.value)} />
          </div>
        </div>}
        <div className="border-t border-[var(--border-subtle)] pt-3">
          <Switch checked={form.autoWrite} disabled={disabled} label="生成后自动写入"
            description="关闭时先查看草稿和预览。"
            onCheckedChange={(next) => set("autoWrite", next)} />
          {workspace.autoWriteBlocked && <p role="alert" className="mt-2 text-[12px] text-[var(--status-warning)]">
            所选时间线中有保存结果待人工确认的项目。请先在达芬奇中核对，或取消勾选相关时间线，再为其他集自动写入。
          </p>}
        </div>
      </StudioGlassCard>}

      {!!visibleLocks.length && <section aria-label="跨任务保存保护" className="space-y-2">
        <h2 className="text-[14px] font-semibold">保存结果待人工确认 · 相关时间线已暂停写入</h2>
        <div className="studio-scroll max-h-[320px] space-y-2 overflow-y-auto">
          {visibleLocks.map(lock => {
            const sameProject = lock.project_id === overview?.project_id;
            const original = workspace.liveSaveLocks.includes(lock)
              ? job?.episodes.find(item => matchesPending(lock, job, item)) : undefined;
            const label = (id: string) => sameProject && overview.timelines.find(row => row.id === id)?.name;
            const source = label(lock.source_timeline_id) || original?.timeline_name;
            const target = label(lock.timeline_id) || original?.result.save_unconfirmed?.timeline_name;
            const locked = disabled || workspace.writesBlocked;
            return <div key={lockKey(lock)} data-selectable="true"
              className="space-y-1 rounded-[16px] border border-[var(--status-warning-border)] bg-[var(--status-warning-bg)] px-3 py-2 text-[12.5px] [overflow-wrap:anywhere]">
              <p>原工程 {sameProject ? overview.project_name : original && job?.project_name}（ID {lock.project_id}） · {lock.stage === "subtitle" ? "字幕" : "尾帧"} · 原任务 {lock.job_id}</p>
              <p>源 {source}（ID {lock.source_timeline_id}） → 目标 {target}（ID {lock.timeline_id}）</p>
              {lock.related_timeline_ids?.map(id => <p key={id}>关联底片 {label(id)}（ID {id}）</p>)}
              {!original && <p>{lock.message}</p>}
              {!sameProject && <p>请切回原工程并刷新时间线后核对。</p>}
              {!original ? <Button size="xs" disabled={refreshLocked || workspace.writesBlocked}
                onClick={() => workspace.openJob(lock.job_id)}>打开原任务核对</Button> :
                confirmation?.lock === lock && sameProject ? <div role="group" aria-label="确认解除单条保护"
                  className="space-y-2" onKeyDown={event => { if (event.key === "Escape") cancelConfirmation(); }}>
                  <p>仅解除这一条保护，原任务本集将永久终止。此操作不会判定保存成功、重新写入或自动续写。</p>
                  <label className="flex items-center gap-2">
                    <input type="checkbox" checked={confirmation.checked} disabled={locked}
                      onChange={event => setConfirmation({ lock, checked: event.currentTarget.checked })} />
                    我已在达芬奇原工程中核对源时间线、目标时间线和保存状态
                  </label>
                  <div className="flex gap-2">
                    <Button size="xs" autoFocus onClick={cancelConfirmation}>取消</Button>
                    <Button size="xs" disabled={locked || !confirmation.checked} onClick={() => {
                      if (locked || !confirmation.checked || activeConfirmation.current !== confirmation) return;
                      cancelConfirmation();
                      void workspace.acknowledgeSave(lock, true);
                    }}>确认终止本集并解除此项保护</Button>
                  </div>
                </div> : <Button size="xs" disabled={locked || !sameProject}
                  onClick={() => setConfirmation({ lock, checked: false })}>人工核对保存状态</Button>}
            </div>;
          })}
        </div>
      </section>}
      {job && <SubtitleTailResults workspace={workspace} job={job} />}
    </div>
  );
}

export function SubtitleTailDock({ workspace, scoreBusy }: { workspace: SubtitleWorkspaceState; scoreBusy: boolean }) {
  const { runtime, activity } = useAppStore();
  const { job, form, busy, pending, stopping, overview, timelines } = workspace;
  const mode = SUBTITLE_MODES.find((option) => option.value === form.mode)?.label;
  const unconfirmed = job?.episodes.filter(episode => workspace.blockedEpisodes.has(episode.ep_key) && !acknowledged(job, episode)).length;
  const needsConfirmation = job?.status === "review" && !!unconfirmed;
  const status = needsConfirmation ? `${unconfirmed} 集待人工确认` : job && (SUBTITLE_STATES[job.status] ?? job.status);
  const message = needsConfirmation ? "请核对制作结果中标出的时间线，勿重复写入。" : workspace.message;
  const finished = job?.episodes.filter((episode) => ["review", "completed", "failed", "cancelled"].includes(episode.status)).length;
  const start = () => {
    if (!overview || !canStart(workspace, runtime.busy || scoreBusy)) return;
    const preRoll = form.mode === "subtitles" ? .88 : Number(form.preRoll);
    if (!Number.isFinite(preRoll) || preRoll < 0 || preRoll > 5) {
      workspace.setError("尾帧叠画提前量应为 0 到 5 秒。");
      return;
    }
    const mapping = Object.fromEntries(timelines.flatMap((id) => {
      const value = form.mapping[id] ?? form.script?.mapping[id];
      return value ? [[id, value === "__transcribe" ? null : value]] : [];
    }));
    const selected = new Set(timelines);
    const names = Object.fromEntries(overview.timelines.filter(row => selected.has(row.id)).map(row => [row.id, row.name]));
    if (Object.keys(names).length !== timelines.length) {
      workspace.setError("请刷新时间线后重新选择。");
      return;
    }
    void workspace.changeJob("start", {
      project_id: overview.project_id, timelines, kind: form.mode, auto_write: form.autoWrite,
      timeline_names: names, catalog_revision: overview.catalog_revision,
      script_id: form.mode === "endframe" ? undefined : form.script?.id,
      script_mapping: form.mode === "endframe" ? {} : mapping, dialogue_track: form.mode === "endframe" ? 0 : Number(form.track),
      preset: form.preset, vocal_separation: form.separateVoice, tail: form.tailPath.trim(), pre_roll_sec: preRoll,
    }).then((next?: SubtitleJob) => {
      if (next) {
        const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
        requestAnimationFrame(() => document.getElementById("subtitle-tail-results")?.scrollIntoView({ behavior: reduced ? "auto" : "smooth", block: "start" }));
      }
    });
  };

  return (
    <div className="pointer-events-none absolute inset-x-0 bottom-0 z-20 px-6 pb-4 pt-4">
      <StudioGlassCard surface="floating" className="pointer-events-auto mx-auto flex max-w-[920px] items-center justify-between gap-3 px-4 py-2.5">
        <div className="flex min-w-0 items-center gap-2.5" aria-live="polite">
          <Captions className="size-5 shrink-0 text-[var(--text-secondary)]" />
          <div className="min-w-0">
            <p className="truncate text-[13px] font-medium">
              {job ? status + " · " + finished + "/" + job.episodes.length + " 条时间线"
                : mode + " · 已选 " + timelines.length + " 条时间线"}
            </p>
            <p className="truncate text-[11.5px] text-[var(--text-muted)]">
              {runtime.busy ? "等待当前剪辑任务结束。" : activity.notice || (scoreBusy ? "等待当前配乐音效任务结束。" : workspace.recovering ? "正在核对运行中的任务…" : message || (form.autoWrite ? "生成后自动写入达芬奇。" : "生成草稿与预览。"))}
            </p>
          </div>
        </div>
        <GlassButtonGroup size="md" material="clear" aria-label="字幕尾帧制作操作">
          <GlassButtonGroupItem disabled={!busy || pending || stopping || workspace.recovering} onClick={workspace.cancel}>
            {stopping ? <Loader2 aria-hidden className="animate-spin" /> : <Square aria-hidden />}
            {stopping ? "正在停止" : "安全停止"}
          </GlassButtonGroupItem>
          <GlassButtonGroupItem disabled={!canStart(workspace, runtime.busy || scoreBusy)} onClick={start}
            className="min-w-[112px] bg-[var(--action-primary-bg)] text-[var(--action-primary-fg)]">
            {busy ? <Loader2 aria-hidden className="animate-spin" /> : <Play aria-hidden className="fill-current" />}
            {busy ? "制作中…" : "开始制作"}
          </GlassButtonGroupItem>
        </GlassButtonGroup>
      </StudioGlassCard>
    </div>
  );
}
