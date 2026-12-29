import { useEffect, useState } from "react";
import { Captions, Film, Minus, Plus, RotateCcw } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { StudioGlassCard } from "@/components/ui/studio-glass-card";
import {
  SUBTITLE_MODES, SUBTITLE_STATES, type CueList, type SubtitleEpisode, type SubtitleJob, type WriteStage,
} from "@/lib/subtitleWorkspace";
import type { SubtitleWorkspaceState } from "@/store/subtitleWorkspace";
import { useAppStore } from "@/store/appStore";
import { acknowledged } from "@/store/subtitleSaveLocks";

function canWriteTail(job: SubtitleJob, episode: SubtitleEpisode) {
  return job.kind !== "subtitles" && episode.status === "review" && !episode.result.endframe &&
    (episode.plan.endframe.freeze_duration !== undefined || (job.kind === "pipeline" && episode.result.subtitle));
}

// The progress line is transient. Both writes can publish a warning for the same
// episode, even when a later poll contains only progress for another episode.
function restoreWarnings(job: SubtitleJob) {
  return job.episodes.flatMap((item, index) => (["subtitle", "endframe"] as const).flatMap(stage => {
    if ((acknowledged(job, item) ?? item.result.save_unconfirmed)?.stage === stage) return [];
    const warning = item.result[stage]?.restore_warning?.trim();
    if (!warning) return [];
    const label = stage === "subtitle" ? "字幕" : "尾帧";
    const message = warning.includes("已保存") && warning.includes("勿重复写入")
      ? warning : `已保存，请勿重复写入。${warning}`;
    return [{ key: `${item.ep_key}:${stage}`, source: `${index + 1}. ${item.timeline_name} · ${label}`, message }];
  }));
}

function timeLabel(frame: number, fps: number) {
  const seconds = Math.max(0, frame / fps);
  return String(Math.floor(seconds / 60)).padStart(2, "0") + ":" + (seconds % 60).toFixed(2).padStart(5, "0");
}

function SubtitleReview({ job, episode, workspace }: {
  job: SubtitleJob; episode: SubtitleEpisode; workspace: SubtitleWorkspaceState;
}) {
  const [draft, setDraft] = useState<CueList>();
  const [edit, setEdit] = useState<{ index: number; value: string }>();
  const [flaggedOnly, setFlaggedOnly] = useState(false);
  const { fetch, run, updateJob, setError } = workspace;
  const { job_id } = job;
  const { ep_key, can_edit_subtitle, subtitle_writeback } = episode;

  useEffect(() => {
    if (!can_edit_subtitle) return;
    let active = true;
    void fetch<CueList>("cues", { job_id, episode: ep_key }).then((data) => {
      if (active) setDraft(data);
    }, (error) => { if (active) setError(String(error.message || error)); });
    return () => { active = false; };
  }, [ep_key, fetch, job_id, can_edit_subtitle, subtitle_writeback.writable_cues, setError]);

  const save = () => {
    if (!edit?.value.trim() || !draft) return;
    void run(async () => {
      const next = await fetch<CueList>("save_cue", {
        job_id, episode: ep_key,
        changes: { revision: draft.revision, edits: [{ cue_idx: edit.index, text: edit.value.trim() }] },
      });
      setDraft(next);
      setEdit(undefined);
      await updateJob(job_id);
    });
  };

  if (!draft || !can_edit_subtitle) return null;
  const cues = draft.cues.filter((cue) => !flaggedOnly || cue.flags.length);
  return <div className="space-y-2">
    <div className="flex items-center justify-between gap-2">
      <h3 className="flex items-center gap-2 text-[13px] font-semibold"><Captions className="size-4" /> 字幕审校</h3>
      <Button size="xs" aria-pressed={flaggedOnly} onClick={() => setFlaggedOnly((current) => !current)}>
        {flaggedOnly ? "显示全部" : "只看待复核"}
      </Button>
    </div>
    <div className="studio-scroll max-h-[280px] space-y-1.5 overflow-y-auto">
      {!cues.length && <p className="py-2 text-[13px] text-[var(--text-muted)]">{flaggedOnly ? "本集无复核标记。" : "本集没有可显示的字幕。"}</p>}
      {cues.map((cue) => {
        const active = edit?.index === cue.cue_idx;
        const blocked = workspace.busy || workspace.pending;
        return <div key={cue.cue_idx} className="space-y-1.5 rounded-[16px] bg-[var(--surface-subtle)] px-3 py-2">
          <div className="flex items-center justify-between gap-2">
            <span className="font-mono-code text-[11px] text-[var(--text-muted)]">
              {timeLabel(cue.start_frame, draft.fps)} – {timeLabel(cue.end_frame, draft.fps)}
            </span>
            {!active && <Button size="xs" variant="subtle" disabled={blocked} onClick={() => setEdit({ index: cue.cue_idx, value: cue.text })}>
              编辑字幕
            </Button>}
          </div>
          {active ? <div className="flex min-w-0 items-center gap-2">
            <Input aria-label="字幕文字" value={edit.value} disabled={blocked} onChange={(event) =>
              setEdit({ index: cue.cue_idx, value: event.currentTarget.value })} />
            <Button size="xs" disabled={blocked || !edit.value.trim()} onClick={save}>保存</Button>
            <Button size="xs" variant="subtle" disabled={blocked} onClick={() => setEdit(undefined)}>取消</Button>
          </div> : <p className="whitespace-pre-wrap break-words text-[13px] font-medium">{cue.text}</p>}
          {cue.flags.map((flag, index) => <div className="flex items-start gap-2 text-[12px]" key={flag.code + index}>
            <Badge className="shrink-0" tone={flag.level === "ERROR" ? "danger" : "warning"}>
              {flag.code === "SCRIPT_ADOPTED" ? "按剧本校正" : flag.code === "SCRIPT_DIFF" ? "剧本差异" : flag.level === "ERROR" ? "待修正" : "待复核"}
            </Badge>
            <div className="min-w-0 break-words text-[var(--text-secondary)]">
              {flag.detail || flag.message || flag.code}
              {flag.code !== "SCRIPT_ADOPTED" && flag.script_text && <p className="mt-0.5">剧本参考「{flag.script_text}」</p>}
            </div>
          </div>)}
        </div>;
      })}
    </div>
  </div>;
}

function TailReview({ job, episode, workspace, disabled }: {
  job: SubtitleJob; episode: SubtitleEpisode; workspace: SubtitleWorkspaceState; disabled: boolean;
}) {
  const [thumbnail, setThumbnail] = useState("");
  const tail = episode.plan.endframe;
  const { fetch, changeJob, setError } = workspace;
  const { job_id } = job;
  const { ep_key } = episode;
  const offset = tail.frame_offset ?? 0;
  useEffect(() => {
    setThumbnail("");
    if (!tail.thumbnail_ready || workspace.busy) return;
    let active = true;
    void fetch<{ image: string }>("thumb", { job_id, episode: ep_key }).then((data) => {
      if (active) setThumbnail(data.image);
    }, (error) => { if (active) setError(String(error.message || error)); });
    return () => { active = false; };
  }, [ep_key, fetch, job_id, offset, setError, tail.thumbnail_ready, workspace.busy]);

  if (tail.freeze_duration === undefined) return null;
  const adjustable = !disabled && episode.status === "review" && !episode.result.endframe;
  const adjust = (value: number) => changeJob("adjust_tail", { job_id, episode: ep_key, offset: value });
  return <div className="space-y-2">
    <h3 className="flex items-center gap-2 text-[13px] font-semibold"><Film className="size-4" /> 尾帧预览</h3>
    {thumbnail && <img src={thumbnail} alt="尾帧定格预览" className="max-h-[260px] max-w-full rounded-[16px] object-contain" />}
    <div className="flex flex-wrap items-center gap-2">
      <span className="text-[12px] text-[var(--text-secondary)]">定格 {tail.freeze_duration} 帧</span>
      <Button size="icon" aria-label="减少前移帧数" disabled={!adjustable || offset <= 0} onClick={() => adjust(offset - 1)}><Minus /></Button>
      <span className="text-[12px] tabular-nums">前移 {offset} 帧</span>
      <Button size="icon" aria-label="增加前移帧数" disabled={!adjustable || offset >= 300} onClick={() => adjust(offset + 1)}><Plus /></Button>
      {(tail.frame_probe?.recommended_offset ?? 0) > 0 && adjustable &&
        <Button size="xs" onClick={() => adjust(offset + (tail.frame_probe?.recommended_offset ?? 0))}>避开黑场</Button>}
      {thumbnail && adjustable && tail.frame_probe?.black_frame_warning &&
        <Button size="xs" onClick={() => changeJob("commit", {
          job_id, episodes: [ep_key], stage: "endframe", force: true,
        })}>确认当前画面并写入</Button>}
    </div>
    {!!tail.warnings?.length && <ul className="space-y-1 text-[12px] text-[var(--text-secondary)]">
      {tail.warnings.map((warning, index) => <li key={warning + index}>{warning}</li>)}
    </ul>}
  </div>;
}

export function SubtitleTailResults({ workspace, job }: { workspace: SubtitleWorkspaceState; job: SubtitleJob }) {
  const { runtime } = useAppStore();
  const [episodeId, setEpisodeId] = useState("");
  const disabled = workspace.busy || workspace.pending || workspace.writesBlocked || runtime.busy;
  const episode = job.episodes.find((item) => item.ep_key === episodeId) ?? job.episodes[0];
  const warnings = restoreWarnings(job);
  const unconfirmed = job.episodes.flatMap((item, index) => {
    const save = !acknowledged(job, item) && item.result.save_unconfirmed;
    return save ? [{ key: item.ep_key, source: `${index + 1}. ${item.timeline_name}`, save }] : [];
  });
  const reviewed = episode && acknowledged(job, episode);
  const pendingSave = reviewed?.evidence ?? episode?.result.save_unconfirmed;
  const locked = episode && workspace.blockedEpisodes.has(episode.ep_key);
  const savedSubtitle = pendingSave?.stage !== "subtitle" && episode?.result.subtitle;
  const savedTail = pendingSave?.stage !== "endframe" && episode?.result.endframe;
  const writable = job.episodes.filter(item => !workspace.blockedEpisodes.has(item.ep_key));
  const subtitleKeys = writable.filter((item) => item.can_commit_subtitle).map((item) => item.ep_key);
  const tailKeys = writable.filter((item) => canWriteTail(job, item)).map((item) => item.ep_key);
  const write = (stage: WriteStage, episodes: string[]) =>
    workspace.changeJob("commit", { job_id: job.job_id, episodes, stage });
  const mode = SUBTITLE_MODES.find((item) => item.value === job.kind)?.label;
  return <StudioGlassCard id="subtitle-tail-results" className="scroll-mt-3 space-y-4 px-5 py-4">
    <div className="flex flex-wrap items-start justify-between gap-3">
      <div>
        <h2 className="text-[15px] font-semibold">制作结果</h2>
        <p className="mt-1 text-[12px] text-[var(--text-muted)]">{job.project_name} · {mode}</p>
      </div>
      <div className="flex flex-wrap gap-2">
        {subtitleKeys.length > 0 && <Button size="sm" disabled={disabled} onClick={() => write("subtitle", subtitleKeys)}>写入可用字幕</Button>}
        {tailKeys.length > 0 && <Button size="sm" variant="primary" disabled={disabled} onClick={() => write("endframe", tailKeys)}>写入尾帧</Button>}
      </div>
    </div>
    {workspace.recent.length > 1 && <label className="flex min-w-0 flex-wrap items-center gap-2 text-[12px] text-[var(--text-secondary)]">
      最近任务
      <select className="max-w-full rounded-full border border-[var(--border-subtle)] bg-[var(--surface-subtle)] px-3 py-1.5"
        value={job.job_id} disabled={disabled} onChange={(event) => workspace.openJob(event.currentTarget.value)}>
        {workspace.recent.map((item) => <option key={item.job_id} value={item.job_id}>
          {item.project_name} · {SUBTITLE_MODES.find((option) => option.value === item.kind)?.label} · {item.created_at
            ? new Date(item.created_at * 1000).toLocaleString("zh-CN", { hour12: false })
            : item.job_id.slice(-6)}
        </option>)}
      </select>
    </label>}
    {unconfirmed.length > 0 && <div role="alert" aria-label="保存结果待人工确认" data-selectable="true"
      className="min-w-0 rounded-[16px] border border-[var(--status-danger-border)] bg-[var(--status-danger-bg)] px-3 py-2.5">
      <h3 className="text-[13px] font-semibold text-[var(--status-danger)]">保存结果待人工确认</h3>
      <p className="mt-1 text-[12.5px]">无法确认以下时间线是否保存成功。请在达芬奇中核对，勿重复写入。其他集仍可单独处理。</p>
      <ul className="studio-scroll mt-1 max-h-[180px] space-y-1.5 overflow-y-auto text-[12.5px] [overflow-wrap:anywhere]">
        {unconfirmed.map(({ key, source, save }) => <li key={key}>
          <span className="font-medium">{source} · {save.stage === "subtitle" ? "字幕" : "尾帧"}：</span>
          {save.timeline_name}{save.timeline_id && `（ID ${save.timeline_id}）`}
          {save.message && <p>{save.message}</p>}
        </li>)}
      </ul>
    </div>}
    {warnings.length > 0 && <div role="status" aria-label="写入后恢复提醒" data-selectable="true"
      className="min-w-0 rounded-[16px] border border-[var(--status-warning-border)] bg-[var(--status-warning-bg)] px-3 py-2.5">
      <h3 className="text-[13px] font-semibold text-[var(--status-warning)]">达芬奇未能完全恢复写入前的状态</h3>
      <ul className="studio-scroll mt-1 max-h-[180px] space-y-1.5 overflow-y-auto text-[12.5px] [overflow-wrap:anywhere]">
        {warnings.map(({ key, source, message }) => <li key={key}>
          <span className="font-medium">{source}：</span>{message}
        </li>)}
      </ul>
    </div>}
    <div className="studio-scroll max-h-[220px] space-y-1.5 overflow-y-auto">
      {job.episodes.map((item) => <Button key={item.ep_key} size="sm" aria-pressed={item === episode}
        material={item === episode ? "tinted" : "clear"} onClick={() => setEpisodeId(item.ep_key)}
        className="w-full min-w-0 px-3! [&>[data-glass-in]]:w-full">
        <span className="relative z-10 flex w-full min-w-0 items-center gap-2">
          <span data-timeline-name className="min-w-0 flex-1 truncate text-left">{item.timeline_name}</span>
          {Boolean(item.audit?.warn_count || item.audit?.error_count) && <Badge tone="warning" className="shrink-0">
            {(item.audit.warn_count ?? 0) + (item.audit.error_count ?? 0)} 项复核
          </Badge>}
          {acknowledged(job, item) ? <Badge className="shrink-0" tone="neutral">已核对终止</Badge> :
            workspace.blockedEpisodes.has(item.ep_key) ? <Badge className="shrink-0" tone="danger">待人工确认</Badge> :
            <Badge className="shrink-0" tone={item.status === "completed" ? "success" : item.status === "failed" ? "danger" : "neutral"}>
              {SUBTITLE_STATES[item.status] || item.status}
            </Badge>}
        </span>
      </Button>)}
    </div>
    {episode && <div key={job.job_id + "-" + episode.ep_key} className="space-y-4 border-t border-[var(--border-subtle)] pt-3">
      {episode.plan.subtitle?.script_review && <p className="text-[12px] text-[var(--text-secondary)]">
        {episode.plan.subtitle.script_review.episode
          ? `剧本第 ${episode.plan.subtitle.script_review.episode} 集 · ${episode.plan.subtitle.script_review.lines} 行对白 · 自动校正 ${episode.plan.subtitle.script_review.corrected} 条`
          : "仅听写 · 本集未使用剧本"}
        {episode.plan.subtitle.script_review.preserved > 0 && ` · 保留原字幕 ${episode.plan.subtitle.script_review.preserved} 条`}
      </p>}
      {episode.plan.subtitle?.warnings?.map((warning, i) =>
        <p key={i} className="break-words text-[12px] text-[var(--text-secondary)]">{warning}</p>)}
      {(savedSubtitle || savedTail) && <div className="space-y-1 text-[12px] text-[var(--text-secondary)]">
        {savedSubtitle && <p>已写入 {savedSubtitle.written_cues ?? 0} 条字幕 · {savedSubtitle.timeline_name || "媒体池「字幕创建」"}
          {savedSubtitle.review_markers !== undefined && ` · 时间线复核标记 ${savedSubtitle.review_markers} 个`}
        </p>}
        {savedTail && <p>尾帧已制作 · {savedTail.timeline_name || "媒体池「尾帧制作」"}</p>}
      </div>}
      {episode.error && episode.error !== pendingSave?.message && <p role="status" className="text-[12.5px] text-[var(--text-secondary)]">{episode.error}</p>}
      {reviewed && <p role="status" className="text-[12.5px] [overflow-wrap:anywhere]">
        {reviewed.stage === "subtitle" ? "字幕" : "尾帧"}已人工核对，本集已终止，仅供查阅。核对不判定保存是否成功，不会再次写入。
        目标 ID {reviewed.timeline_id} · {reviewed.acknowledged_at}
      </p>}
      {!locked && (episode.can_retry_endframe || ["failed", "cancelled"].includes(episode.status)) &&
        <Button size="xs" disabled={disabled} onClick={() => workspace.changeJob("retry", { job_id: job.job_id, episode: episode.ep_key })}>
          <RotateCcw className="size-3.5" /> {episode.can_retry_endframe ? "重试尾帧" : "重试本集"}
        </Button>}
      {!locked && <>
        <SubtitleReview job={job} episode={episode} workspace={workspace} />
        <TailReview job={job} episode={episode} workspace={workspace} disabled={disabled} />
      </>}
    </div>}
  </StudioGlassCard>;
}
