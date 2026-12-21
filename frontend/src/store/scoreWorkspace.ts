import { useCallback, useEffect, useRef, useState } from "react";
import { bridge } from "@/lib/bridge";
import { modelBlockReason, redactModelText } from "@/lib/modelApi";
import type { ScoreContext, ScoreJob, ScoreResponse, ScoreTimeline } from "@/lib/scoreWorkspace";
import { useAppStore } from "./appStore";
import { useWorkspaceScript } from "./workspaceScript";

interface MonitoredTask {
  job: ScoreJob;
  busy: boolean;
  logLines: string[];
}

const LOG_LINE_LIMIT = 5000;
const POLL_INTERVAL_MS = 750;

function shouldPoll(task: MonitoredTask | null) {
  return Boolean(task && (task.busy || task.job.has_more || task.job.state === "queued" || task.job.state === "running"));
}

function errorMessage(issue: unknown) {
  return issue instanceof Error ? issue.message : String(issue);
}

export function useScoreWorkspace(active: boolean, subtitleBusy: boolean) {
  const { ready, values, environment, runtime, modelApiSaving, modelApiDirty, verifyTaskModel } = useAppStore();
  const { installation, resolve_home, music_file, sfx_file, model_profile_file, analysis_mode } = values;
  const [overview, setOverview] = useState<ScoreContext | null>(null);
  const [knownTimelines, setKnownTimelines] = useState(() => new Map<string, ScoreTimeline[]>());
  const [timelineIds, selectTimelines] = useState<string[]>([]);
  const [includeMusic, setIncludeMusic] = useState(true);
  const [includeSfx, setIncludeSfx] = useState(true);
  const [task, setTask] = useState<MonitoredTask | null>(null);
  const [acting, setActing] = useState(false);
  const [refreshing, setRefreshing] = useState(false);
  const pending = acting || refreshing;
  const refreshSequence = useRef(0);
  const [stopping, setStopping] = useState(false);
  const [error, setError] = useState("");
  const [pollError, setPollError] = useState("");
  const [message, setMessage] = useState("");
  // null follows the current Resolve timeline. An empty array is a deliberate clear.
  const preferredTimelines = useRef<string[] | null>(null);
  const lastProject = useRef<string | null>(null);
  const latest = useRef<MonitoredTask | null>(null);
  const explicit = useRef(false);
  const sequence = useRef(Promise.resolve());

  const inOrder = useCallback(<T,>(work: () => Promise<T>) => {
    const next = sequence.current.then(work);
    sequence.current = next.then(() => undefined, () => undefined);
    return next;
  }, []);

  const record = useCallback((response: ScoreResponse<ScoreJob | null>, reset = false) => {
    if (!response.ok || !response.data) return;
    const next = response.data;
    const current = latest.current;
    const keep = !reset && current?.job.job_id === next.job_id ? current.logLines : [];
    const lines = next.log_lines.map((line) => redactModelText(line));
    const logLines = lines.length ? [...keep, ...lines].slice(-LOG_LINE_LIMIT) : keep;
    const snapshot = { job: { ...next, log_lines: lines }, busy: response.busy, logLines };
    latest.current = snapshot;
    setTask(snapshot);
    setPollError("");
  }, []);

  const readTask = useCallback(async (id?: string) => {
    const current = latest.current;
    const after = current && current.job.job_id === id ? current.job.next_after : 0;
    const payload = id ? { job_id: id, after } : undefined;
    const response = await bridge.score_workspace_request("status", payload);
    if (!response.ok) {
      if (id && after > 0 && /日志位置|日志游标/.test(response.error)) {
        const rewind = await bridge.score_workspace_request("status", { job_id: id, after: 0 });
        if (!rewind.ok) throw new Error(rewind.error);
        record(rewind, true);
        return;
      }
      throw new Error(response.error);
    }
    record(response);
  }, [record]);

  const run = useCallback(async (action: () => Promise<void>) => {
    if (explicit.current) return;
    explicit.current = true;
    setActing(true);
    setError("");
    try {
      await inOrder(action);
    } catch (issue) {
      setError(redactModelText(errorMessage(issue)));
    } finally {
      explicit.current = false;
      setActing(false);
    }
  }, [inOrder]);

  // Discover an already-running worker before taking any new action. This also
  // restores monitoring if the WebView reloads while the worker is still alive.
  useEffect(() => {
    if (!ready) return;
    void inOrder(() => readTask()).catch(() => {
      // A missing bridge or an unavailable Resolve installation is reported
      // by Refresh when this workspace is opened.
    });
  }, [ready, inOrder, readTask]);

  const otherBusy = runtime.busy || subtitleBusy;
  const readContext = useCallback(async (request: number) => {
    if (request !== refreshSequence.current || shouldPoll(latest.current)) return;
    const response = await bridge.score_workspace_request("context", { installation, resolve_home });
    if (request !== refreshSequence.current) return;
    if (!response.ok) {
      if (response.active_job_id) {
        await readTask(response.active_job_id);
        return;
      }
      setOverview(null);
      throw new Error(response.error);
    }
    const next = response.data;
    const oldProject = lastProject.current;
    const preferred = oldProject === next.project_id ? preferredTimelines.current : null;
    const preferredIds = new Set(preferred);
    const surviving = next.timelines.filter(({ id }) => preferredIds.has(id)).map(({ id }) => id);
    if (preferred !== null) {
      // Losing the last explicit selection must not target a different (possibly output) timeline.
      preferredTimelines.current = surviving;
      selectTimelines(surviving);
      if (surviving.length < preferred.length) {
        setMessage("部分已选时间线已不在工程中，请核对当前选择。");
      }
    } else {
      preferredTimelines.current = null;
      const current = next.current_timeline;
      selectTimelines(current && next.timelines.some(({ id }) => id === current) ? [current] : []);
    }
    if (oldProject && next.project_id && oldProject !== next.project_id) {
      setMessage("达芬奇工程已切换，时间线列表已更新。");
    }
    lastProject.current = next.project_id;
    setOverview(next);
    const id = next.project_id;
    if (id) {
      setKnownTimelines((current) => {
        // Keep identities already seen in this project so an in-session move,
        // rename or deletion does not change how a previous task is identified.
        const previous = current.get(id) ?? [];
        const seen = new Set(previous.map(({ id, name }) => JSON.stringify([id, name])));
        const added = next.timelines.filter(({ id, name }) => !seen.has(JSON.stringify([id, name])));
        return added.length ? new Map(current).set(id, [...previous, ...added]) : current;
      });
    }
  }, [installation, readTask, resolve_home]);

  const refresh = useCallback(async () => {
    if (otherBusy || shouldPoll(latest.current)) return;
    const request = ++refreshSequence.current;
    setRefreshing(true);
    setMessage("");
    setError("");
    try {
      // A path change or re-entry may queue a newer read while Resolve is still responding.
      await inOrder(() => readContext(request));
    } catch (issue) {
      if (request === refreshSequence.current) {
        setOverview(null);
        setError(errorMessage(issue));
      }
    } finally {
      if (request === refreshSequence.current) setRefreshing(false);
    }
  }, [otherBusy, inOrder, readContext]);

  const running = task?.job.state === "queued" || task?.job.state === "running";
  const busy = Boolean(task?.busy || running);
  const monitoring = shouldPoll(task);
  const jobId = task?.job.job_id;
  useEffect(() => {
    if (ready && active && !otherBusy && !monitoring) void refresh();
  }, [ready, active, otherBusy, monitoring, refresh]);
  useEffect(() => {
    if (!ready || !jobId || !monitoring) return;
    let stopped = false;
    let timer: number;
    async function poll() {
      try {
        await inOrder(async () => {
          if (!stopped && latest.current?.job.job_id === jobId && shouldPoll(latest.current)) await readTask(jobId);
        });
      } catch (issue) {
        if (!stopped) setPollError(`读取任务状态失败，正在重试。${errorMessage(issue)}`);
      }
      if (!stopped && latest.current?.job.job_id === jobId && shouldPoll(latest.current)) {
        timer = window.setTimeout(poll, latest.current?.job.has_more ? 40 : POLL_INTERVAL_MS);
      }
    }
    timer = window.setTimeout(poll, 180);
    return () => {
      stopped = true;
      window.clearTimeout(timer);
    };
  }, [ready, jobId, monitoring, inOrder, readTask]);

  const setTimelineIds = useCallback((ids: string[]) => {
    preferredTimelines.current = ids;
    selectTimelines(ids);
  }, []);

  const projectId = overview?.project_id;
  // On re-entry, confirm the current project before restoring a remembered path.
  useEffect(() => {
    if (active && !otherBusy) return;
    ++refreshSequence.current;
    setOverview(null);
    setRefreshing(false);
  }, [active, otherBusy]);
  const scriptBinding = useWorkspaceScript("score", active && !otherBusy ? overview : null,
    pending || busy || otherBusy || !includeMusic);
  const { path: script, setPath: setScript, pick: pickScript, revision: scriptRevision } = scriptBinding;

  const hasMode = includeMusic || includeSfx;
  const modelIssue = modelBlockReason(environment.modelApi, analysis_mode);
  const canStart = Boolean(active && ready && projectId && timelineIds.length > 0 && hasMode && !otherBusy &&
    !monitoring && !pending && !modelApiSaving && !modelApiDirty && !modelIssue && (!includeMusic || !scriptBinding.blocked));
  const start = useCallback(() => {
    if (!canStart || !projectId) return;
    const revision = scriptRevision.current;
    return run(async () => {
      if (latest.current?.busy) return;
      await verifyTaskModel();
      if (revision !== scriptRevision.current) return;
      const selected = new Set(timelineIds);
      const timelineNames = Object.fromEntries(overview?.timelines
        .filter(({ id }) => selected.has(id)).map(({ id, name }) => [id, name]) ?? []);
      const response = await bridge.score_workspace_request("start", {
        installation,
        resolve_home,
        project_id: projectId,
        timeline_ids: timelineIds,
        timeline_names: timelineNames,
        include_music: includeMusic,
        include_sfx: includeSfx,
        analysis_mode,
        ...(includeMusic && script.trim() ? { script: script.trim() } : {}),
        music_file: music_file.trim() || undefined,
        sfx_file: sfx_file.trim() || undefined,
        model_profile_file: model_profile_file.trim() || undefined,
      });
      if (!response.ok) {
        if (response.active_job_id) await readTask(response.active_job_id);
        throw new Error(response.error);
      }
      preferredTimelines.current = timelineIds;
      record(response);
    });
  }, [analysis_mode, canStart, includeMusic, includeSfx, installation, model_profile_file, music_file, overview,
    projectId, readTask, record, resolve_home, run, script, scriptRevision, sfx_file, timelineIds, verifyTaskModel]);

  const cancel = useCallback(async () => {
    if (!jobId || !running || task.job.cancel_requested || explicit.current) return;
    setStopping(true);
    try {
      await run(async () => {
        const current = latest.current?.job;
        if (!current || current.job_id !== jobId || current.cancel_requested ||
            (current.state !== "queued" && current.state !== "running")) return;
        const response = await bridge.score_workspace_request("cancel", { job_id: jobId, after: current.next_after });
        if (!response.ok) throw new Error(response.error);
        record(response);
      });
    } finally {
      setStopping(false);
    }
  }, [jobId, record, run, running, task]);

  let blockedReason = "";
  if (runtime.busy) blockedReason = "剪辑任务正在运行。";
  else if (subtitleBusy) blockedReason = "字幕尾帧任务正在运行。";
  else if (busy) blockedReason = "配乐音效任务正在运行。";
  else if (modelApiSaving) blockedReason = "正在保存模型设置，请稍候。";
  else if (modelApiDirty) blockedReason = "请先保存或撤销模型设置。";
  else if (modelIssue) blockedReason = modelIssue;
  else if (!pending && !projectId) blockedReason = "打开达芬奇工程后刷新时间线。";
  else if (!pending && timelineIds.length === 0) blockedReason = "请至少选择一条时间线。";
  else if (!pending && !hasMode) blockedReason = "请勾选「配乐」或「音效」。";
  else if (includeMusic && scriptBinding.blocked) blockedReason = scriptBinding.error ? "请核对或清空多集剧本。" : "正在核对剧本。";

  return {
    overview, knownTimelines, timelineIds, setTimelineIds, includeMusic, setIncludeMusic, includeSfx, setIncludeSfx,
    script, setScript, pickScript, scriptBinding,
    job: task?.job ?? null, logLines: task?.logLines ?? [],
    busy, pending, stopping, error: error || pollError, message, blockedReason, canStart, refresh, start, cancel,
  };
}

export type ScoreWorkspaceState = ReturnType<typeof useScoreWorkspace>;
