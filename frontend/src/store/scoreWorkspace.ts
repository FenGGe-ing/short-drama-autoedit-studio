import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { bridge } from "@/lib/bridge";
import { modelBlockReason, redactModelText } from "@/lib/modelApi";
import type { ScoreContext, ScoreJob, ScoreResponse, ScoreTimeline } from "@/lib/scoreWorkspace";
import { reconcileCatalog } from "@/lib/timelineCatalog";
import { useAppStore } from "./appStore";
import { useWorkspaceScript } from "./workspaceScript";

interface MonitoredTask {
  job: ScoreJob;
  busy: boolean;
  logLines: string[];
}

type StatusIssue = { message: string; blocking: boolean; jobId?: string };

const LOG_LINE_LIMIT = 5000;
const POLL_INTERVAL_MS = 750;

function isRunning(task: MonitoredTask | null) {
  return Boolean(task && (task.busy || task.job.state === "queued" || task.job.state === "running"));
}

function shouldPoll(task: MonitoredTask | null) {
  return isRunning(task) || !!task?.job.has_more;
}

function errorMessage(issue: unknown) {
  return issue instanceof Error ? issue.message : String(issue);
}

export function useScoreWorkspace(active: boolean) {
  const { ready, values, environment, runtime, modelApiSaving, modelApiDirty, verifyTaskModel, activity } = useAppStore();
  const { readCatalog, submit, maySend, setScore } = activity;
  const { installation, resolve_home, music_file, sfx_file, model_profile_file, analysis_mode } = values;
  const [overview, setOverview] = useState<ScoreContext | null>(null);
  const [knownTimelines, setKnownTimelines] = useState(() => new Map<string, ScoreTimeline[]>());
  const [timelineIds, selectTimelines] = useState<string[]>([]);
  const [includeMusic, setIncludeMusic] = useState(true);
  const [includeSfx, setIncludeSfx] = useState(true);
  const [task, setTask] = useState<MonitoredTask | null>(null);
  const [acting, setActing] = useState(false);
  const [refreshing, setRefreshing] = useState(false);
  const [verified, setVerified] = useState(false);
  const [catalogError, setCatalogError] = useState("");
  const pending = acting || refreshing;
  const refreshSequence = useRef(0);
  const [stopping, setStopping] = useState(false);
  const [error, setError] = useState("");
  const [pollError, setPollError] = useState("");
  const [statusIssue, setStatusIssue] = useState<StatusIssue | null>(null);
  const [checked, setChecked] = useState(false);
  const [checking, setChecking] = useState(false);
  const [message, setMessage] = useState("");
  const preferredTimelines = useRef<string[]>([]);
  const lastProject = useRef<string | null>(null);
  const latest = useRef<MonitoredTask | null>(null);
  const explicit = useRef(false);
  const sequence = useRef(Promise.resolve());
  const statusRequest = useRef<Promise<void> | null>(null);
  const issueRef = useRef<StatusIssue | null>(null);
  const unconfirmedStart = useRef(false);

  const inOrder = useCallback(<T,>(work: () => Promise<T>) => {
    const next = sequence.current.then(work);
    sequence.current = next.then(() => undefined, () => undefined);
    return next;
  }, []);

  const reportStatus = useCallback((issue: StatusIssue | null) => {
    issueRef.current = issue;
    // Hand the submission lock to the worker before the next React render.
    setScore(issue?.blocking ? "unknown" : isRunning(latest.current) ? "running" : "idle");
    setStatusIssue(issue);
  }, [setScore]);

  const record = useCallback((response: ScoreResponse<ScoreJob | null>, reset = false) => {
    if (!response.ok || !response.data) return;
    const next = response.data;
    const current = latest.current;
    const keep = !reset && current?.job.job_id === next.job_id ? current.logLines : [];
    const lines = next.log_lines.map((line) => redactModelText(line));
    const logLines = lines.length ? [...keep, ...lines].slice(-LOG_LINE_LIMIT) : keep;
    const snapshot = { job: { ...next, log_lines: lines }, busy: response.busy, logLines };
    unconfirmedStart.current = false;
    latest.current = snapshot;
    setTask(snapshot);
    reportStatus(null);
    setPollError("");
  }, [reportStatus]);

  const unavailable = useCallback((response: ScoreResponse<unknown>, id?: string) => {
    const previous = issueRef.current;
    const message = (!response.ok && response.error) || "工作台暂时无法确认配乐音效任务状态。";
    reportStatus({
      message: redactModelText(message),
      blocking: Boolean(response.busy || response.status_unknown || response.active_job_id ||
        previous?.blocking || isRunning(latest.current)),
      jobId: response.active_job_id || id,
    });
  }, [reportStatus]);

  const readTask = useCallback(async (id?: string) => {
    let historyError = "";
    try {
      const current = latest.current;
      const after = current && current.job.job_id === id ? current.job.next_after : 0;
      let response = await bridge.score_workspace_request("status", id ? { job_id: id, after } : undefined);
      let reset = !id;
      if (id && !response.ok && !response.status_unknown && after > 0 && /日志位置|日志游标/.test(response.error)) {
        response = await bridge.score_workspace_request("status", { job_id: id, after: 0 });
        reset = true;
      }
      // A failed historical lookup cannot prove the worker is idle. Ask the registry
      // independently, and never replace a newer worker with a stale snapshot.
      if (id && !response.status_unknown && (((!response.ok || !response.data) && !response.busy && !response.active_job_id) ||
          (response.active_job_id && response.active_job_id !== id))) {
        if (!response.ok || !response.data) historyError = response.ok ? "未找到上次配乐音效任务。" : response.error;
        response = await bridge.score_workspace_request("status");
        reset = true;
      }
      if (!response.ok || response.status_unknown || (!response.data && (response.busy || response.active_job_id))) {
        if (historyError) setPollError(redactModelText(historyError));
        unavailable(response, id);
        return;
      }
      if (response.data) {
        if ((response.active_job_id && response.active_job_id !== response.data.job_id) ||
            (!reset && response.data.job_id !== id)) {
          reportStatus({ message: "任务编号已变化，正在重新核对。", blocking: true });
          return;
        }
        record(response, reset);
        return;
      }
      if (isRunning(current)) {
        latest.current = null;
        setTask(null);
      } else if (current?.job.has_more) {
        // The registry is idle. Keep a completed result even if its log was removed.
        latest.current = { ...current, job: { ...current.job, has_more: false } };
        setTask(latest.current);
      }
      reportStatus(null);
      setPollError(unconfirmedStart.current ? "上次提交未获确认，当前没有运行中的配乐音效任务。请手动重试。" : redactModelText(historyError));
      unconfirmedStart.current = false;
    } catch (issue) {
      if (historyError) setPollError(redactModelText(historyError));
      reportStatus({ message: redactModelText(errorMessage(issue)), blocking: true, jobId: id });
    }
  }, [record, reportStatus, unavailable]);

  // Startup, scheduled polling and manual retry all share one in-flight read.
  const retryStatus = useCallback(() => {
    if (statusRequest.current) return statusRequest.current;
    setChecking(true);
    const request = inOrder(() => {
      const task = latest.current;
      const id = issueRef.current ? issueRef.current.jobId : shouldPoll(task) ? task?.job.job_id : undefined;
      return readTask(id);
    }).finally(() => {
      statusRequest.current = null;
      setChecking(false);
    });
    statusRequest.current = request;
    return request;
  }, [inOrder, readTask]);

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

  useLayoutEffect(() => {
    setScore("checking");
    if (!ready) {
      setChecked(false);
      return;
    }
    let cancelled = false;
    void retryStatus().then(() => { if (!cancelled) setChecked(true); });
    return () => { cancelled = true; };
  }, [ready, retryStatus, setScore]);

  const otherBusy = runtime.busy || activity.subtitle !== "idle" || (activity.submitting !== null && activity.submitting !== "score");
  const readContext = useCallback(async (request: number, refresh: boolean) => {
    if (request !== refreshSequence.current || shouldPoll(latest.current) || issueRef.current?.blocking) return;
    const response = await readCatalog(() =>
      bridge.score_workspace_request("context", { installation, resolve_home, refresh }));
    if (response.status_unknown || (!response.ok && (response.busy || response.active_job_id))) {
      // A discarded catalog can still signal a live worker. Recheck status before allowing writes.
      unavailable(response);
      return;
    }
    if (request !== refreshSequence.current) return;
    if (!response.ok) throw new Error(response.error);
    const next = response.data;
    const { selected, notice } = reconcileCatalog(next, lastProject.current, preferredTimelines.current);
    preferredTimelines.current = selected;
    selectTimelines(selected);
    setMessage(notice);
    lastProject.current = next.project_id;
    setOverview(next);
    setVerified(true);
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
  }, [installation, readCatalog, resolve_home, unavailable]);

  const refreshContext = useCallback(async (force: boolean) => {
    if (!active || !ready || !checked || otherBusy || shouldPoll(latest.current) || issueRef.current?.blocking) return;
    const request = ++refreshSequence.current;
    setVerified(false);
    setRefreshing(true);
    setCatalogError("");
    if (force) {
      setError("");
      setPollError("");
    }
    try {
      await readContext(request, force);
    } catch (issue) {
      if (request === refreshSequence.current) {
        setCatalogError(redactModelText(errorMessage(issue)));
      }
    } finally {
      if (request === refreshSequence.current) setRefreshing(false);
    }
  }, [active, ready, checked, otherBusy, readContext]);
  const refresh = useCallback(() => refreshContext(true), [refreshContext]);

  const running = task?.job.state === "queued" || task?.job.state === "running";
  const uncertain = !!statusIssue?.blocking;
  const busy = isRunning(task) || uncertain;
  const monitoring = shouldPoll(task) || uncertain;
  const jobId = task?.job.job_id;
  useLayoutEffect(() => {
    setVerified(false);
    setRefreshing(false);
    if (checked && !monitoring) void refreshContext(false);
    return () => { ++refreshSequence.current; };
  }, [checked, monitoring, refreshContext]);
  useEffect(() => {
    if (!ready || !checked || !monitoring) return;
    let stopped = false;
    let timer: number;
    async function poll() {
      await retryStatus();
      if (!stopped && (issueRef.current?.blocking || shouldPoll(latest.current))) {
        const fast = !issueRef.current && latest.current?.job.has_more;
        timer = window.setTimeout(poll, fast ? 40 : POLL_INTERVAL_MS);
      }
    }
    timer = window.setTimeout(poll, 180);
    return () => {
      stopped = true;
      window.clearTimeout(timer);
    };
  }, [ready, checked, monitoring, retryStatus]);

  const setTimelineIds = useCallback((ids: string[]) => {
    preferredTimelines.current = ids;
    selectTimelines(ids);
  }, []);

  const projectId = overview?.project_id;
  const catalogReady = active && ready && checked && !otherBusy && !monitoring && verified;
  const scriptBinding = useWorkspaceScript("score", overview,
    pending || busy || otherBusy || !includeMusic, undefined, catalogReady);
  const { path: script, setPath: setScript, pick: pickScript, revision: scriptRevision } = scriptBinding;

  const hasMode = includeMusic || includeSfx;
  const modelIssue = modelBlockReason(environment.modelApi, analysis_mode);
  const canStart = Boolean(!activity.blocked && catalogReady && projectId && timelineIds.length > 0 && hasMode &&
    !pending && !modelApiSaving && !modelApiDirty && !modelIssue && (!includeMusic || !scriptBinding.blocked));
  const start = useCallback(() => {
    if (!canStart || !projectId) return;
    const revision = scriptRevision.current;
    const catalogRequest = refreshSequence.current;
    return submit("score", () => run(async () => {
      if (isRunning(latest.current) || issueRef.current?.blocking) return;
      await verifyTaskModel();
      if (!maySend() || revision !== scriptRevision.current || catalogRequest !== refreshSequence.current) return;
      const selected = new Set(timelineIds);
      const timelineNames = Object.fromEntries(overview?.timelines
        .filter(({ id }) => selected.has(id)).map(({ id, name }) => [id, name]) ?? []);
      if (timelineIds.length !== Object.keys(timelineNames).length) throw new Error("请刷新时间线后重新选择。");
      const payload = {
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
      };
      let response: ScoreResponse<ScoreJob>;
      try {
        response = await bridge.score_workspace_request("start", payload);
      } catch (issue) {
        // The host may already have accepted the write. Discover it, never replay it.
        unconfirmedStart.current = true;
        reportStatus({ message: redactModelText(errorMessage(issue)), blocking: true });
        return;
      }
      if (response.status_unknown || (!response.ok && (response.busy || response.active_job_id))) {
        setError("未能启动本次任务，待空闲后请手动重试。");
        unavailable(response);
        return;
      }
      if (!response.ok) throw new Error(response.error);
      preferredTimelines.current = timelineIds;
      record(response);
      if (catalogRequest === refreshSequence.current && !shouldPoll(latest.current)) void refreshContext(false);
    }));
  }, [analysis_mode, canStart, includeMusic, includeSfx, installation, model_profile_file, music_file, overview,
    projectId, submit, maySend, unavailable, reportStatus, record, refreshContext, resolve_home, run, script, scriptRevision, sfx_file, timelineIds, verifyTaskModel]);

  const cancel = useCallback(async () => {
    if (!jobId || !running || task.job.cancel_requested || explicit.current || issueRef.current?.blocking) return;
    setStopping(true);
    try {
      await run(async () => {
        const current = latest.current?.job;
        if (issueRef.current?.blocking || !current || current.job_id !== jobId || current.cancel_requested ||
            (current.state !== "queued" && current.state !== "running")) return;
        const response = await bridge.score_workspace_request("cancel", { job_id: jobId, after: current.next_after });
        if (response.status_unknown) {
          unavailable(response, jobId);
          return;
        }
        if (!response.ok) throw new Error(response.error);
        record(response);
      });
    } finally {
      setStopping(false);
    }
  }, [jobId, record, run, running, task, unavailable]);

  let blockedReason = "";
  if (runtime.busy) blockedReason = "剪辑任务正在运行。";
  else if (activity.subtitle === "running") blockedReason = "字幕尾帧任务正在运行。";
  else if (activity.notice) blockedReason = activity.notice;
  else if (busy) blockedReason = "配乐音效任务正在运行。";
  else if (refreshing) blockedReason = "正在核对工程。";
  else if (!catalogReady && projectId) blockedReason = "上次的时间线尚未核实，请刷新时间线。";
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
    busy, pending, stopping, catalogReady, refreshLocked: busy || pending || otherBusy || !ready || !checked,
    statusIssue, checking, retryStatus,
    error: [...new Set([statusIssue?.message, catalogError, error, pollError].filter(Boolean))].join(" "),
    message, blockedReason, canStart, refresh, start, cancel,
  };
}

export type ScoreWorkspaceState = ReturnType<typeof useScoreWorkspace>;
