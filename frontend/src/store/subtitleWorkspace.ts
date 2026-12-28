import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { bridge } from "@/lib/bridge";
import type {
  SubtitleAction, SubtitleEvent, SubtitleJob, SubtitleJobSummary, WorkspaceForm, WorkspaceOverview, WorkspaceScript,
} from "@/lib/subtitleWorkspace";
import { useWorkspaceScript } from "./workspaceScript";
import { useAppStore } from "./appStore";
import { useTimelineDetails } from "./timelineDetails";
import { reconcileCatalog } from "@/lib/timelineCatalog";

const BUSY = new Set(["pending", "queued", "running", "preparing", "committing"]);

export function useSubtitleWorkspace(active: boolean) {
  const { activity, runtime } = useAppStore();
  const { readCatalog: trackRead, submit, setSubtitle } = activity;
  const otherTask = runtime.busy || activity.score !== "idle" ||
    (activity.submitting !== null && activity.submitting !== "subtitle");
  const [catalog, setCatalog] = useState<WorkspaceOverview>();
  const [verified, setVerified] = useState(false);
  const [refreshing, setRefreshing] = useState(false);
  const [catalogError, setCatalogError] = useState("");
  const [catalogNotice, setCatalogNotice] = useState("");
  const [showOutputs, setShowOutputs] = useState(false);
  const [catalogTick, setCatalogTick] = useState(0);
  const [historyError, setHistoryError] = useState("");
  const [pollError, setPollError] = useState("");
  const [readingHistory, setReadingHistory] = useState(false);
  const [checkSubmission, setCheckSubmission] = useState(false);
  const [job, setJob] = useState<SubtitleJob>();
  const [recent, setRecent] = useState<SubtitleJobSummary[]>([]);
  const [busy, setBusy] = useState(false);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");
  const [stopping, setStopping] = useState(false);
  const [timelines, setTimelines] = useState<string[]>([]);
  const [form, setForm] = useState<WorkspaceForm>({
    mode: "pipeline", scriptPath: "", mapping: {}, tailPath: "", track: "0",
    preset: "", preRoll: "0.88", autoWrite: false, separateVoice: false,
  });
  const sequence = useRef(0);
  const pollSequence = useRef(0);
  const selectedJob = useRef<string | undefined>(undefined);
  const projectId = useRef<string | null>(null);
  const selection = useRef(timelines);
  useLayoutEffect(() => { selection.current = timelines; }, [timelines]);
  const historyLoaded = useRef(false);
  const historyRequest = useRef(false);
  const [historyReady, setHistoryReady] = useState(false);
  const overviewRevision = useRef(0);
  const manualPending = useRef(false);
  const requestSequence = useRef(0);
  const lastBusyUpdate = useRef(0);
  const workerBusy = useRef(false);

  const fetch = useCallback(async <T,>(action: SubtitleAction, payload?: object) => {
    const request = ++requestSequence.current;
    const requestHost = () => bridge.subtitle_workspace?.(action, payload);
    const response = await (action === "overview" || action === "parse_script" ? trackRead(requestHost) : requestHost());
    if (!response) throw new Error("字幕尾帧工作区未就绪。");
    // A background catalog, script or preview read must never unlock a newer task.
    if (["start", "retry", "commit", "poll", "recent", "cancel"].includes(action) && request > lastBusyUpdate.current) {
      lastBusyUpdate.current = request;
      workerBusy.current = response.busy;
      setSubtitle(response.busy ? "running" : "idle");
      setBusy(response.busy);
      if (!response.busy) setStopping(false);
    }
    if (!response.ok) throw new Error(response.error || "字幕尾帧操作失败。");
    return response.data as T;
  }, [trackRead, setSubtitle]);

  const run = useCallback(async <T,>(operation: () => Promise<T>): Promise<T | undefined> => {
    if (manualPending.current) return;
    manualPending.current = true;
    setPending(true);
    setError("");
    try {
      return await operation();
    } catch (issue) {
      setError(issue instanceof Error ? issue.message : String(issue));
    } finally {
      manualPending.current = false;
      setPending(false);
    }
  }, []);

  const setCurrentJob = useCallback((next: SubtitleJob) => {
    // A start, retry, cancel or newer poll supersedes any read still in flight.
    pollSequence.current += 1;
    if (next.job_id !== selectedJob.current) {
      sequence.current = 0;
      setMessage("");
      selectedJob.current = next.job_id;
    }
    setJob(next);
    setPollError("");
    setHistoryError("");
    historyLoaded.current = true;
    setRecent((jobs) => [next, ...jobs.filter((item) => item.job_id !== next.job_id)].slice(0, 12));
  }, []);

  const canRead = active && historyReady && !busy && !otherTask;
  const readCatalog = useCallback(async (refresh: boolean) => {
    if (!canRead) return;
    const revision = ++overviewRevision.current;
    setVerified(false);
    setRefreshing(true);
    setCatalogError("");
    try {
      const data = await fetch<WorkspaceOverview>("overview", { refresh });
      if (revision !== overviewRevision.current) return;
      const { ids, selected, changed, notice } = reconcileCatalog(data, projectId.current, selection.current);
      if (changed) setShowOutputs(false);
      setForm(current => changed
        ? { ...current, mapping: {}, track: "0", preset: "", tailPath: "", autoWrite: false }
        : { ...current, mapping: Object.fromEntries(Object.entries(current.mapping).filter(([id]) => ids.has(id))) });
      setCatalogNotice(notice);
      projectId.current = data.project_id;
      setCatalog(data);
      setTimelines(selected);
      setVerified(true);
    } catch (issue) {
      if (revision === overviewRevision.current) setCatalogError(issue instanceof Error ? issue.message : String(issue));
    } finally {
      if (revision === overviewRevision.current) setRefreshing(false);
    }
  }, [canRead, fetch]);

  useLayoutEffect(() => {
    setVerified(false);
    setRefreshing(false);
    void readCatalog(false);
    return () => { ++overviewRevision.current; };
  }, [readCatalog, catalogTick]);

  const updateJob = useCallback(async (id: string) => {
    const request = ++pollSequence.current;
    const response = await fetch<{ job: SubtitleJob; events: SubtitleEvent[] }>(
      "poll", { job_id: id, after: sequence.current },
    );
    if (selectedJob.current !== id || request !== pollSequence.current) return;
    if (response?.job?.job_id !== id || !Array.isArray(response.job.episodes) || !Array.isArray(response.events)) {
      throw new Error("任务状态与所选任务不符，请重新读取。");
    }
    const event = response.events.at(-1);
    if (event) sequence.current = event.seq;
    const latest = [...response.events].reverse().find((item) => item.message);
    if (latest?.message) setMessage(latest.message);
    setCurrentJob(response.job);
  }, [fetch, setCurrentJob]);

  const openJob = useCallback((id: string) => run(async () => {
    const current = selectedJob.current;
    const cursor = sequence.current;
    selectedJob.current = id;
    sequence.current = 0;
    setMessage("");
    try {
      await updateJob(id);
    } catch (error) {
      selectedJob.current = current;
      sequence.current = cursor;
      throw error;
    }
  }), [run, updateJob]);

  // A failed initial history read must neither hide its error nor permanently suppress recovery.
  const readHistory = useCallback(async () => {
    if (historyRequest.current || manualPending.current) return;
    historyRequest.current = true;
    setReadingHistory(true);
    const previous = selectedJob.current;
    const cursor = sequence.current;
    try {
      const { jobs } = await fetch<{ jobs: SubtitleJobSummary[] }>("recent");
      if (!Array.isArray(jobs)) throw new Error("未能确认最近的字幕尾帧任务。");
      setRecent(jobs);
      const first = workerBusy.current ? jobs.find(item => BUSY.has(item.status)) : jobs[0];
      if (first) {
        selectedJob.current = first.job_id;
        sequence.current = 0;
        setMessage("");
        await updateJob(first.job_id);
        if (workerBusy.current) setError("");
      }
      historyLoaded.current = true;
      setHistoryError("");
    } catch (issue) {
      selectedJob.current = previous;
      sequence.current = cursor;
      historyLoaded.current = false;
      setHistoryError(issue instanceof Error ? issue.message : String(issue));
    } finally {
      historyRequest.current = false;
      setSubtitle(workerBusy.current ? "running" : "idle");
      setCheckSubmission(false);
      setReadingHistory(false);
      setHistoryReady(true);
    }
  }, [fetch, updateJob, setSubtitle]);

  useEffect(() => {
    if (active && !historyLoaded.current) void readHistory();
  }, [active, readHistory]);

  useEffect(() => {
    if (checkSubmission && !pending) void readHistory();
  }, [checkSubmission, pending, readHistory]);

  const refresh = useCallback(async () => {
    const request = overviewRevision.current;
    if (!historyLoaded.current) await readHistory();
    if (request !== overviewRevision.current || workerBusy.current) return;
    await readCatalog(true);
  }, [readHistory, readCatalog]);

  const catalogReady = canRead && verified;
  const includesSubtitles = form.mode !== "endframe";
  const details = useTimelineDetails(catalog, timelines,
    catalogReady && includesSubtitles && !pending && timelines.length <= 250, trackRead);
  const manualUnavailable = form.track !== "0" &&
    !details.availableTracks.some(track => String(track.index) === form.track);
  const trackBlocked = includesSubtitles && form.track !== "0" &&
    (manualUnavailable || !!details.detailsError || details.detailsPending);
  const parseScript = useCallback((path: string) => fetch<WorkspaceScript>("parse_script", {
    path, project_id: catalog?.project_id, catalog_revision: catalog?.catalog_revision,
  }), [fetch, catalog?.project_id, catalog?.catalog_revision]);
  const scriptBinding = useWorkspaceScript("subtitle", catalog, pending || busy || readingHistory,
    parseScript, catalogReady && includesSubtitles);
  const mappingPath = useRef("");
  useLayoutEffect(() => {
    if (scriptBinding.pending || scriptBinding.error || !catalogReady || !includesSubtitles) return;
    const changed = mappingPath.current !== scriptBinding.path;
    mappingPath.current = scriptBinding.path;
    const keys = new Set(scriptBinding.parsed?.episodes.map(episode => episode.key));
    setForm(current => {
      if (!Object.keys(current.mapping).length) return current;
      if (changed || !scriptBinding.parsed) return { ...current, mapping: {} };
      // Keep explicit transcribe-only choices. A removed episode needs a new explicit selection.
      const mapping = Object.fromEntries(Object.entries(current.mapping).map(([id, key]) =>
        [id, key === "__transcribe" || keys.has(key) ? key : ""]));
      return { ...current, mapping };
    });
  }, [scriptBinding.path, scriptBinding.parsed, scriptBinding.pending, scriptBinding.error, catalogReady, includesSubtitles]);

  const jobId = job?.job_id;
  const monitoring = Boolean(job && BUSY.has(job.status));
  const recovering = busy && !monitoring;
  useEffect(() => {
    if (!recovering || readingHistory || pending) return;
    // A lost Start reply can leave the worker busy without a known job ID.
    const timer = window.setTimeout(() => void readHistory(), 850);
    return () => window.clearTimeout(timer);
  }, [recovering, readingHistory, pending, readHistory]);
  useEffect(() => {
    if (!jobId || !monitoring) return;
    let finished = false;
    let timer = 0;
    async function poll() {
      try {
        await updateJob(jobId!);
      } catch (issue) {
        if (!finished) setPollError(issue instanceof Error ? issue.message : String(issue));
      }
      if (!finished) timer = window.setTimeout(poll, 850);
    }
    timer = window.setTimeout(poll, 300);
    return () => {
      finished = true;
      window.clearTimeout(timer);
    };
  }, [jobId, monitoring, updateJob]);

  const changeJob = useCallback((action: SubtitleAction, payload: object) => submit("subtitle", () => run(async () => {
    if (runtime.busy) return;
    let next: SubtitleJob;
    try {
      next = await fetch<SubtitleJob>(action, payload);
    } catch (issue) {
      // A timeout is ambiguous. Recover the worker's answer instead of resubmitting.
      if (action === "start" && !workerBusy.current && /超时|timeout/i.test(String(issue))) {
        setSubtitle("checking");
        setCheckSubmission(true);
      }
      throw issue;
    }
    setCurrentJob(next);
    if (!BUSY.has(next.status)) setCatalogTick(tick => tick + 1);
    return next;
  })), [submit, runtime.busy, fetch, run, setCurrentJob, setSubtitle]);

  const cancel = useCallback(() => {
    if (!jobId || !busy || stopping || !monitoring) return;
    void run(async () => {
      const next = await fetch<SubtitleJob>("cancel", { job_id: jobId });
      setStopping(BUSY.has(next.status));
      setCurrentJob(next);
    });
  }, [busy, fetch, jobId, run, setCurrentJob, stopping, monitoring]);

  return {
    ...details, catalogReady, catalogNotice, refreshing, trackBlocked, manualUnavailable, showOutputs, setShowOutputs,
    writesBlocked: activity.blocked, job, recent, busy, pending: pending || refreshing || readingHistory || checkSubmission,
    error: [catalogError, error, pollError].filter(Boolean).join(" "),
    message, stopping, recovering, historyError, retryHistory: readHistory, timelines, setTimelines,
    form: { ...form, scriptPath: scriptBinding.path, script: scriptBinding.parsed }, scriptBinding,
    setForm, fetch, run, refresh, openJob, changeJob, cancel, updateJob, setError,
  };
}

export type SubtitleWorkspaceState = ReturnType<typeof useSubtitleWorkspace>;
