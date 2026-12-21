import { useCallback, useEffect, useRef, useState } from "react";
import { bridge } from "@/lib/bridge";
import type {
  SubtitleAction, SubtitleEvent, SubtitleJob, SubtitleJobSummary, WorkspaceForm, WorkspaceOverview, WorkspaceScript,
} from "@/lib/subtitleWorkspace";
import { useWorkspaceScript } from "./workspaceScript";

const BUSY = new Set(["pending", "queued", "running", "committing"]);

export function useSubtitleWorkspace(active: boolean) {
  const [overview, setOverview] = useState<WorkspaceOverview>();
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
  const projectId = useRef<string | undefined>(undefined);
  const initialized = useRef(false);
  const [historyReady, setHistoryReady] = useState(false);
  const opened = useRef(false);
  const overviewRevision = useRef(0);
  const manualPending = useRef(false);
  const requestSequence = useRef(0);
  const lastBusyUpdate = useRef(0);

  const fetch = useCallback(async <T,>(action: SubtitleAction, payload?: object) => {
    const request = ++requestSequence.current;
    const response = await bridge.subtitle_workspace?.(action, payload);
    if (!response) throw new Error("字幕尾帧工作区未就绪。");
    // A preview requested before Start can finish afterwards. It cannot own job state.
    if (action !== "thumb" && action !== "cues" && request > lastBusyUpdate.current) {
      lastBusyUpdate.current = request;
      setBusy(response.busy);
      if (!response.busy) setStopping(false);
    }
    if (!response.ok) throw new Error(response.error || "字幕尾帧操作失败。");
    return response.data as T;
  }, []);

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
    setRecent((jobs) => [next, ...jobs.filter((item) => item.job_id !== next.job_id)].slice(0, 12));
  }, []);

  const refresh = useCallback(() => run(async () => {
    const revision = ++overviewRevision.current;
    let data: WorkspaceOverview;
    try {
      data = await fetch<WorkspaceOverview>("overview");
    } catch (issue) {
      if (revision === overviewRevision.current) setOverview(undefined);
      throw issue;
    }
    if (revision !== overviewRevision.current) return;
    const previous = projectId.current;
    projectId.current = data.project_id;
    setOverview(data);
    if (previous !== data.project_id) setForm((current) => ({ ...current, mapping: {} }));
    setTimelines((ids) => {
      if (previous === data.project_id) return ids.filter((id) => data.timelines.some((row) => row.id === id));
      return data.current_timeline ? [data.current_timeline] : [];
    });
  }), [fetch, run]);

  const updateJob = useCallback(async (id: string) => {
    const request = ++pollSequence.current;
    const response = await fetch<{ job: SubtitleJob; events: SubtitleEvent[] }>(
      "poll", { job_id: id, after: sequence.current },
    );
    if (selectedJob.current !== id || request !== pollSequence.current) return;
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

  useEffect(() => {
    if (!active || initialized.current) return;
    initialized.current = true;
    void (async () => {
      await run(async () => {
        const history = await fetch<{ jobs: SubtitleJobSummary[] }>("recent");
        setRecent(history.jobs);
        if (history.jobs[0]) {
          selectedJob.current = history.jobs[0].job_id;
          await updateJob(history.jobs[0].job_id);
        }
      });
      setHistoryReady(true);
    })();
  }, [active, fetch, run, updateJob]);

  useEffect(() => {
    if (!active) {
      ++overviewRevision.current;
      opened.current = false;
      setOverview(undefined);
    } else if (historyReady && !opened.current && !pending && !busy) {
      opened.current = true;
      void refresh();
    }
  }, [active, historyReady, pending, busy, refresh]);

  const parseScript = useCallback((path: string) => fetch<WorkspaceScript>("parse_script", { path }), [fetch]);
  const scriptBinding = useWorkspaceScript("subtitle",
    active && !busy && form.mode !== "endframe" ? overview : null, pending || busy, parseScript);
  useEffect(() => {
    setForm(current => Object.keys(current.mapping).length ? { ...current, mapping: {} } : current);
  }, [scriptBinding.parsed, overview?.project_id]);

  const jobId = job?.job_id;
  const monitoring = Boolean(job && (busy || BUSY.has(job.status)));
  useEffect(() => {
    if (!jobId || !monitoring) return;
    let finished = false;
    let timer = 0;
    async function poll() {
      try {
        await updateJob(jobId!);
      } catch (issue) {
        if (!finished) setError(issue instanceof Error ? issue.message : String(issue));
      }
      if (!finished) timer = window.setTimeout(poll, 850);
    }
    timer = window.setTimeout(poll, 300);
    return () => {
      finished = true;
      window.clearTimeout(timer);
    };
  }, [jobId, monitoring, updateJob]);

  const changeJob = useCallback((action: SubtitleAction, payload: object) => run(async () => {
    const next = await fetch<SubtitleJob>(action, payload);
    setCurrentJob(next);
    return next;
  }), [fetch, run, setCurrentJob]);

  const cancel = useCallback(() => {
    if (!jobId || !busy || stopping) return;
    void run(async () => {
      const next = await fetch<SubtitleJob>("cancel", { job_id: jobId });
      setStopping(BUSY.has(next.status));
      setCurrentJob(next);
    });
  }, [busy, fetch, jobId, run, setCurrentJob, stopping]);

  return {
    overview, job, recent, busy, pending, error, message, stopping, timelines, setTimelines,
    form: { ...form, scriptPath: scriptBinding.path, script: scriptBinding.parsed }, scriptBinding,
    setForm, fetch, run, refresh, openJob, changeJob, cancel, updateJob, setError,
  };
}

export type SubtitleWorkspaceState = ReturnType<typeof useSubtitleWorkspace>;
