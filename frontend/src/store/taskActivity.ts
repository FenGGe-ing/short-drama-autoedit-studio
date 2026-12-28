import { useCallback, useMemo, useRef, useState } from "react";

type Submission = "edit" | "resume" | "load" | "score" | "subtitle";
type Activity = {
  reads: number;
  submitting: Submission | null;
  score: "idle" | "checking" | "unknown" | "running";
  subtitle: "idle" | "checking" | "running";
};

function blocked(state: Activity) {
  return !!state.submitting || state.reads > 0 || state.score !== "idle" || state.subtitle !== "idle";
}

// A single desktop window owns these requests. Switching views invalidates the
// results of old reads, but the host keeps its read lock until each call returns.
export function useTaskActivity() {
  const [state, setState] = useState<Activity>({ reads: 0, submitting: null, score: "idle", subtitle: "idle" });
  const current = useRef(state);
  const update = useCallback((patch: Partial<Activity>) => {
    current.current = { ...current.current, ...patch };
    setState(current.current);
  }, []);
  const setScore = useCallback((score: Activity["score"]) => {
    if (current.current.score !== score) update({ score });
  }, [update]);
  const setSubtitle = useCallback((subtitle: Activity["subtitle"]) => {
    if (current.current.subtitle !== subtitle) update({ subtitle });
  }, [update]);
  const readCatalog = useCallback(async <T,>(request: () => T) => {
    update({ reads: current.current.reads + 1 });
    try {
      return await request();
    } finally {
      update({ reads: current.current.reads - 1 });
    }
  }, [update]);
  const submit = useCallback(async <T,>(kind: Submission, request: () => Promise<T>) => {
    // Refuse immediately. A blocked click must not turn into a queued launch.
    if (blocked(current.current)) return;
    update({ submitting: kind });
    try {
      return await request();
    } finally {
      update({ submitting: null });
    }
  }, [update]);
  const maySend = useCallback(() => {
    const { reads, score, subtitle } = current.current;
    return !reads && score === "idle" && subtitle === "idle";
  }, []);

  const notice = state.score === "unknown" ? "配乐音效任务状态待确认。"
    : state.score === "checking" ? "正在核对配乐音效任务。"
    : state.subtitle === "checking" ? "正在核对字幕尾帧任务。"
    : state.submitting === "load" ? "正在载入任务。"
    : state.submitting ? "正在提交任务，请稍候。"
    : state.reads ? "正在核对时间线，请稍候。" : "";

  return useMemo(() => ({ ...state, blocked: blocked(state), notice, readCatalog, submit, maySend, setScore, setSubtitle }),
    [state, notice, readCatalog, submit, maySend, setScore, setSubtitle]);
}
