import { useCallback, useEffect, useRef, useState } from "react";
import { bridge } from "@/lib/bridge";
import type { NavView } from "@/lib/types";
import { validLibraryState, type LibraryCommand, type LibraryState } from "@/lib/virtualLibrary";

const actions = {
  enable: "更改启用状态", add: "添加目录", remove: "移除目录", scan: "开始扫描",
  cancel: "停止扫描", import: "导入分析记录", export: "导出分析记录", review: "读取待确认项", classify: "保存分类",
  clear_imports: "清除导入记录",
};

export function useVirtualLibrary(ready: boolean, view: NavView, locked: boolean) {
  const [state, setState] = useState<LibraryState | null>(null);
  const [statusError, setStatusError] = useState("");
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [pending, setPending] = useState<LibraryCommand[0] | null>(null);
  const [stopping, setStopping] = useState(false);
  const writing = useRef(false);
  const reading = useRef(false);
  const revision = useRef(0);

  const apply = useCallback((next: LibraryState) => {
    setState(next);
    setStatusError("");
    if (next.busy) setNotice("");
    else setStopping(false);
  }, []);

  const refresh = useCallback(async () => {
    if (!ready || reading.current || writing.current) return;
    reading.current = true;
    const request = ++revision.current;
    let timer: number | undefined;
    try {
      const result = await Promise.race([
        bridge.virtual_library_request("status"),
        new Promise<never>((_, reject) => { timer = window.setTimeout(reject, 12000); }),
      ]);
      if (request !== revision.current) return;
      if (result.ok && validLibraryState(result.state)) apply(result.state);
      else setStatusError(result.error || "未能读取素材库状态，请重试。");
    } catch {
      if (request === revision.current) setStatusError("未能连接素材库，请检查工作台后重试。");
    } finally {
      window.clearTimeout(timer);
      reading.current = false;
    }
  }, [ready, apply]);

  // "status" reads the published in-memory snapshot. It never starts a scan.
  const showingSources = view === "assets" || view === "score" || view === "new-job";
  const pollMs = state?.busy ? 1000
    : showingSources && state?.enabled && state.roots.length ? 6000
    : view === "assets" ? 15000 : 0;
  useEffect(() => {
    if (showingSources) void refresh();
  }, [view, showingSources, refresh]);
  useEffect(() => {
    if (!ready || !pollMs) return;
    const timer = window.setInterval(refresh, pollMs);
    return () => window.clearInterval(timer);
  }, [ready, pollMs, refresh]);

  const transferring = !!state?.busy && /import|export|导入|导出/i.test(state.phase);
  const canStop = !!state?.busy && !transferring && !stopping && !/cancell?ing|stopping|停止中/.test(state.phase);
  const canEdit = ready && !!state && !state.busy && !locked && !statusError;

  const request = useCallback(async (...args: LibraryCommand) => {
    const [action] = args;
    if (writing.current || (action === "cancel" ? !canStop : !canEdit)) return;
    // A status read that started before a write must never roll the UI back.
    ++revision.current;
    writing.current = true;
    setPending(action);
    setNotice("");
    setError("");
    try {
      const result = await bridge.virtual_library_request(...args);
      if (validLibraryState(result.state)) apply(result.state);
      if (result.cancelled) {
        setNotice(action === "cancel" ? "已停止扫描。" : `已取消${actions[action]}。`);
        return;
      }
      if (!result.ok) {
        setError(result.error || `${actions[action]}失败，请重试。`);
        return;
      }
      if (!validLibraryState(result.state)) {
        setStatusError("未能确认操作结果，请刷新状态后再继续。");
        return;
      }
      if (action === "cancel") setStopping(result.state.busy);
      if (!result.state.busy && action === "remove") setNotice("已解除目录登记，原文件和工程引用均保留。");
      if (!result.state.busy && action === "clear_imports") setNotice(result.state.message || "已清除导入记录。");
      if (!result.state.busy && (action === "import" || action === "export")) {
        setNotice(result.state.message || (action === "import" ? "已导入分析记录。" : "已导出分析记录。"));
      }
      return result;
    } catch {
      setError(`${actions[action]}时连接中断，请刷新状态后重试。`);
      if (action !== "review") setStatusError("操作结果尚未确认。");
    } finally {
      writing.current = false;
      setPending(null);
    }
  }, [apply, canEdit, canStop]);

  return {
    state, sourceState: statusError ? null : state, statusError, error, notice, pending, request,
    refresh: () => { setError(""); setNotice(""); return refresh(); },
    locked, disabled: !canEdit || !!pending, transferring, canStop: canStop && !pending,
  };
}

export type VirtualLibrary = ReturnType<typeof useVirtualLibrary>;
