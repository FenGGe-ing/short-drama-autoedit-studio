import { useCallback, useLayoutEffect, useRef, useState } from "react";
import { bridge } from "@/lib/bridge";
import { cleanScriptPath, SCRIPT_FORMAT_ERROR, validScriptPath, type ScriptScope } from "@/lib/workspaceScript";
import type { WorkspaceScript } from "@/lib/subtitleWorkspace";

// Serialize writes to the same record. A delayed read must not hold up a newer selection.
const writes = new Map<string, Promise<void>>();
function pathRequest(scope: ScriptScope, project_id: string, path?: string) {
  const key = scope + "/" + project_id;
  const previous = writes.get(key) ?? Promise.resolve();
  if (path === undefined) return previous.then(() => bridge.workspace_script_request("get", { scope, project_id }));
  const result = previous.then(() => bridge.workspace_script_request("set", { scope, project_id, path }));
  const settled = result.then(() => {}, () => {});
  writes.set(key, settled);
  void settled.then(() => { if (writes.get(key) === settled) writes.delete(key); });
  return result;
}

export async function flushScriptWrites() {
  while (writes.size) await Promise.all(writes.values());
}

type RecordState = { path: string; pending: boolean; error: string; parsed?: WorkspaceScript; retryRead?: boolean };
const empty: RecordState = { path: "", pending: false, error: "" };

export function useWorkspaceScript(scope: ScriptScope, context: { project_id: string | null } | null | undefined,
  locked: boolean, parse?: (path: string) => Promise<WorkspaceScript>, active = true) {
  const projectId = context?.project_id?.trim();
  const [entry, setEntry] = useState<RecordState>(empty);
  const [picking, setPicking] = useState(false);
  const [pickerError, setPickerError] = useState("");
  const revision = useRef(0);
  const pickerSequence = useRef(0);
  const currentLock = useRef(locked);
  currentLock.current = locked;

  const check = useCallback(async (value?: string) => {
    if (!projectId) return;
    const ticket = ++revision.current;
    const requested = value === undefined ? undefined : cleanScriptPath(value);
    setPickerError("");
    if (requested && !validScriptPath(requested)) {
      setEntry({ path: value ?? "", pending: false, error: SCRIPT_FORMAT_ERROR });
      return;
    }
    // Keep the verified selection visible during a same-project recheck. Pending blocks submission.
    setEntry(previous => requested === undefined || requested === previous.path
      ? { ...previous, pending: true, error: "" }
      : { path: requested, pending: true, error: "" });
    const failed = (error: string) => setEntry(previous => requested === undefined
      ? { ...previous, pending: false, error, retryRead: true }
      : { path: requested, pending: false, error });
    try {
      const response = await pathRequest(scope, projectId, requested);
      if (ticket !== revision.current) return;
      if (!response.ok || typeof response.path !== "string" || typeof response.exists !== "boolean" ||
        (requested !== undefined && !!requested !== !!response.path)) {
        failed(response.error || "无法确认剧本路径，请重试。");
        return;
      }
      const path = response.path;
      if (!path) {
        setEntry(empty);
        return;
      }
      if (!validScriptPath(path) || !response.exists) {
        setEntry({ path, pending: false, error: "剧本不存在或暂时无法访问，请重新选择或清空路径。" });
        return;
      }
      setEntry(previous => ({
        path, pending: !!parse, error: "",
        parsed: previous.path === path ? previous.parsed : undefined,
      }));
      if (parse) {
        try {
          const parsed = await parse(path);
          if (!parsed?.id || !Array.isArray(parsed.episodes) || !parsed.mapping) throw new Error("无法确认剧本分集，请重新读取。");
          if (ticket === revision.current) setEntry({ path, parsed, pending: false, error: "" });
        } catch (issue) {
          if (ticket === revision.current) setEntry({ path, pending: false,
            error: issue instanceof Error ? issue.message : "无法读取剧本，请检查文件后重试。" });
        }
      }
    } catch {
      if (ticket === revision.current) failed("无法读写剧本路径，请检查工作台连接。");
    }
  }, [parse, projectId, scope]);

  const previousProject = useRef<string | undefined>(undefined);
  useLayoutEffect(() => {
    setPicking(false);
    setPickerError("");
    if (previousProject.current !== projectId) setEntry(empty);
    previousProject.current = projectId;
    if (projectId && active) void check();
    return () => { ++revision.current; ++pickerSequence.current; };
  }, [check, context, projectId, active]);

  const disabled = !active || !projectId || locked || picking;
  const setPath = useCallback((value: string) => {
    if (!disabled) return check(value);
  }, [check, disabled]);
  const pick = useCallback(async () => {
    if (disabled) return;
    const ticket = revision.current;
    const picker = ++pickerSequence.current;
    setPicking(true);
    setPickerError("");
    try {
      const result = await bridge.pick_path("script", "file", entry.path);
      if (ticket !== revision.current || picker !== pickerSequence.current || currentLock.current || result.cancelled) return;
      if (result.ok && result.path) void check(result.path);
      else setPickerError("无法选择剧本，请重试或粘贴完整路径。");
    } catch {
      if (ticket === revision.current && picker === pickerSequence.current) setPickerError("无法打开剧本选择器，请重试或粘贴完整路径。");
    } finally {
      if (picker === pickerSequence.current) setPicking(false);
    }
  }, [check, disabled, entry.path]);

  return {
    ...entry, setPath, pick, revision, disabled, error: pickerError || entry.error,
    blocked: picking || entry.pending || !!entry.error,
    retry: () => { if (!disabled) return check(entry.retryRead ? undefined : entry.path || undefined); },
  };
}

export type ScriptBinding = ReturnType<typeof useWorkspaceScript>;
