import React, { createContext, useCallback, useContext, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { flushSync } from "react-dom";
import { toast } from "@/components/liquid-glass/glass-toast";
import { bridge, isDesktopHost, UI_VERSION, waitForBridge } from "@/lib/bridge";
import { apiSaveError, modelBlockReason, publicModelApi, redactModelText, sameModelTarget } from "@/lib/modelApi";
import { SCRIPT_FORMAT_ERROR, SCRIPT_PATH_EVENT, validScriptPath, type ScriptField } from "@/lib/workspaceScript";
import { flushScriptWrites } from "./workspaceScript";
import { useTaskActivity } from "./taskActivity";
import { applyStudioTheme } from "@/lib/studioTheme";
import { basenameFromPath } from "@/lib/utils";
import {
  DEFAULT_FORM_VALUES,
  INITIAL_RUNTIME,
  type DroppedFileInfo,
  type EnvironmentStatus,
  type FormValues,
  type LogChunk,
  type ModelApiPayload,
  type NavView,
  type PathFieldKey,
  type PickerMode,
  type RuntimeSnapshot,
  type ThemeMode,
} from "@/lib/types";

type DropField = PathFieldKey | ScriptField;
const FIELD_DROP_MODES: Record<PathFieldKey, { label: string; mode: PickerMode }> = {
  installation: { label: "本地组件目录", mode: "directory" },
  resolve_home: { label: "Resolve 安装目录", mode: "directory" },
  script: { label: "剧本", mode: "file" },
  media_root: { label: "分集素材目录", mode: "directory" },
  output_root: { label: "输出目录", mode: "directory" },
  subtitle_template: { label: "字幕模板", mode: "file" },
  tail_template: { label: "尾帧模板", mode: "file" },
  music_file: { label: "音乐", mode: "either" },
  sfx_file: { label: "音效", mode: "either" },
  model_profile_file: { label: "实验模型配置", mode: "file" },
  picture_fixes_file: { label: "画面修正清单", mode: "file" },
};

const MAX_LOG_LINES = 50000;

interface LogBufferState {
  lines: string[];
  partial: string;
  offset: number;
  totalSize: number;
  hasMore: boolean;
  seq: number;
  totalCompleteLines: number;
  resetCount: number;
}

const EMPTY_LOG_BUFFER: LogBufferState = {
  lines: [],
  partial: "",
  offset: 0,
  totalSize: 0,
  hasMore: false,
  seq: 0,
  totalCompleteLines: 0,
  resetCount: 0,
};

function appendLogChunk(prev: LogBufferState, chunk: LogChunk): LogBufferState {
  const baseLines = chunk.reset ? [] : prev.lines;
  const basePartial = chunk.reset ? "" : prev.partial;
  const baseCompleteLines = chunk.reset ? 0 : prev.totalCompleteLines;
  const nextResetCount = chunk.reset ? prev.resetCount + 1 : prev.resetCount;

  if (!chunk.chunk) {
    if (
      !chunk.reset &&
      prev.offset === chunk.offset &&
      prev.totalSize === chunk.totalSize &&
      prev.hasMore === chunk.hasMore
    ) {
      return prev;
    }
    return {
      lines: baseLines,
      partial: basePartial,
      offset: chunk.offset,
      totalSize: chunk.totalSize,
      hasMore: chunk.hasMore,
      seq: chunk.reset ? prev.seq + 1 : prev.seq,
      totalCompleteLines: baseCompleteLines,
      resetCount: nextResetCount,
    };
  }

  const combined = basePartial + chunk.chunk;
  const parts = combined.split("\n");
  const nextPartial = parts.pop() ?? "";
  const safeLines = parts.map((line) => redactModelText(line));
  let nextLines = baseLines.length === 0 ? safeLines : [...baseLines, ...safeLines];
  if (nextLines.length > MAX_LOG_LINES) {
    nextLines = nextLines.slice(nextLines.length - MAX_LOG_LINES);
  }

  return {
    lines: nextLines,
    partial: nextPartial,
    offset: chunk.offset,
    totalSize: chunk.totalSize,
    hasMore: chunk.hasMore,
    seq: prev.seq + 1,
    totalCompleteLines: baseCompleteLines + parts.length,
    resetCount: nextResetCount,
  };
}

export interface ValidationSignal {
  field: keyof FormValues | null;
  nonce: number;
}

function inferValidationField(errorText?: string): keyof FormValues | null {
  if (!errorText) return null;
  if (errorText.includes("集数")) return "episode_selection";
  if (errorText.includes("剧本")) return "script";
  if (errorText.includes("输出目录") || errorText.includes("之外的位置保存任务")) return "output_root";
  if (errorText.includes("分集素材目录")) return "media_root";
  if (errorText.includes("Resolve") || errorText.includes("fusionscript.dll")) return "resolve_home";
  if (errorText.includes("本地组件目录") || errorText.includes("语音识别运行环境")) return "installation";
  if (errorText.includes("字幕模板")) return "subtitle_template";
  if (errorText.includes("尾帧模板")) return "tail_template";
  if (errorText.includes("音乐")) return "music_file";
  if (errorText.includes("音效")) return "sfx_file";
  if (errorText.includes("实验模型配置")) return "model_profile_file";
  if (errorText.includes("画面修正清单")) return "picture_fixes_file";
  return null;
}

interface AppContextValue {
  ready: boolean;
  bootError: string;
  retryBoot: () => void;
  activity: ReturnType<typeof useTaskActivity>;
  version: string;
  activeView: NavView;
  setActiveView: (view: NavView) => void;
  values: FormValues;
  setField: <K extends keyof FormValues>(key: K, value: FormValues[K]) => void;
  validationSignal: ValidationSignal;
  theme: ThemeMode;
  toggleTheme: () => void;
  environment: EnvironmentStatus;
  modelApiSaving: boolean;
  modelApiDirty: boolean;
  setModelApiDirty: (dirty: boolean) => void;
  saveModelApi: (payload: ModelApiPayload) => Promise<string>;
  verifyTaskModel: () => Promise<void>;
  envPathsExpanded: boolean;
  setEnvPathsExpanded: React.Dispatch<React.SetStateAction<boolean>>;
  runtime: RuntimeSnapshot;
  logLines: string[];
  logSeq: number;
  logTotalLines: number;
  logResetCount: number;
  logBaseLine: number;
  logTotalSize: number;
  logHasMore: boolean;
  isMaximized: boolean;
  closeDialogOpen: boolean;
  setCloseDialogOpen: (open: boolean) => void;
  isDraggingGlobal: boolean;
  activeDropField: DropField | null;
  setActiveDropField: (field: DropField | null) => void;
  pickPath: (key: PathFieldKey, picker: "file" | "directory") => Promise<void>;
  startJob: () => Promise<void>;
  resumeJob: () => Promise<void>;
  requestStop: () => Promise<void>;
  loadExistingTask: () => Promise<void>;
  openFolder: () => Promise<void>;
  openLogFile: () => Promise<void>;
  minimizeWindow: () => Promise<void>;
  toggleMaximizeWindow: () => Promise<void>;
  startWindowDrag: () => Promise<void>;
  requestCloseWindow: () => Promise<void>;
  confirmStopAndClose: () => Promise<void>;
}

const AppContext = createContext<AppContextValue | null>(null);

const DEFAULT_ENV: EnvironmentStatus = {
  installationDetected: "",
  resolveDetected: "",
  hasAsrRuntime: false,
  hasResolve: false,
  hasBundledModel: false,
  bundledModelLabel: "",
  jobScriptExists: true,
};

export function AppProvider({ children }: { children: React.ReactNode }) {
  const activity = useTaskActivity();
  const { submit, maySend } = activity;
  const [ready, setReady] = useState(false);
  const [bootError, setBootError] = useState("");
  const [bootAttempt, setBootAttempt] = useState(0);
  const [version, setVersion] = useState(UI_VERSION);
  const [activeView, setCurrentView] = useState<NavView>("new-job");
  const [values, setValues] = useState<FormValues>(DEFAULT_FORM_VALUES);
  const [environment, setEnvironment] = useState<EnvironmentStatus>(DEFAULT_ENV);
  const [modelApiSaving, setModelApiSaving] = useState(false);
  const [modelApiDirty, updateModelApiDirty] = useState(false);
  const dirtyApiRef = useRef(false);
  const setModelApiDirty = useCallback((dirty: boolean) => {
    dirtyApiRef.current = dirty;
    updateModelApiDirty(dirty);
  }, []);
  const savingApiRef = useRef(false);
  const checkingModel = useRef(false);
  const [envPathsExpanded, setEnvPathsExpanded] = useState(false);
  const [runtime, setRuntime] = useState<RuntimeSnapshot>(INITIAL_RUNTIME);
  const [logBuffer, setLogBuffer] = useState<LogBufferState>(EMPTY_LOG_BUFFER);
  const [isMaximized, setIsMaximized] = useState(false);
  const windowSizePending = useRef(false);
  const [closeDialogOpen, setCloseDialogOpen] = useState(false);
  const [isDraggingGlobal, setIsDraggingGlobal] = useState(false);
  const [activeDropField, setActiveDropField] = useState<DropField | null>(null);
  const [pollGen, setPollGen] = useState(0);
  const [validationSignal, setValidationSignal] = useState<ValidationSignal>({
    field: null,
    nonce: 0,
  });

  const valuesRef = useRef(values);
  valuesRef.current = values;
  const runtimeRef = useRef(runtime);
  runtimeRef.current = runtime;
  const closeDialogOpenRef = useRef(closeDialogOpen);
  closeDialogOpenRef.current = closeDialogOpen;
  const logOffsetRef = useRef(0);
  const hasMoreRef = useRef(false);
  hasMoreRef.current = logBuffer.hasMore;
  const activeDropFieldRef = useRef<DropField | null>(null);
  activeDropFieldRef.current = activeDropField;
  const scriptDrop = useRef<{ input: HTMLInputElement; count: number; disabled: boolean; revision?: string } | null>(null);
  const saveTimerRef = useRef<number | null>(null);
  const preferenceWritesRef = useRef(Promise.resolve());
  const runtimeEpochRef = useRef(0);
  const initializedRef = useRef(false);
  const previewRef = useRef(false);
  const earlyEdits = useRef(new Set<keyof FormValues>());
  const saveWarningShown = useRef(false);
  const envReqSeqRef = useRef(0);
  const prevHasAsrRef = useRef<boolean | null>(null);

  const applyEnvironment = useCallback(
    (nextEnv: EnvironmentStatus, reqSeq?: number, opts?: { initial?: boolean; hasCustomModel?: boolean }) => {
      if (reqSeq !== undefined && reqSeq < envReqSeqRef.current) {
        return;
      }
      if (opts?.initial) {
        setEnvPathsExpanded(!nextEnv.hasAsrRuntime || Boolean(opts.hasCustomModel));
      } else if (prevHasAsrRef.current === true && !nextEnv.hasAsrRuntime) {
        setEnvPathsExpanded(true);
      }
      prevHasAsrRef.current = nextEnv.hasAsrRuntime;
      // Passive theme/path writes must never change the selected service.
      setEnvironment((prev) => ({
        ...nextEnv,
        modelApi: opts?.initial ? publicModelApi(nextEnv.modelApi) : prev.modelApi,
      }));
    },
    []
  );

  const cancelPendingSave = useCallback(() => {
    if (saveTimerRef.current !== null) {
      window.clearTimeout(saveTimerRef.current);
      saveTimerRef.current = null;
    }
  }, []);

  const setActiveView = useCallback((view: NavView) => {
    if (view !== "environment" && (dirtyApiRef.current || savingApiRef.current)) {
      toast.warning("请先完成模型设置", { description: "等待当前操作结束，保存或撤销修改后再切换页面。" });
      return;
    }
    setCurrentView(view);
  }, []);

  useLayoutEffect(() => {
    applyStudioTheme(values.ui_theme);
  }, [values.ui_theme]);

  const settingsLoaded = useCallback(() => initializedRef.current && !(previewRef.current && isDesktopHost()), []);
  const queuePreferenceWrite = useCallback((mode?: ThemeMode, persist = true) => {
    preferenceWritesRef.current = preferenceWritesRef.current.then(async () => {
      if (!settingsLoaded() || (mode && mode !== valuesRef.current.ui_theme)) return;
      if (mode) await bridge.window_set_theme(mode);
      if (!persist || !settingsLoaded() || (mode && mode !== valuesRef.current.ui_theme)) return;

      const seq = ++envReqSeqRef.current;
      const result = await bridge.save_preferences(valuesRef.current);
      if (result.environment) applyEnvironment(result.environment, seq);
      if (!result.ok) throw new Error("save_preferences failed");
      saveWarningShown.current = false;
    }).catch(() => {
      if (!saveWarningShown.current) {
        saveWarningShown.current = true;
        toast.warning("界面设置未能保存", { description: "请检查便携目录的写入权限和工作台连接。下次更改设置时将重试。" });
      }
    });
  }, [applyEnvironment, settingsLoaded]);

  const applyRuntimeSnapshot = useCallback(({ log, ...snapshot }: RuntimeSnapshot) => {
    const safe = {
      ...snapshot,
      message: redactModelText(snapshot.message || ""),
      footerNotice: redactModelText(snapshot.footerNotice || ""),
      episodes: snapshot.episodes.map((ep) => ({
        ...ep,
        detail: redactModelText(ep.detail || ""),
        modelDetail: ep.modelDetail && redactModelText(ep.modelDetail),
      })),
    };
    runtimeRef.current = safe;
    setRuntime(safe);
    if (log) {
      logOffsetRef.current = log.offset;
      hasMoreRef.current = log.hasMore;
      setLogBuffer((prev) => appendLogChunk(prev, log));
    }
  }, []);

  const retryBoot = useCallback(() => {
    initializedRef.current = false;
    cancelPendingSave();
    setReady(false);
    setBootError("");
    setBootAttempt(attempt => attempt + 1);
  }, [cancelPendingSave]);

  useEffect(() => {
    let cancelled = false;
    const reconnect = () => {
      if (typeof window.pywebview?.api?.get_initial_state !== "function") return;
      cancelled = true;
      retryBoot();
    };
    (async () => {
      try {
        const desktop = await waitForBridge();
        if (cancelled) return;
        if (!desktop) {
          window.addEventListener("pywebviewready", reconnect);
          if (isDesktopHost()) {
            if (typeof window.pywebview?.api?.get_initial_state === "function") return reconnect();
            throw new Error("工作台连接尚未就绪。");
          }
        }
        const state = await bridge.get_initial_state();
        if (cancelled) return;
        if (!state?.preferences || typeof state.preferences !== "object" || Array.isArray(state.preferences)) {
          throw new Error("未能读取已保存的设置。");
        }
        if (state.runtime) applyRuntimeSnapshot(state.runtime);
        // Do not round-trip unknown host fields in preferences or task payloads.
        const mergedPrefs = { ...DEFAULT_FORM_VALUES };
        for (const key of Object.keys(mergedPrefs) as (keyof FormValues)[]) {
          const value = earlyEdits.current.has(key) ? valuesRef.current[key] : state.preferences?.[key];
          if (typeof value === typeof mergedPrefs[key]) Object.assign(mergedPrefs, { [key]: value });
        }
        mergedPrefs.ui_theme = mergedPrefs.ui_theme === "light" ? "light" : "dark";
        if (!["balanced", "thorough", "ultra"].includes(mergedPrefs.analysis_mode)) mergedPrefs.analysis_mode = "balanced";
        setVersion(state.version || UI_VERSION);
        valuesRef.current = mergedPrefs;
        setValues(mergedPrefs);
        const initSeq = ++envReqSeqRef.current;
        applyEnvironment(state.environment ?? DEFAULT_ENV, initSeq, {
          initial: true,
          hasCustomModel: mergedPrefs.model_profile_file.trim().length > 0,
        });
        setIsMaximized(Boolean(state.windowState?.isMaximized));
        previewRef.current = !desktop;
        initializedRef.current = true;
        setReady(true);
        queuePreferenceWrite(mergedPrefs.ui_theme, earlyEdits.current.size > 0);
        earlyEdits.current.clear();
      } catch (error) {
        if (!cancelled) {
          setBootError("工作台初始化失败，已暂停自动保存和新任务。");
          toast.error("初始化界面状态失败", {
            description: redactModelText(error instanceof Error ? error.message : String(error)),
          });
        }
      }
    })();
    return () => {
      cancelled = true;
      window.removeEventListener("pywebviewready", reconnect);
      cancelPendingSave();
    };
  }, [applyEnvironment, applyRuntimeSnapshot, queuePreferenceWrite, cancelPendingSave, bootAttempt, retryBoot]);

  const scheduleSave = useCallback(() => {
    if (!initializedRef.current) return;
    cancelPendingSave();
    saveTimerRef.current = window.setTimeout(() => {
      saveTimerRef.current = null;
      queuePreferenceWrite();
    }, 360);
  }, [cancelPendingSave, queuePreferenceWrite]);

  const setField = useCallback(
    <K extends keyof FormValues>(key: K, value: FormValues[K]) => {
      if (valuesRef.current[key] === value) return;
      if (!initializedRef.current) earlyEdits.current.add(key);
      const next = { ...valuesRef.current, [key]: value };
      valuesRef.current = next;
      setValues(next);
      scheduleSave();
    },
    [scheduleSave]
  );

  const saveModelApi = useCallback(async (payload: ModelApiPayload) => {
    if (!settingsLoaded()) return "请先重新连接工作台并读取设置。";
    if (savingApiRef.current || checkingModel.current || runtimeRef.current.busy) return "请等当前操作结束后再保存。";
    savingApiRef.current = true;
    setModelApiSaving(true);
    try {
      // Only the dedicated call carries a credential. Verify the server's public readback.
      const result = await bridge.save_model_api(payload);
      if (!result.ok) return apiSaveError(result.error, payload);
      const status = result.environment?.modelApi ?? (await bridge.probe_environment(
        valuesRef.current.installation, valuesRef.current.resolve_home
      )).modelApi;
      const modelApi = publicModelApi(status);
      if (!status || modelApi.invalid || modelApi.enabled !== payload.enabled ||
          (payload.enabled && (!modelApi.hasKey || !sameModelTarget(modelApi, payload))) ||
          (payload.clearKey && modelApi.hasKey)) {
        return "未能确认所选协议、地址、模型或思考强度，请核对设置后重新保存。";
      }
      setEnvironment((prev) => ({ ...prev, modelApi }));
      if (!modelApi.enabled && valuesRef.current.analysis_mode === "ultra") setField("analysis_mode", "thorough");
      return "";
    } catch {
      return "无法确认保存结果，请检查桌面工作台连接后重试。";
    } finally {
      savingApiRef.current = false;
      setModelApiSaving(false);
    }
  }, [setField, settingsLoaded]);

  // Task payloads carry no API credentials. Reject a changed service before
  // passing any script or media paths to a worker that reads saved settings.
  const verifyTaskModel = useCallback(async () => {
    if (!settingsLoaded() || dirtyApiRef.current || savingApiRef.current || checkingModel.current) {
      throw new Error("请先完成模型设置，再开始任务。");
    }
    const expected = environment.modelApi;
    const values = valuesRef.current;
    const reason = modelBlockReason(expected, values.analysis_mode);
    if (reason) throw new Error(reason);
    checkingModel.current = true;
    let current;
    try {
      current = (await bridge.probe_environment(values.installation, values.resolve_home)).modelApi;
    } catch {
      throw new Error("无法核对模型设置，请检查工作台连接。");
    } finally {
      checkingModel.current = false;
    }
    const actual = publicModelApi(current);
    if (!current || actual.invalid || actual.enabled !== Boolean(expected?.enabled) ||
        (actual.enabled && (!expected || !actual.hasKey || !sameModelTarget(actual, expected)))) {
      if (current) {
        setEnvironment((prev) => ({ ...prev, modelApi: { ...publicModelApi(), invalid: true } }));
      }
      throw new Error("模型设置已变化或无法确认，任务未启动。请到「环境与高级」重新配置服务或清除密钥。");
    }
    if (!settingsLoaded() || dirtyApiRef.current || values !== valuesRef.current) throw new Error("任务设置已变化，请核对后重新开始。");
  }, [environment.modelApi, settingsLoaded]);

  const toggleTheme = useCallback(() => {
    cancelPendingSave();
    const nextTheme: ThemeMode = valuesRef.current.ui_theme === "dark" ? "light" : "dark";
    const next: FormValues = { ...valuesRef.current, ui_theme: nextTheme };
    valuesRef.current = next;
    setValues(next);
    if (initializedRef.current) queuePreferenceWrite(nextTheme);
    else earlyEdits.current.add("ui_theme");
  }, [cancelPendingSave, queuePreferenceWrite]);

  // Self-scheduling runtime polling loop while busy or catching up large log backlogs.
  // Never relies on status/progress deltas to reschedule, so quiet long-running steps keep polling reliably.
  const shouldPoll = ready && (runtime.busy || (Boolean(runtime.jobDir) && logBuffer.hasMore));

  useEffect(() => {
    if (!shouldPoll) return;
    let cancelled = false;
    let timerId: number | null = null;

    const scheduleNext = (ms: number) => {
      if (cancelled) return;
      timerId = window.setTimeout(() => {
        void tick();
      }, ms);
    };

    const tick = async () => {
      if (cancelled) return;
      const epoch = runtimeEpochRef.current;
      try {
        const snapshot = await bridge.poll_runtime(logOffsetRef.current);
        if (cancelled || epoch !== runtimeEpochRef.current) return;
        applyRuntimeSnapshot(snapshot);
        const stillBusy = snapshot.busy;
        const stillMore = Boolean(snapshot.jobDir) && Boolean(snapshot.log?.hasMore);
        if (!stillBusy && !stillMore) {
          return;
        }
        scheduleNext(stillMore ? 60 : 500);
      } catch {
        if (!cancelled && epoch === runtimeEpochRef.current) {
          scheduleNext(650);
        }
      }
    };

    scheduleNext(hasMoreRef.current ? 60 : 500);

    return () => {
      cancelled = true;
      if (timerId !== null) {
        window.clearTimeout(timerId);
      }
    };
  }, [shouldPoll, runtime.jobDir, pollGen, applyRuntimeSnapshot]);

  // Global workspace shortcuts
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (closeDialogOpenRef.current) return;
      if (event.ctrlKey && !event.altKey && !event.shiftKey && !event.metaKey) {
        const map: Record<string, NavView> = {
          "1": "new-job",
          "2": "progress",
          "3": "assets",
          "4": "environment",
          "5": "subtitle-tail",
          "6": "score",
        };
        if (map[event.key]) {
          event.preventDefault();
          setActiveView(map[event.key]);
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [setActiveView]);

  // Global drag-over prevention (prevent WebView2 navigating away, WITHOUT stopping drop propagation!)
  useEffect(() => {
    let dragDepth = 0;

    const hasFiles = (event: DragEvent) =>
      Array.from(event.dataTransfer?.types ?? []).includes("Files");

    const onDragEnter = (event: DragEvent) => {
      if (!hasFiles(event)) return;
      scriptDrop.current = null;
      event.preventDefault();
      dragDepth += 1;
      setIsDraggingGlobal(true);
    };

    const onDragOver = (event: DragEvent) => {
      if (!hasFiles(event)) return;
      event.preventDefault();
      if (event.dataTransfer) {
        event.dataTransfer.dropEffect = "copy";
      }
    };

    const onDragLeave = () => {
      dragDepth = Math.max(0, dragDepth - 1);
      if (dragDepth === 0) {
        setIsDraggingGlobal(false);
        setActiveDropField(null);
      }
    };

    const onDrop = (event: DragEvent) => {
      event.preventDefault();
      // IMPORTANT: Do NOT call event.stopPropagation() here so pywebview's
      // document-level drop listener receives the event and extracts pywebviewFullPath!
      // Remember the actual input while the host resolves absolute paths. Coordinates
      // can be missing or refer to another view by the time Python calls back.
      const field = event.target instanceof Element
        ? event.target.closest("[data-drop-field]")?.querySelector<HTMLInputElement>("input[data-script-revision]") : null;
      scriptDrop.current = field ? {
        input: field, count: event.dataTransfer?.files.length ?? 0, disabled: field.disabled, revision: field.dataset.scriptRevision,
      } : null;
      dragDepth = 0;
      setIsDraggingGlobal(false);
      // Delay clearing activeDropField slightly so Python's drop callback can use it as fallback
      window.setTimeout(() => setActiveDropField(null), 120);
    };

    window.addEventListener("dragenter", onDragEnter);
    window.addEventListener("dragover", onDragOver);
    window.addEventListener("dragleave", onDragLeave);
    window.addEventListener("drop", onDrop);
    return () => {
      window.removeEventListener("dragenter", onDragEnter);
      window.removeEventListener("dragover", onDragOver);
      window.removeEventListener("dragleave", onDragLeave);
      window.removeEventListener("drop", onDrop);
    };
  }, []);

  // Python -> JS callbacks (real file drop with absolute paths, Alt+F4 close confirm, maximize sync)
  useEffect(() => {
    window.__autoeditOnFileDrop = (
      files: DroppedFileInfo[],
      clientX: number | null,
      clientY: number | null
    ) => {
      setIsDraggingGlobal(false);
      const dropped = scriptDrop.current;
      scriptDrop.current = null;
      if (!files || files.length === 0) return;

      if (runtimeRef.current.busy) {
        setActiveDropField(null);
        toast.warning("任务运行期间已锁定设置", {
          description: "请等待当前任务结束或安全停止后再调整路径。",
        });
        return;
      }

      let fieldKey: DropField | null = null;
      if (dropped) {
        if (dropped.disabled || !dropped.input.isConnected || dropped.input.dataset.scriptRevision !== dropped.revision) {
          setActiveDropField(null);
          toast.warning("剧本输入框已锁定或工程已更新，请重新拖入。");
          return;
        }
        fieldKey = dropped.input.id === "score-script" ? "score-script" : "workspace-script";
      } else if (typeof clientX === "number" && typeof clientY === "number") {
        const hit = document.elementFromPoint(clientX, clientY);
        const dropZone = hit?.closest<HTMLElement>("[data-drop-field]");
        const attr = dropZone?.getAttribute("data-drop-field") as DropField | null;
        if (attr && (attr === "score-script" || attr === "workspace-script" || Object.hasOwn(FIELD_DROP_MODES, attr))) {
          fieldKey = attr;
        }
      }
      if (!fieldKey) {
        fieldKey = activeDropFieldRef.current;
      }
      setActiveDropField(null);

      if (!fieldKey) {
        toast.info("请将文件或文件夹拖放到具体的路径输入框内");
        return;
      }

      const item = files[0];
      if (fieldKey === "score-script" || fieldKey === "workspace-script") {
        const input = document.getElementById(fieldKey);
        if (!(input instanceof HTMLInputElement) || input.disabled) {
          toast.warning("当前无法更改剧本，请检查工程和任务状态。");
        } else if (files.length !== 1 || (dropped?.count ?? 0) > 1 || item.isDir || !item.isFile || !validScriptPath(item.path)) {
          toast.warning(SCRIPT_FORMAT_ERROR);
        } else {
          // Deliver the host's absolute path only to the mounted workspace field.
          input.dispatchEvent(new CustomEvent(SCRIPT_PATH_EVENT, { detail: item.path }));
        }
        return;
      }
      const spec = FIELD_DROP_MODES[fieldKey];

      if (spec.mode === "file" && item.isDir) {
        toast.warning(`${spec.label}需要选择文件`, {
          description: `拖入的「${item.name || basenameFromPath(item.path)}」是文件夹。`,
        });
        return;
      }
      if (spec.mode === "directory" && item.isFile) {
        toast.warning(`${spec.label}需要选择文件夹`, {
          description: `拖入的「${item.name || basenameFromPath(item.path)}」是单个文件。`,
        });
        return;
      }

      setField(fieldKey, item.path);
      toast.success(`已填入${spec.label}`, {
        description: item.name || basenameFromPath(item.path),
      });
    };

    window.__autoeditRequestClose = () => {
      setCloseDialogOpen(true);
    };

    window.__autoeditWindowStateChanged = (maximized: boolean) => {
      setIsMaximized(Boolean(maximized));
    };

    return () => {
      delete window.__autoeditOnFileDrop;
      delete window.__autoeditRequestClose;
      delete window.__autoeditWindowStateChanged;
    };
  }, [setField]);

  const pickPath = useCallback(
    async (key: PathFieldKey, picker: "file" | "directory") => {
      try {
        const result = await bridge.pick_path(key, picker, valuesRef.current[key]);
        if (!result.ok) {
          toast.error("打开选择器失败", { description: result.error });
          return;
        }
        if (!result.cancelled && result.path) {
          setField(key, result.path);
        }
      } catch (error) {
        toast.error("选择路径失败", {
          description: error instanceof Error ? error.message : String(error),
        });
      }
    },
    [setField]
  );

  const startJob = useCallback(() => submit("edit", async () => {
    if (!settingsLoaded() || runtimeRef.current.busy || savingApiRef.current || modelApiDirty || checkingModel.current) return;
    try {
      await verifyTaskModel();
    } catch (error) {
      toast.error("无法开始剪辑", { description: error instanceof Error ? error.message : "请检查模型设置。" });
      return;
    }
    if (!maySend() || runtimeRef.current.busy) return;
    cancelPendingSave();
    const seq = ++envReqSeqRef.current;
    try {
      const result = await bridge.start_job(valuesRef.current);
      if (result.environment) {
        applyEnvironment(result.environment, seq);
      }
      if (result.runtime) {
        runtimeEpochRef.current += 1;
        applyRuntimeSnapshot(result.runtime);
        setPollGen((n) => n + 1);
      }
      if (!result.ok) {
        const failedField = inferValidationField(result.error);
        if (failedField) {
          if (failedField === "resolve_home" || failedField === "installation" || failedField === "model_profile_file" || failedField === "picture_fixes_file") {
            setActiveView("environment");
            if (failedField === "installation" || failedField === "model_profile_file") {
              setEnvPathsExpanded(true);
            }
          } else if (failedField === "subtitle_template" || failedField === "tail_template" || failedField === "music_file" || failedField === "sfx_file") {
            setActiveView("assets");
          } else {
            setActiveView("new-job");
          }
          setValidationSignal((prev) => ({ field: failedField, nonce: prev.nonce + 1 }));
        }
        toast.error("请检查任务设置", { description: result.error });
        return;
      }
      setActiveView("progress");
      toast.success(valuesRef.current.plan_only ? "已开始生成剪辑计划" : "已开始自动剪辑", {
        description: result.runtime?.jobDirName ? `任务目录：${result.runtime.jobDirName}` : undefined,
      });
    } catch (error) {
      toast.error("剪辑任务启动失败", {
        description: error instanceof Error ? error.message : String(error),
      });
    }
  }), [submit, maySend, settingsLoaded, applyEnvironment, applyRuntimeSnapshot, cancelPendingSave, modelApiDirty, setActiveView, verifyTaskModel]);

  const resumeJob = useCallback(() => submit("resume", async () => {
    if (!settingsLoaded() || runtimeRef.current.busy) return;
    if (savingApiRef.current || modelApiDirty || checkingModel.current) return;
    cancelPendingSave();
    const seq = ++envReqSeqRef.current;
    try {
      const result = await bridge.resume_job(valuesRef.current);
      if (result.environment) {
        applyEnvironment(result.environment, seq);
      }
      if (result.runtime) {
        runtimeEpochRef.current += 1;
        applyRuntimeSnapshot(result.runtime);
        setPollGen((n) => n + 1);
      }
      if (!result.ok) {
        toast.error("无法继续任务", { description: result.error });
        return;
      }
      setActiveView("progress");
      toast.success("已恢复任务执行");
    } catch (error) {
      toast.error("继续任务失败", {
        description: error instanceof Error ? error.message : String(error),
      });
    }
  }), [submit, applyEnvironment, applyRuntimeSnapshot, cancelPendingSave, modelApiDirty, setActiveView, settingsLoaded]);

  const requestStop = useCallback(async () => {
    try {
      const result = await bridge.request_stop();
      if (result.runtime) {
        applyRuntimeSnapshot(result.runtime);
      }
      if (!result.ok) {
        toast.error("无法请求安全停止", { description: result.error });
        return;
      }
      toast.info("已提交安全停止请求", {
        description: "当前步骤结束后会保存工作记录并退出。",
      });
    } catch (error) {
      toast.error("安全停止失败", {
        description: error instanceof Error ? error.message : String(error),
      });
    }
  }, [applyRuntimeSnapshot]);

  const loadExistingTask = useCallback(() => submit("load", async () => {
    if (!settingsLoaded() || runtimeRef.current.busy) return;
    if (savingApiRef.current || modelApiDirty) {
      toast.warning("请先完成模型设置，再载入任务。");
      return;
    }
    try {
      const result = await bridge.load_existing_task(valuesRef.current.output_root);
      if (!result.ok) {
        toast.error("无法载入任务", { description: result.error });
        return;
      }
      if (result.cancelled) return;
      if (result.runtime) {
        runtimeEpochRef.current += 1;
        applyRuntimeSnapshot(result.runtime);
        setPollGen((n) => n + 1);
        setActiveView("progress");
        toast.success("已载入历史任务", {
          description: result.runtime.jobDirName || undefined,
        });
      }
    } catch (error) {
      toast.error("载入任务失败", {
        description: error instanceof Error ? error.message : String(error),
      });
    }
  }), [submit, applyRuntimeSnapshot, modelApiDirty, setActiveView, settingsLoaded]);

  const openFolder = useCallback(async () => {
    const result = await bridge.open_folder();
    if (!result.ok) {
      toast.error("无法打开目录", { description: result.error });
    }
  }, []);

  const openLogFile = useCallback(async () => {
    const result = await bridge.open_log_file();
    if (!result.ok) {
      toast.error("无法打开日志文件", { description: result.error });
    }
  }, []);

  const minimizeWindow = useCallback(async () => {
    await bridge.window_minimize();
  }, []);

  const toggleMaximizeWindow = useCallback(async () => {
    if (windowSizePending.current) return;
    windowSizePending.current = true;
    let confirmed = isMaximized;
    try {
      // Update the glyph before WebView2 starts resizing its drawing surface.
      flushSync(() => setIsMaximized(!isMaximized));
      const result = await bridge.window_toggle_maximize();
      if (typeof result.isMaximized === "boolean") confirmed = result.isMaximized;
      if (!result.ok) throw new Error(result.error);
    } catch (error) {
      toast.error("无法调整窗口大小", { description: error instanceof Error ? error.message : undefined });
    } finally {
      setIsMaximized(confirmed);
      windowSizePending.current = false;
    }
  }, [isMaximized]);

  const startWindowDrag = useCallback(async () => {
    const result = await bridge.window_start_drag();
    if (typeof result?.isMaximized === "boolean") {
      setIsMaximized(result.isMaximized);
    }
  }, []);

  const requestCloseWindow = useCallback(async () => {
    cancelPendingSave();
    await flushScriptWrites();
    // The host merges partial preferences. Never overwrite unread fields with UI defaults.
    const values = settingsLoaded() ? valuesRef.current :
      Object.fromEntries([...earlyEdits.current].map(key => [key, valuesRef.current[key]]));
    const result = await bridge.window_request_close(values);
    if (result.needsConfirm) {
      setCloseDialogOpen(true);
    } else if (result.alreadyStopping) {
      toast.info("正在等待当前步骤安全停止后自动关闭窗口");
    }
  }, [cancelPendingSave, settingsLoaded]);

  const confirmStopAndClose = useCallback(async () => {
    setCloseDialogOpen(false);
    await flushScriptWrites();
    const result = await bridge.window_confirm_stop_and_close();
    if (result.runtime) {
      applyRuntimeSnapshot(result.runtime);
    }
    if (!result.ok) {
      toast.error("无法请求安全停止", { description: result.error });
    } else {
      toast.info("将在当前步骤结束后自动关闭窗口");
    }
  }, [applyRuntimeSnapshot]);

  const displayedLogLines = useMemo(() => {
    if (logBuffer.partial) {
      return [...logBuffer.lines, redactModelText(logBuffer.partial)];
    }
    return logBuffer.lines;
  }, [logBuffer.lines, logBuffer.partial]);

  const logTotalLines = logBuffer.totalCompleteLines + (logBuffer.partial ? 1 : 0);
  const logBaseLine = Math.max(1, logBuffer.totalCompleteLines - logBuffer.lines.length + 1);

  const value = useMemo<AppContextValue>(
    () => ({
      ready,
      bootError,
      retryBoot,
      activity,
      version,
      activeView,
      setActiveView,
      values,
      setField,
      validationSignal,
      theme: values.ui_theme,
      toggleTheme,
      environment,
      modelApiSaving,
      modelApiDirty,
      setModelApiDirty,
      saveModelApi,
      verifyTaskModel,
      envPathsExpanded,
      setEnvPathsExpanded,
      runtime,
      logLines: displayedLogLines,
      logSeq: logBuffer.seq,
      logTotalLines,
      logResetCount: logBuffer.resetCount,
      logBaseLine,
      logTotalSize: logBuffer.totalSize,
      logHasMore: logBuffer.hasMore,
      isMaximized,
      closeDialogOpen,
      setCloseDialogOpen,
      isDraggingGlobal,
      activeDropField,
      setActiveDropField,
      pickPath,
      startJob,
      resumeJob,
      requestStop,
      loadExistingTask,
      openFolder,
      openLogFile,
      minimizeWindow,
      toggleMaximizeWindow,
      startWindowDrag,
      requestCloseWindow,
      confirmStopAndClose,
    }),
    [
      ready,
      bootError,
      retryBoot,
      activity,
      version,
      activeView,
      setActiveView,
      values,
      setField,
      validationSignal,
      toggleTheme,
      environment,
      modelApiSaving,
      modelApiDirty,
      setModelApiDirty,
      saveModelApi,
      verifyTaskModel,
      envPathsExpanded,
      runtime,
      displayedLogLines,
      logBuffer.seq,
      logTotalLines,
      logBuffer.resetCount,
      logBaseLine,
      logBuffer.totalSize,
      logBuffer.hasMore,
      isMaximized,
      closeDialogOpen,
      isDraggingGlobal,
      activeDropField,
      pickPath,
      startJob,
      resumeJob,
      requestStop,
      loadExistingTask,
      openFolder,
      openLogFile,
      minimizeWindow,
      toggleMaximizeWindow,
      startWindowDrag,
      requestCloseWindow,
      confirmStopAndClose,
    ]
  );

  return <AppContext.Provider value={value}>{children}</AppContext.Provider>;
}

export function useAppStore(): AppContextValue {
  const ctx = useContext(AppContext);
  if (!ctx) {
    throw new Error("useAppStore must be used within AppProvider");
  }
  return ctx;
}
