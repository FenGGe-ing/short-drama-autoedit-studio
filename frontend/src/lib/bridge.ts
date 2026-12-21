import {
  DEFAULT_FORM_VALUES,
  INITIAL_RUNTIME,
  type ActionResult,
  type DesktopBackdropInfo,
  type EnvironmentStatus,
  type FormValues,
  type InitialStateResponse,
  type ModelApiPayload,
  type ModelApiTestResult,
  type PathFieldKey,
  type ResizeEdge,
  type RuntimeSnapshot,
  type ThemeMode,
} from "./types";
import { version } from "../../package.json";
import { effortSummary, isDeepSeekFlash, publicModelApi } from "./modelApi";
import type { RequestScoreWorkspace } from "./scoreWorkspace";
import type { SubtitleAction, SubtitleResponse } from "@/lib/subtitleWorkspace";
import type { RequestVirtualLibrary } from "./virtualLibrary";
import type { RequestWorkspaceScript } from "./workspaceScript";

export const UI_VERSION = `v${version}`;

interface PyWebViewApi {
  virtual_library_request?: RequestVirtualLibrary;
  workspace_script_request?: RequestWorkspaceScript;
  score_workspace_request?: RequestScoreWorkspace;
  subtitle_workspace?(action: SubtitleAction, payload?: object): Promise<SubtitleResponse>;
  get_initial_state(): Promise<InitialStateResponse>;
  get_desktop_backdrop(): Promise<DesktopBackdropInfo>;
  save_preferences(values: FormValues): Promise<ActionResult>;
  save_model_api(payload: ModelApiPayload): Promise<ActionResult>;
  test_model_api(payload: ModelApiPayload): Promise<ModelApiTestResult>;
  probe_environment(installation: string, resolveHome: string): Promise<EnvironmentStatus>;
  pick_path(fieldKey: PathFieldKey, picker: "file" | "directory", currentValue: string): Promise<ActionResult>;
  start_job(values: FormValues): Promise<ActionResult>;
  resume_job(values: FormValues): Promise<ActionResult>;
  request_stop(): Promise<ActionResult>;
  poll_runtime(logOffset: number): Promise<RuntimeSnapshot>;
  load_existing_task(currentOutputRoot: string): Promise<ActionResult>;
  open_folder(): Promise<ActionResult>;
  open_log_file(): Promise<ActionResult>;
  window_minimize(): Promise<ActionResult>;
  window_toggle_maximize(): Promise<ActionResult>;
  window_start_drag(): Promise<ActionResult>;
  window_start_resize(edge: ResizeEdge): Promise<ActionResult>;
  window_set_theme(theme: ThemeMode): Promise<ActionResult>;
  window_request_close(values: Partial<FormValues>): Promise<ActionResult>;
  window_confirm_stop_and_close(): Promise<ActionResult>;
}

declare global {
  interface Window {
    pywebview?: {
      api?: PyWebViewApi;
    };
    __autoeditOnFileDrop?: (
      files: Array<{
        path: string;
        name: string;
        isDir: boolean;
        isFile: boolean;
        exists: boolean;
      }>,
      clientX: number | null,
      clientY: number | null
    ) => void;
    __autoeditRequestClose?: () => void;
    __autoeditWindowStateChanged?: (isMaximized: boolean) => void;
  }
}

let cachedDesktopMode: boolean | null = null;

export function isDesktopHost(): boolean {
  if (cachedDesktopMode !== null) {
    return cachedDesktopMode;
  }
  return Boolean(window.pywebview?.api);
}

export function waitForBridge(timeoutMs = 2500): Promise<boolean> {
  if (window.pywebview?.api) {
    cachedDesktopMode = true;
    return Promise.resolve(true);
  }
  return new Promise((resolve) => {
    let settled = false;
    const finish = (ready: boolean) => {
      if (settled) return;
      settled = true;
      cachedDesktopMode = ready;
      window.removeEventListener("pywebviewready", onReady);
      resolve(ready);
    };
    const onReady = () => finish(Boolean(window.pywebview?.api));
    window.addEventListener("pywebviewready", onReady);
    window.setTimeout(() => finish(Boolean(window.pywebview?.api)), timeoutMs);
  });
}

// === Rich Browser Dev Mock Bridge (used only when running Vite in a standalone browser) ===
const MOCK_STORAGE_KEY = "autoedit_studio_mock_prefs_v023";

function loadMockPrefs(): FormValues {
  try {
    const raw = localStorage.getItem(MOCK_STORAGE_KEY);
    if (raw) {
      return { ...DEFAULT_FORM_VALUES, ...JSON.parse(raw) };
    }
  } catch {
    // ignore storage errors
  }
  return {
    ...DEFAULT_FORM_VALUES,
    installation: "D:\\自动剪辑工作台_v0.2.3_便携版",
    resolve_home: "C:\\Program Files\\Blackmagic Design\\DaVinci Resolve",
    title: "示例短剧",
    episode_selection: "1-4",
  };
}

let mockPrefs: FormValues = loadMockPrefs();
let mockRuntime: RuntimeSnapshot = { ...INITIAL_RUNTIME };
let mockLogLines: string[] = [];
let mockStep = 0;
let mockMaximized = false;
// Preview mode remembers public metadata only, for this page's lifetime.
let mockModelApi = publicModelApi();

function previewFlashProgress(step: number) {
  if (!mockModelApi.enabled || !isDeepSeekFlash(mockModelApi) || step <= 0) return;
  const requests = Math.min(step, 3);
  return `预览示例 · ${mockModelApi.model} · ${effortSummary(mockModelApi)} · 请求 ${requests}/3\n输入 ${requests * 800} tokens · 输出 ${requests * 60} tokens`;
}

const mockScripts = new Map<string, string>();
const mockApi: PyWebViewApi = {
  workspace_script_request: async (...args) => {
    const [action, payload] = args;
    const key = payload.scope + "/" + payload.project_id;
    if (action === "set") {
      if (payload.path) mockScripts.set(key, payload.path);
      else mockScripts.delete(key);
    }
    const path = mockScripts.get(key) ?? "";
    return { ok: true, path, exists: Boolean(path) };
  },
  virtual_library_request: async (...args) => (await import("./virtualLibraryMock")).previewLibrary(...args),
  async get_initial_state(): Promise<InitialStateResponse> {
    mockPrefs = loadMockPrefs();
    return {
      version: UI_VERSION,
      preferences: mockPrefs,
      environment: {
        installationDetected: mockPrefs.installation || "D:\\自动剪辑工作台_v0.2.3_便携版",
        resolveDetected: mockPrefs.resolve_home || "C:\\Program Files\\Blackmagic Design\\DaVinci Resolve",
        hasAsrRuntime: Boolean(mockPrefs.installation),
        hasResolve: Boolean(mockPrefs.resolve_home),
        hasBundledModel: true,
        bundledModelLabel: "Qwen4-35B-A3B (内置)",
        modelApi: mockModelApi,
        jobScriptExists: true,
      },
      runtime: mockRuntime,
      windowState: { isMaximized: mockMaximized },
    };
  },

  async get_desktop_backdrop(): Promise<DesktopBackdropInfo> {
    return {
      ok: true,
      mode: "preview",
      osBuild: 19045,
    };
  },

  async save_preferences(values: FormValues): Promise<ActionResult> {
    mockPrefs = { ...values };
    try {
      localStorage.setItem(MOCK_STORAGE_KEY, JSON.stringify(mockPrefs));
    } catch {
      // ignore
    }
    return {
      ok: true,
      environment: await mockApi.probe_environment(values.installation, values.resolve_home),
    };
  },

  async save_model_api({ enabled, protocol, baseUrl, model, reasoningEffort, apiKey, clearKey }) {
    if (clearKey) {
      mockModelApi = publicModelApi();
    } else if (!enabled) {
      mockModelApi = { ...mockModelApi, enabled: false };
    } else {
      const reuse = mockModelApi.hasKey && protocol === mockModelApi.protocol && baseUrl === mockModelApi.baseUrl;
      if (!apiKey && !reuse) return { ok: false, error: "请填写 API Key。" };
      const status = publicModelApi({ enabled, protocol, baseUrl, model, reasoningEffort, hasKey: true });
      if (status.invalid) return { ok: false, error: "模型 API 配置或思考档位不可用。" };
      mockModelApi = status;
    }
    return { ok: true, environment: await mockApi.probe_environment(mockPrefs.installation, mockPrefs.resolve_home) };
  },

  async test_model_api({ enabled, protocol, baseUrl, model, reasoningEffort }) {
    const status = publicModelApi({ enabled, protocol, baseUrl, model, reasoningEffort, hasKey: false });
    if (status.invalid) return { ok: false, error: "模型 API 配置或思考档位不可用。" };
    const selection = isDeepSeekFlash(status) ? `当前选择「${effortSummary(status)}」。` : "";
    return { ok: false, error: selection + "预览模式不连接外部服务，请在桌面工作台测试。" };
  },

  async probe_environment(installation: string, resolveHome: string): Promise<EnvironmentStatus> {
    return {
      installationDetected: installation || "D:\\自动剪辑工作台_v0.2.3_便携版",
      resolveDetected: resolveHome || "C:\\Program Files\\Blackmagic Design\\DaVinci Resolve",
      hasAsrRuntime: Boolean(installation.trim()),
      hasResolve: Boolean(resolveHome.trim()),
      hasBundledModel: Boolean(installation.trim()),
      bundledModelLabel: "Qwen4-35B-A3B (内置)",
      modelApi: mockModelApi,
      jobScriptExists: true,
    };
  },

  async pick_path(fieldKey: PathFieldKey, picker: "file" | "directory"): Promise<ActionResult> {
    const samples: Record<PathFieldKey, string> = {
      installation: "D:\\自动剪辑工作台_v0.2.3_便携版",
      resolve_home: "C:\\Program Files\\Blackmagic Design\\DaVinci Resolve",
      script: "D:\\项目\\剧本\\示例短剧_终稿.docx",
      media_root: "D:\\项目\\分集素材",
      output_root: "D:\\项目\\自动剪辑输出",
      subtitle_template: "D:\\模板\\竖屏字幕样式.preset",
      tail_template: "D:\\大素材\\尾帧.mov",
      music_file: picker === "directory" ? "D:\\大素材\\配乐库" : "D:\\大素材\\README.md",
      sfx_file: picker === "directory" ? "D:\\大素材\\音效库" : "D:\\大素材\\README.md",
      model_profile_file: "D:\\模型配置\\custom-profile.json",
      picture_fixes_file: "D:\\项目\\第2集画面修正.json",
    };
    return { ok: true, path: samples[fieldKey], cancelled: false };
  },

  async start_job(values: FormValues): Promise<ActionResult> {
    mockPrefs = { ...values };
    const env = await mockApi.probe_environment(values.installation, values.resolve_home);
    if (!values.episode_selection.trim()) {
      return { ok: false, error: "请填写集数，例如 1-5 或 1、3、5。", environment: env };
    }
    if (!values.script.trim() || !values.media_root.trim() || !values.output_root.trim()) {
      return { ok: false, error: "请先选择剧本、分集素材目录与输出目录。", environment: env };
    }
    mockStep = 0;
    mockLogLines = [
      "[预览模式] 任务目录 D:\\项目\\自动剪辑输出\\自动剪辑_20261209_161000_demo",
      "[预览模式] 正在检查素材、决策模型和运行组件…",
    ];
    mockRuntime = {
      busy: true,
      cancelRequested: false,
      waitingForResumeStatus: false,
      closeWhenFinished: false,
      jobDir: "D:\\项目\\自动剪辑输出\\自动剪辑_20261209_161000_demo",
      jobDirName: "自动剪辑_20261209_161000_demo",
      state: "starting",
      stateLabel: "正在启动",
      message: "正在读取任务设置和运行环境。",
      progress: 4,
      episodes: [
        { index: 0, episode: "1", name: "第 1 集", rawState: "queued", stateLabel: "等待处理", detail: "等待处理" },
        { index: 1, episode: "2", name: "第 2 集", rawState: "queued", stateLabel: "等待处理", detail: "等待处理" },
      ],
      hasResultDir: false,
      hasLogFile: true,
      drpPath: null,
      recoveryAction: null,
      footerNotice: "当前任务文件夹  自动剪辑_20261209_161000_demo",
      log: { reset: true, chunk: mockLogLines.join("\n") + "\n", offset: 1, totalSize: 1, hasMore: false },
    };
    return { ok: true, runtime: mockRuntime, environment: env };
  },

  async resume_job(values: FormValues): Promise<ActionResult> {
    mockPrefs = { ...values };
    const env = await mockApi.probe_environment(values.installation, values.resolve_home);
    mockStep = 4;
    mockRuntime = {
      ...mockRuntime,
      busy: true,
      state: "starting",
      stateLabel: "正在启动",
      message: "正在读取保存的任务记录。",
      recoveryAction: null,
    };
    return { ok: true, runtime: mockRuntime, environment: env };
  },

  async request_stop(): Promise<ActionResult> {
    mockRuntime = {
      ...mockRuntime,
      cancelRequested: true,
      stateLabel: "正在安全停止",
      footerNotice: "已提交停止请求。当前步骤会先结束并保存工作记录。",
    };
    return { ok: true, runtime: mockRuntime };
  },

  async poll_runtime(logOffset: number): Promise<RuntimeSnapshot> {
    if (mockRuntime.busy) {
      mockStep += 1;
      if (mockRuntime.cancelRequested && mockStep >= 2) {
        mockLogLines.push("[预览模式] 检测到安全停止请求，已保存当前工作记录。");
        mockRuntime = {
          ...mockRuntime,
          busy: false,
          cancelRequested: false,
          state: "cancelled",
          stateLabel: "已停止",
          message: "任务已在当前步骤结束后安全停止。",
          recoveryAction: { flag: "--resume", label: "续跑任务" },
        };
      } else if (mockStep >= 6) {
        mockLogLines.push("[预览模式] 第 2 集剪辑核对完成，所有分集已处理完毕。");
        mockRuntime = {
          ...mockRuntime,
          busy: false,
          state: "completed",
          stateLabel: "已完成",
          progress: 100,
          message: mockPrefs.plan_only
            ? "已保存 2/2 集剪辑决定。"
            : "已保存 2/2 集时间线。共享工程已回导核对。",
          hasResultDir: !mockPrefs.plan_only,
          recoveryAction: mockPrefs.plan_only ? { flag: "--resume-native", label: "写入达芬奇" } : null,
          episodes: [
            {
              index: 0,
              episode: "1",
              name: "第 1 集",
              rawState: "completed",
              stateLabel: "已完成",
              modelDetail: previewFlashProgress(3),
              detail:
                "剧本216字，已上字幕220字，共34条，源声逐字对应207字，含剧本外的原声口语4字。1 项待复核，已标在时间线的 1 处。配乐 2 段。本集尾帧：内置尾帧模板。",
              binding: {
                project: "示例短剧_多集剪辑_demo",
                timeline: "1",
                creation_date: "2026-12-09T16:10:42+08:00",
              },
            },
            {
              index: 1,
              episode: "2",
              name: "第 2 集",
              rawState: "completed",
              stateLabel: "已完成",
              modelDetail: previewFlashProgress(3),
              detail: "剧本198字，已上字幕198字，共29条，源声逐字对应192字。配乐 3 段，音效 4 处已核对。",
              binding: {
                project: "示例短剧_多集剪辑_demo",
                timeline: "2",
                creation_date: "2026-12-09T16:11:05+08:00",
              },
            },
          ],
        };
      } else {
        const pct = Math.min(92, mockStep * 16);
        mockLogLines.push(`[预览模式] 正在分析镜头与对白对齐 (${pct}%)…`);
        mockRuntime = {
          ...mockRuntime,
          state: "running",
          stateLabel: mockRuntime.cancelRequested ? "正在安全停止" : "运行中",
          progress: pct,
          message: `第 ${mockStep <= 3 ? 1 : 2} 集正在准备剪辑 (${mockStep <= 3 ? "1/2" : "2/2"})`,
          episodes: [
            {
              index: 0,
              episode: "1",
              name: "第 1 集",
              rawState: mockStep > 3 ? "ready" : "running",
              stateLabel: mockStep > 3 ? "计划已生成" : "运行中",
              modelDetail: previewFlashProgress(mockStep),
              detail: mockStep > 3 ? "剪辑决定已保存，等待写入工程" : "正在核对剧本、画面和剪辑点",
            },
            {
              index: 1,
              episode: "2",
              name: "第 2 集",
              rawState: mockStep > 3 ? "running" : "queued",
              stateLabel: mockStep > 3 ? "运行中" : "等待处理",
              modelDetail: previewFlashProgress(mockStep - 3),
              detail: mockStep > 3 ? "正在核对剧本、画面和剪辑点" : "等待处理",
            },
          ],
        };
      }
    }
    const fullText = mockLogLines.join("\n") + (mockLogLines.length ? "\n" : "");
    const chunk = logOffset < fullText.length ? fullText.slice(logOffset) : "";
    return {
      ...mockRuntime,
      log: {
        reset: false,
        chunk,
        offset: fullText.length,
        totalSize: fullText.length,
        hasMore: false,
      },
    };
  },

  async load_existing_task(): Promise<ActionResult> {
    mockLogLines = [
      "任务目录 D:\\验收\\v0.2.2\\完整包实机",
      "正在检查本地素材、模型和达芬奇组件",
      "正在核对各集的源文件和可复用的语音证据",
      "第4集正在准备剪辑（1/1）",
      "正在建立多集达芬奇工程",
      "已保存 1/1 集时间线。共享工程已回导核对。",
    ];
    const fullText = mockLogLines.join("\n") + "\n";
    mockRuntime = {
      busy: false,
      cancelRequested: false,
      waitingForResumeStatus: false,
      closeWhenFinished: false,
      jobDir: "D:\\验收\\v0.2.2\\完整包实机",
      jobDirName: "完整包实机",
      state: "completed",
      stateLabel: "已完成",
      message: "已保存 1/1 集时间线。共享工程已回导核对。",
      progress: 100,
      episodes: [
        {
          index: 0,
          episode: "4",
          name: "第 4 集",
          rawState: "completed",
          stateLabel: "已完成",
          detail:
            "剧本216字，已上字幕220字，共34条，源声逐字对应207字，含剧本外的原声口语4字。1 项待复核，已标在时间线的 1 处。 配乐 2 段。 隔离后同期声待核对。 本集尾帧：剪辑插件原版。",
          binding: {
            project: "第4集 v0.2.2 验收_多集剪辑_2fd3130c22",
            timeline: "4",
            creation_date: "2026-12-09T23:21:52+08:00",
          },
        },
      ],
      hasResultDir: true,
      hasLogFile: true,
      drpPath: "D:\\验收\\v0.2.2\\完整包实机\\成品\\第4集 v0.2.2 验收_多集剪辑_2fd3130c22.drp",
      recoveryAction: null,
      footerNotice: "已载入任务文件夹  完整包实机",
      log: { reset: true, chunk: fullText, offset: fullText.length, totalSize: fullText.length, hasMore: false },
    };
    return { ok: true, cancelled: false, runtime: mockRuntime };
  },

  async open_folder(): Promise<ActionResult> {
    return { ok: true };
  },

  async open_log_file(): Promise<ActionResult> {
    return { ok: true };
  },

  async window_minimize(): Promise<ActionResult> {
    return { ok: true };
  },

  async window_toggle_maximize(): Promise<ActionResult> {
    mockMaximized = !mockMaximized;
    return { ok: true, isMaximized: mockMaximized };
  },

  async window_start_drag(): Promise<ActionResult> {
    if (mockMaximized) {
      mockMaximized = false;
    }
    return { ok: true, isMaximized: mockMaximized };
  },

  async window_start_resize(): Promise<ActionResult> {
    return { ok: true };
  },

  async window_set_theme(): Promise<ActionResult> {
    return { ok: true };
  },

  async window_request_close(): Promise<ActionResult> {
    if (mockRuntime.busy) {
      return { ok: true, needsConfirm: true };
    }
    return { ok: true, needsConfirm: false };
  },

  async window_confirm_stop_and_close(): Promise<ActionResult> {
    await mockApi.request_stop();
    mockRuntime = { ...mockRuntime, closeWhenFinished: true };
    return { ok: true, runtime: mockRuntime };
  },
};

function api(): PyWebViewApi {
  return window.pywebview?.api ?? mockApi;
}

export const bridge: PyWebViewApi & {
  score_workspace_request: RequestScoreWorkspace;
  virtual_library_request: RequestVirtualLibrary;
  workspace_script_request: RequestWorkspaceScript;
} = {
  workspace_script_request: (...args) => (isDesktopHost() ? window.pywebview?.api : mockApi)?.workspace_script_request?.(...args) ??
    Promise.resolve({ ok: false, path: "", exists: false, error: "当前工作台不支持按工程记忆剧本，请更新工作台。" }),
  virtual_library_request: (...args) => (isDesktopHost() ? window.pywebview?.api : mockApi)?.virtual_library_request?.(...args) ??
    Promise.resolve({ ok: false, error: "工作台未提供虚拟素材库，请更新桌面工作台后重试。" }),
  score_workspace_request: (action, payload) => api().score_workspace_request?.(action, payload) ??
    Promise.resolve({
      ok: false, busy: false, active_job_id: null, error: "请在已合入自动配乐音效更新的桌面工作台中使用此功能。",
    }),
  subtitle_workspace: (action, payload) => api().subtitle_workspace?.(action, payload) ??
    Promise.resolve({ ok: false, busy: false, error: "请在桌面工作台中打开字幕尾帧工作区。" }),
  get_initial_state: () => api().get_initial_state(),
  get_desktop_backdrop: () => api().get_desktop_backdrop(),
  save_preferences: (values) => api().save_preferences(values),
  save_model_api: (payload) => (isDesktopHost() ? window.pywebview?.api : mockApi)?.save_model_api?.(payload) ??
    Promise.resolve({ ok: false, error: "请更新桌面工作台。" }),
  test_model_api: (payload) => (isDesktopHost() ? window.pywebview?.api : mockApi)?.test_model_api?.(payload) ??
    Promise.resolve({ ok: false, error: "当前工作台不支持连接测试，请更新桌面工作台。" }),
  probe_environment: (installation, resolveHome) => api().probe_environment(installation, resolveHome),
  pick_path: (fieldKey, picker, currentValue) => api().pick_path(fieldKey, picker, currentValue),
  start_job: (values) => api().start_job(values),
  resume_job: (values) => api().resume_job(values),
  request_stop: () => api().request_stop(),
  poll_runtime: (logOffset) => api().poll_runtime(logOffset),
  load_existing_task: (currentOutputRoot) => api().load_existing_task(currentOutputRoot),
  open_folder: () => api().open_folder(),
  open_log_file: () => api().open_log_file(),
  window_minimize: () => api().window_minimize(),
  window_toggle_maximize: () => api().window_toggle_maximize(),
  window_start_drag: () => api().window_start_drag(),
  window_start_resize: (edge) => api().window_start_resize(edge),
  window_set_theme: (theme) => api().window_set_theme(theme),
  window_request_close: (values) => api().window_request_close(values),
  window_confirm_stop_and_close: () => api().window_confirm_stop_and_close(),
};
