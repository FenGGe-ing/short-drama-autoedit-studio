export type ThemeMode = "dark" | "light";

export type AnalysisMode = "balanced" | "thorough" | "ultra";
export type ReasoningEffort = "off" | "low" | "medium" | "high" | "xhigh" | "max" | "auto" | "none";

export type NavView = "new-job" | "subtitle-tail" | "score" | "progress" | "assets" | "environment";

export type PathFieldKey =
  | "installation"
  | "resolve_home"
  | "script"
  | "media_root"
  | "output_root"
  | "subtitle_template"
  | "tail_template"
  | "music_file"
  | "sfx_file"
  | "model_profile_file"
  | "picture_fixes_file";

export type PickerMode = "file" | "directory" | "either";

export interface FormValues {
  installation: string;
  resolve_home: string;
  title: string;
  script: string;
  media_root: string;
  episode_selection: string;
  output_root: string;
  subtitle_template: string;
  tail_template: string;
  music_file: string;
  sfx_file: string;
  analysis_mode: AnalysisMode;
  model_profile_file: string;
  picture_fixes_file: string;
  plan_only: boolean;
  ui_theme: ThemeMode;
}

export interface ModelApiStatus {
  enabled: boolean;
  protocol: "responses" | "anthropic";
  baseUrl: string;
  model: string;
  reasoningEffort: ReasoningEffort;
  hasKey: boolean;
  invalid?: boolean;
}

// Only the explicit save and connection test commands can carry a credential.
export interface ModelApiPayload extends Omit<ModelApiStatus, "hasKey" | "invalid"> {
  apiKey?: string;
  clearKey?: boolean;
}

export interface ModelApiTestResult {
  ok: boolean;
  message?: string;
  error?: string;
}

export interface EnvironmentStatus {
  installationDetected: string;
  resolveDetected: string;
  hasAsrRuntime: boolean;
  hasResolve: boolean;
  hasBundledModel: boolean;
  bundledModelLabel: string;
  modelApi?: ModelApiStatus;
  jobScriptExists: boolean;
}

export interface EpisodeBinding {
  project?: string;
  project_uid?: string;
  timeline?: string;
  timeline_uid?: string;
  creation_date?: string;
}

export interface EpisodeItem {
  index: number;
  episode: string;
  name: string;
  rawState: string;
  stateLabel: string;
  detail: string;
  modelDetail?: string;
  binding?: EpisodeBinding | null;
}

export interface RecoveryAction {
  flag: "--resume" | "--resume-native";
  label: string;
}

export interface LogChunk {
  reset: boolean;
  chunk: string;
  offset: number;
  totalSize: number;
  hasMore: boolean;
}

export interface RuntimeSnapshot {
  busy: boolean;
  cancelRequested: boolean;
  waitingForResumeStatus: boolean;
  closeWhenFinished: boolean;
  jobDir: string | null;
  jobDirName: string | null;
  state: string;
  stateLabel: string;
  message: string;
  progress: number;
  episodes: EpisodeItem[];
  hasResultDir: boolean;
  hasLogFile: boolean;
  drpPath: string | null;
  recoveryAction: RecoveryAction | null;
  footerNotice: string;
  log?: LogChunk;
}

export interface InitialStateResponse {
  version: string;
  preferences: FormValues;
  environment: EnvironmentStatus;
  runtime: RuntimeSnapshot;
  windowState: {
    isMaximized: boolean;
  };
}

export interface ActionResult {
  ok: boolean;
  error?: string;
  cancelled?: boolean;
  path?: string | null;
  runtime?: RuntimeSnapshot;
  environment?: EnvironmentStatus;
  isMaximized?: boolean;
  needsConfirm?: boolean;
  alreadyStopping?: boolean;
}

export interface DroppedFileInfo {
  path: string;
  name: string;
  isDir: boolean;
  isFile: boolean;
  exists: boolean;
}

export interface DesktopBackdropInfo {
  ok: boolean;
  mode: "acrylic" | "preview";
  osBuild: number;
}

export type ResizeEdge = "n" | "s" | "e" | "w" | "ne" | "nw" | "se" | "sw";

export const DEFAULT_FORM_VALUES: FormValues = {
  installation: "",
  resolve_home: "",
  title: "",
  script: "",
  media_root: "",
  episode_selection: "",
  output_root: "",
  subtitle_template: "",
  tail_template: "",
  music_file: "",
  sfx_file: "",
  analysis_mode: "balanced",
  model_profile_file: "",
  picture_fixes_file: "",
  plan_only: false,
  ui_theme: "dark",
};

export const INITIAL_RUNTIME: RuntimeSnapshot = {
  busy: false,
  cancelRequested: false,
  waitingForResumeStatus: false,
  closeWhenFinished: false,
  jobDir: null,
  jobDirName: null,
  state: "idle",
  stateLabel: "等待开始",
  message: "完成任务设置后即可运行。",
  progress: 0,
  episodes: [],
  hasResultDir: false,
  hasLogFile: false,
  drpPath: null,
  recoveryAction: null,
  footerNotice: "每次运行会在输出目录创建独立的任务文件夹。",
};
