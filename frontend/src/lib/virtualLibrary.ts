export type AudioRole = "music" | "sfx";
export type LibraryRole = AudioRole | "auto";
export type LibraryKind = AudioRole | "ignore";

export interface LibraryRoot {
  path: string;
  role: LibraryRole;
  online: boolean;
  count: number;
}

export interface LibraryState {
  enabled: boolean;
  busy: boolean;
  phase: string;
  message: string;
  roots: LibraryRoot[];
  // Imported classifications and bundled effects are not indexed local files.
  imported?: number;
  bundled_sfx?: number;
  counts: Record<"total" | "music" | "sfx" | "duplicates" | "missing" | "pending" | "failed" | "matched", number>;
  progress: { done: number; total: number };
  last_scan: string;
}

export interface ReviewItem {
  path: string;
  kind: string;
  source: string;
}

export type LibraryCommand =
  | ["add", { role: LibraryRole }]
  | ["remove", { path: string }]
  | ["enable", { enabled: boolean }]
  | ["scan", { full: boolean }]
  | ["review", { offset: number; limit: number }]
  | ["classify", { path: string; kind: LibraryKind }]
  | ["clear_imports", Record<string, never>]
  | ["cancel" | "import" | "export"];

export interface LibraryResponse {
  ok: boolean;
  error?: string;
  cancelled?: boolean;
  state?: LibraryState;
  items?: ReviewItem[];
  total?: number;
}

export type RequestVirtualLibrary = (...args: LibraryCommand | ["status"]) => Promise<LibraryResponse>;

export const ROLE_NAMES = { auto: "混合识别", music: "音乐", sfx: "音效" };
export const REVIEW_LIMIT = 10;

// A failed read must not look like a disabled library with automatic fallback.
export function validLibraryState(state?: LibraryState): state is LibraryState {
  return !!state && typeof state.enabled === "boolean" && typeof state.busy === "boolean" &&
    typeof state.phase === "string" && typeof state.message === "string" && typeof state.last_scan === "string" &&
    [state.imported, state.bundled_sfx].every(n => n === undefined || (Number.isSafeInteger(n) && n >= 0)) &&
    Array.isArray(state.roots) && state.roots.every(root =>
      root && typeof root.path === "string" && root.path && Object.hasOwn(ROLE_NAMES, root.role) &&
      typeof root.online === "boolean" && Number.isFinite(root.count)) &&
    !!state.counts && !!state.progress && [
      state.counts.total, state.counts.music, state.counts.sfx, state.counts.duplicates, state.counts.missing,
      state.counts.pending, state.counts.failed, state.counts.matched, state.progress.done, state.progress.total,
    ].every(value => Number.isFinite(value) && value >= 0);
}

// Preview the last published index. The worker verifies local files again at task start.
export function librarySource(state: LibraryState | null, role: AudioRole, manual: string) {
  if (!state) return { label: "来源待确认", note: "", path: "" };
  const path = manual.trim();
  let note = "";
  if (state.enabled) {
    if (!state.roots.length) note = "虚拟库未添加目录";
    else if (!state.roots.some(root => root.online)) note = "虚拟库目录离线";
    else if (!state.counts[role]) note = state.busy ? "虚拟库正在核对" : `虚拟库暂无可用${ROLE_NAMES[role]}`;
    else return {
      label: `虚拟素材库 · ${state.counts[role].toLocaleString()} 条`,
      note: path ? "手动路径备用" : "",
      path: "",
    };
  }
  return { label: path ? "手动指定" : "系统默认", note, path };
}

export function librarySourceHint(state: LibraryState | null) {
  if (!state) return "尚未确认选材来源，请在「素材与模板」刷新状态。";
  return state.enabled
    ? "音乐和音效分别优先使用虚拟素材库。某一类没有可用素材时，先用对应的手动路径，再用系统默认库。"
    : "虚拟素材库已关闭。优先使用手动路径，未指定的类别使用系统默认来源。";
}

const sourceNames: Record<string, string> = {
  manual: "人工确认", user: "人工确认", directory: "目录提示", root: "目录设置", role: "目录分类冲突",
  filename: "文件名推断", path: "路径推断", text: "文字推断", reference: "参考库提示",
  acoustic: "声学测量", audio: "音频分析", import: "导入记录", imported: "导入记录",
  unknown: "无明确依据", conflict: "分类依据冲突",
};

export function reviewSource(source: string) {
  return Object.hasOwn(sourceNames, source) ? sourceNames[source] : source || "无明确依据";
}
