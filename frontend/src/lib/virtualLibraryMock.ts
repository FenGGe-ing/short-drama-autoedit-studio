import type { LibraryState, RequestVirtualLibrary, ReviewItem } from "./virtualLibrary";

// Standalone preview only. No file access, persisted paths, timers or credentials.
const state: LibraryState = {
  enabled: false, busy: false, phase: "idle", message: "", roots: [],
  imported: 120, bundled_sfx: 45,
  counts: { total: 0, music: 0, sfx: 0, duplicates: 0, missing: 0, pending: 0, failed: 0, matched: 0 },
  progress: { done: 0, total: 0 }, last_scan: "",
};
let files: (ReviewItem & { root: string })[] = [];
let nextRoot = 1;

function snapshot() {
  const counts = state.counts;
  counts.total = files.filter(file => file.kind !== "ignore").length;
  counts.music = files.filter(file => file.kind === "music").length;
  counts.sfx = files.filter(file => file.kind === "sfx").length;
  counts.pending = files.filter(file => file.kind === "unknown").length;
  counts.matched = files.filter(file => file.source === "reference" && file.kind !== "ignore").length;
  return structuredClone(state);
}

export const previewLibrary: RequestVirtualLibrary = async (...args) => {
  const [action, payload] = args;
  const failed = (error: string) => ({ ok: false, error, state: snapshot() });
  if (state.busy && action !== "status" && action !== "cancel") return failed("请先停止扫描。");
  if (action === "status" && state.busy) {
    state.progress.done = Math.min(state.progress.done + 4, state.progress.total);
    if (state.progress.done >= state.progress.total) {
      for (const root of state.roots.filter(root => !root.count)) {
        root.count = 14;
        for (let i = 1; i <= root.count; i++) {
          const kind = root.role === "auto" ? (i === 1 ? "music" : i === 2 ? "sfx" : "unknown") : root.role;
          files.push({ path: `${root.path}\\片段 ${i}.wav`, kind, root: root.path, source: i === 1 ? "reference" : "text" });
        }
      }
      state.busy = false;
      state.phase = "completed";
      state.last_scan = new Date().toLocaleString();
      state.message = "示例目录已核对。";
    }
  }
  if (action === "add" || action === "scan") {
    if (action === "add") {
      state.roots.push({ path: `D:\\预览示例\\音频素材 ${nextRoot++}`, role: payload.role, online: true, count: 0 });
      state.enabled = true;
    }
    if (!state.enabled || !state.roots.length) return failed("请先启用虚拟素材库并添加目录。");
    state.busy = true;
    state.phase = "scanning";
    state.message = action === "scan" && payload.full ? "正在重新扫描示例目录。" : "正在核对示例目录。";
    state.progress = { done: 0, total: state.roots.length * 14 };
  }
  if (action === "cancel") {
    state.busy = false;
    state.phase = "cancelled";
    state.message = "已停止扫描，可重新核对变化。";
  }
  if (action === "enable") {
    state.enabled = payload.enabled;
    state.phase = "idle";
    state.message = state.enabled ? "已优先使用虚拟素材库，沿用已有索引。" : "已关闭虚拟素材库，保留原索引。";
  }
  if (action === "remove") {
    state.roots = state.roots.filter(root => root.path !== payload.path);
    files = files.filter(file => file.root !== payload.path);
    state.message = "";
    state.phase = "idle";
  }
  if (action === "import" || action === "export") {
    if (action === "import") state.imported = 120;
    state.message = "预览模式仅演示操作，未读写分析文件。";
  }
  if (action === "clear_imports") {
    state.imported = 0;
    state.message = "已清除示例导入记录。";
  }
  if (action === "review") {
    const pending = files.filter(file => file.kind === "unknown");
    const items = pending.slice(payload.offset, payload.offset + payload.limit).map(({ path, kind, source }) => ({ path, kind, source }));
    return { ok: true, state: snapshot(), items, total: pending.length };
  }
  if (action === "classify") {
    const file = files.find(file => file.path === payload.path);
    if (!file) return failed("条目已移除，请刷新。");
    file.kind = payload.kind;
    file.source = "manual";
  }
  return { ok: true, state: snapshot() };
};
