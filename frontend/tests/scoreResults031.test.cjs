// node --test tests/scoreResults031.test.cjs — render the views offline, without a desktop bridge.
const { test } = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { resolve } = require("node:path");
const ts = require("typescript");
const { createElement } = require("react");
const { renderToStaticMarkup } = require("react-dom/server");

const app = { runtime: {}, environment: {}, validationSignal: {}, values: { music_file: "", sfx_file: "", model_profile_file: "" } };
const imports = {
  "@/store/appStore": { useAppStore: () => app },
  "@/components/ui/studio-glass-card": { StudioGlassCard: ({ children }) => children },
  "@/components/ui/button": { Button: ({ children }) => children },
  "@/components/ui/analysis-mode": { AnalysisModeControl: () => null },
  "@/components/ui/input": { Input: () => null },
  "@/components/ui/switch": { Switch: ({ label, description }) => label + description },
  "@/components/ui/path-field": { PathField: ({ placeholder }) => placeholder },
  "@/components/ui/workspace-script-field": { WorkspaceScriptField: () => null },
  "@/components/ui/progress": { ProgressBar: ({ value }) => `进度${value}%` },
  "./ScoreTimelineList": { ScoreTimelineList: () => null },
  "./VirtualLibraryPanel": { VirtualLibraryPanel: () => null },
};
function load(file, overrides = {}) {
  const { outputText } = ts.transpileModule(readFileSync(resolve(__dirname, "../src", file), "utf8"), {
    fileName: file, compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX },
  });
  const exports = {};
  new Function("exports", "require", outputText)(exports, name => overrides[name] ?? imports[name] ?? require(name));
  return exports;
}
imports["@/lib/utils"] = load("lib/utils.ts");
imports["@/lib/modelApi"] = load("lib/modelApi.ts");
imports["@/lib/virtualLibrary"] = load("lib/virtualLibrary.ts");
imports["@/lib/scoreWorkspace"] = load("lib/scoreWorkspace.ts");
imports["@/components/ui/badge"] = load("components/ui/badge.tsx");
imports["./ScoreCheckbox"] = load("views/ScoreCheckbox.tsx");
imports["./ScoreSourceMark"] = load("views/ScoreSourceMark.tsx");
const { ScoreView } = load("views/ScoreView.tsx");
const { NewJobView } = load("views/NewJobView.tsx");
const { AssetsView } = load("views/AssetsView.tsx");

function render(view, props) {
  return renderToStaticMarkup(createElement(view, props)).replace(/<[^>]+>/g, "");
}
function score(state, states, job = {}, workspace = {}, library = { enabled: false }) {
  const items = states.map((status, i) => ({
    source_timeline_id: String(i), source_timeline_name: `第${i + 1}集`, state: status,
    error: status === "failed" ? "媒体离线" : null,
    result: status === "completed" ? { timeline_name: `副本${i + 1}` } : null,
  }));
  return render(ScoreView, { library, workspace: {
    includeMusic: true, includeSfx: true, logLines: [], timelineIds: [], knownTimelines: new Map(),
    job: { job_id: "test", state, items, progress: 100, ...job }, ...workspace,
  } });
}

test("uncertain registration offers retry without claiming a task is running", () => {
  const workspace = { job:null, busy:true, statusIssue:{blocking:true}, error:"登记暂不可读" };
  const text = score("failed", [], {}, workspace);
  assert.match(text, /状态待确认.*登记暂不可读.*重新核对/);
  assert.doesNotMatch(text, /任务进行中/);
  assert.match(score("failed", [], {}, {...workspace,checking:true}), /正在核对…/);
  const last = score("running", ["running"], {}, { busy:true, statusIssue:workspace.statusIssue, error:workspace.error });
  assert.match(last, /上次读取的状态/);
  assert.doesNotMatch(last, /正在处理第|当前任务|任务进行中/);
});

test("new edits and standalone scoring describe the same flexible music and design sound policy", () => {
  const edit = render(NewJobView, { library: { enabled: false } });
  const standalone = score("completed", ["completed"]);
  for (const text of [edit, standalone]) {
    assert.match(text, /按情绪选曲.*每集以 2–3 首为主.*可能更少/);
    assert.match(text, /剧情或人物心理的设计音效.*不加拟音或环境声/);
  }
  assert.match(edit, /续跑旧任务.*已保存的配乐和音效不会自动重排.*仅生成剪辑计划/);
  assert.match(standalone, /独立副本.*原时间线不变.*旧片段可能被替换/);
});

test("the setup hint follows the current choices and stays out of running task details", () => {
  const music = score("completed", [], {}, { includeSfx: false });
  assert.match(music, /按情绪选曲/);
  assert.doesNotMatch(music, /设计音效/);
  const sfx = score("completed", [], {}, { includeMusic: false });
  assert.match(sfx, /设计音效/);
  assert.doesNotMatch(sfx, /按情绪选曲/);
  assert.doesNotMatch(score("completed", [], {}, { includeMusic: false, includeSfx: false }), /按情绪选曲|设计音效/);
  assert.doesNotMatch(score("running", ["running"], {}, { busy: true }), /按情绪选曲|设计音效/);
});

test("interrupted batch keeps verified copies, actual failures and untouched rows distinct", () => {
  const text = score("failed", ["completed", "failed", "skipped", "skipped"],
    { error: "意外退出", stage: "writing" });
  assert.match(text, /部分成功.*意外退出/);
  assert.match(text, /共 4 条.*已保存 1.*失败 1.*未执行 2/);
  assert.match(text, /第1集已保存.*副本1.*第2集失败媒体离线.*第3集未执行第4集未执行/);
  assert.doesNotMatch(text, /已结束|100%|写入副本|详细原因/);
});

test("v040 each timeline keeps the model summary beside the outcome, including the failure reason", () => {
  const text = score("failed", [], { items: [
    { source_timeline_id: "a", source_timeline_name: "第1集", state: "completed", model_detail: "Vision · 请求 High · 服务端未确认" },
    { source_timeline_id: "b", source_timeline_name: "第2集", state: "failed", model_detail: "Vision · 图片被拒绝", error: "未能读取画面 x-api-key: example-secret" },
  ] });
  assert.match(text, /第1集已保存Vision · 请求 High · 服务端未确认第2集失败Vision · 图片被拒绝未能读取画面/);
  assert.doesNotMatch(text, /example-secret/);
});

test("saved episodes distinguish songs, clips and zero effects, with explanations local to each copy", () => {
  const text = score("running", [], { include_music: true, include_sfx: true, items: [
    { source_timeline_id: "a", source_timeline_name: "第1集", state: "completed", result: {
      timeline_name: "副本甲", music_songs: 1, music_clips: 4, sound_effects: 0,
      music_note: "沿用同一首配乐", sfx_note: "原声已覆盖落点",
    } },
    { source_timeline_id: "b", source_timeline_name: "第2集", state: "completed", result: {
      timeline_name: "副本乙", music_songs: 3, music_clips: 6, sound_effects: 12,
    } },
    { source_timeline_id: "c", source_timeline_name: "第3集", state: "running", result: {
      timeline_name: "未完成副本", music_note: "未提交的说明",
    } },
  ] });
  assert.match(text, /副本已核验.*仅统计新增内容，不含保留片段.*副本甲乐曲1 首配乐片段4 段音效0 个配乐说明沿用同一首配乐音效说明原声已覆盖落点第2集/);
  assert.match(text, /副本乙乐曲3 首配乐片段6 段音效12 个第3集/);
  assert.doesNotMatch(text, /未完成副本|未提交的说明/);
});

test("only the categories requested by the saved job are shown, independent of the next job's controls", () => {
  const result = { timeline_name: "完成副本", music_songs: 1, music_clips: 2, sound_effects: 0,
    music_note: "一首贯穿", sfx_note: "没有合适的落点" };
  const music = score("completed", [], { include_music: true, include_sfx: false, result },
    { includeMusic: false, includeSfx: true });
  assert.match(music, /完成副本乐曲1 首配乐片段2 段配乐说明一首贯穿/);
  assert.doesNotMatch(music, /音效0 个|音效说明|没有合适的落点/);
  const sfx = score("completed", [], { include_music: false, include_sfx: true, result, items: [
    { source_timeline_id: "x", source_timeline_name: "第3集", state: "completed", result },
  ] }, { includeMusic: true, includeSfx: false });
  assert.match(sfx, /完成副本音效0 个音效说明没有合适的落点/);
  assert.doesNotMatch(sfx, /乐曲|配乐片段|配乐说明|一首贯穿/);
});

test("old tasks keep measured counts without inferring songs or manufacturing notes", () => {
  const result = { timeline_name: "旧副本", music_clips: 5, sound_effects: 0 };
  const legacy = score("completed", [], { result });
  assert.match(legacy, /旧副本配乐片段5 段音效0 个/);
  assert.doesNotMatch(legacy, /乐曲|配乐说明|音效说明|undefined/);
  const empty = score("completed", [], { result: { ...result, music_songs: 0, music_clips: 0,
    music_note: "  ", sfx_note: null } });
  assert.match(empty, /旧副本乐曲0 首配乐片段0 段音效0 个/);
  assert.doesNotMatch(empty, /配乐说明|音效说明/);
});

test("a matching top-level fallback stays on the correct episode and redacts credentials from notes", () => {
  const text = score("partial", [], { result: { source_timeline_id: "a", timeline_name: "核验副本",
    music_songs: 1, music_clips: 4, sound_effects: 0, music_note: "片段共用曲目 api_key=demo-private",
    sfx_note: "无可用音效 Authorization: Bearer demo-private" }, items: [
    { source_timeline_id: "b", source_timeline_name: "同名", state: "completed" },
    { source_timeline_id: "a", source_timeline_name: "同名", state: "completed" },
    { source_timeline_id: "c", source_timeline_name: "第3集", state: "failed", result: { timeline_name: "错误副本" } },
  ] });
  assert.equal(text.split("核验副本").length - 1, 1);
  assert.match(text, /核验副本乐曲1 首配乐片段4 段音效0 个配乐说明片段共用曲目.*音效说明无可用音效/);
  assert.doesNotMatch(text, /demo-private|错误副本/);
});

test("a preflight error is visible without attributing a failed edit to every timeline", () => {
  const text = score("failed", ["skipped", "skipped"], { error: "请在素材与模板选择音乐" });
  assert.match(text, /请在素材与模板选择音乐.*未执行 2/);
  assert.doesNotMatch(text, /部分成功|失败 [1-9]|已结束|100%/);
});

test("interruption between timelines counts saved copies without inventing a failure", () => {
  const text = score("failed", ["completed", "skipped"], { error: "进程意外退出" });
  assert.match(text, /部分成功.*进程意外退出.*已保存 1.*未执行 1/);
  assert.doesNotMatch(text, /失败|100%/);
  const failed = score("failed", ["failed", "skipped"]);
  assert.match(failed, /失败 1.*未执行 1/);
  assert.doesNotMatch(failed, /部分成功|已保存/);
});

test("polls keep the live item and group clocks on worker time without moving the progress bar", (t) => {
  const start = 1700000000000;
  let now = start + 612000;
  t.mock.method(Date, "now", () => now);
  const job = {
    progress: 54, stage: "planning", include_music: false, include_sfx: true,
    message: "音效分析 · 正在处理第 3 / 8 组，已完成 2 组",
    window_progress: { phase: "sfx", done: 2, total: 8, started_at_ms: now - 17000 },
    items: [
      { source_timeline_id: "a", source_timeline_name: "甲", state: "completed", elapsed_seconds: 3902.3 },
      { source_timeline_id: "b", source_timeline_name: "乙", state: "running", started_at_ms: start },
      { source_timeline_id: "c", source_timeline_name: "丙", state: "queued" },
    ],
  };
  const show = () => score("running", [], job, { busy: true });
  assert.match(show(), /仅音效.*第 3 \/ 8 组，已完成 2 组.*第 2 \/ 3 条「乙」.*本条已用 10:12本组已用 00:17.*进度54%.*甲耗时 01:05:02/);
  now += 120000;
  assert.match(show(), /本条已用 12:12本组已用 02:17.*进度54%/);
  job.window_progress.done = 8;
  job.message = "音效分析 · 已完成 8 / 8 组";
  assert.doesNotMatch(show(), /本组已用|第 9|规划配乐/);
  job.window_progress.done = 7;
  job.cancel_requested = true;
  assert.match(show(), /已提交停止请求.*本条已用 12:12/);
  assert.doesNotMatch(show(), /本组已用|音效分析/);
});

test("terminal, legacy, API and interrupted snapshots never show a stale window clock", (t) => {
  const now = 1700000000000;
  t.mock.method(Date, "now", () => now);
  const item = { source_timeline_id: "a", source_timeline_name: "甲", state: "running", started_at_ms: now - 45000 };
  const api = score("running", [], { stage: "planning", items: [item], message: "API 第2次 · 正在请求整集配乐分段" });
  assert.match(api, /API 第2次.*本条已用 00:45/);
  assert.doesNotMatch(api, /本组已用/);
  assert.doesNotMatch(score("running", ["running"]), /本条已用|本组已用|耗时/);
  for (const state of ["completed", "cancelled", "failed"]) {
    const text = score(state, [], { stage: "planning", items: [{ ...item, state, elapsed_seconds: 59.6 }],
      window_progress: { phase: "music", done: 1, total: 6, started_at_ms: now - 9000 } });
    assert.match(text, /耗时 00:59/);
    assert.doesNotMatch(text, /本条已用|本组已用|分析与选材/);
  }
});

test("cancelled batch can have saved, cancelled and never-started timelines", () => {
  const text = score("cancelled", ["completed", "cancelled", "skipped"]);
  assert.match(text, /部分成功.*已取消.*已保存 1.*已取消 1.*未执行 1/);
  assert.doesNotMatch(text, /失败|100%/);
});

test("single cancellation before and after starting retains the correct item state", () => {
  for (const [status, label] of [["skipped", "未执行"], ["cancelled", "已取消"]]) {
    const text = score("cancelled", [status], { cancel_requested: true });
    assert.match(text, /上一次任务已取消/);
    assert.ok(text.includes("第1集" + label));
    assert.doesNotMatch(text, /正在停止|失败|部分成功|100%|已结束/);
  }
});

test("in-flight queues are distinct from unexecuted items and successful runs still show completion", () => {
  const running = score("running", ["completed", "running", "queued", "pending"], { progress: 32 });
  assert.match(running, /运行中.*32%.*正在处理第 2 \/ 4 条.*等待处理 2/);
  assert.doesNotMatch(running, /部分成功|未执行/);
  assert.match(score("completed", ["completed", "completed"]), /已完成.*100%.*已保存 2/);
  assert.match(score("failed", ["completed", "failed"]), /部分成功.*已保存 1.*失败 1/);
});

test("disabled library uses the chosen path for its role, then the system default", (t) => {
  const original = app.values;
  t.after(() => { app.values = original; });
  const automatic = score("completed", []);
  const assets = render(AssetsView, { library: { sourceState: { enabled: false } } });
  for (const text of [automatic, assets]) {
    assert.match(text, /优先使用手动路径.*系统默认来源/);
    assert.doesNotMatch(text, /内置音乐|内置音效|本机总库|随包目录/);
  }
  assert.match(automatic, /音乐素材系统默认.*音效素材系统默认.*素材与模板/);
  assert.match(assets, /优先使用手动路径/);
  app.values = { ...original, music_file: "  theme.wav  " };
  const selected = score("completed", [], {}, { includeSfx: false });
  assert.match(selected, /音乐素材theme.wav手动指定音效素材本次跳过/);
  assert.doesNotMatch(selected, /系统默认|本机总库/);
});

test("imported classifications and bundled effects stay separate from local music and the directory index", async () => {
  const buttons = [];
  const modules = {
    "@/lib/bridge": { isDesktopHost: () => true },
    "@/components/ui/segmented-control": { SegmentedControl: () => null },
    "./LibraryReview": { LibraryReview: () => null },
    "@/components/ui/button": { Button: props => { buttons.push(props); return props.children; } },
  };
  const { VirtualLibraryPanel } = load("views/VirtualLibraryPanel.tsx", modules);
  const { previewLibrary } = load("lib/virtualLibraryMock.ts");
  const { validLibraryState } = imports["@/lib/virtualLibrary"];
  const calls = [];
  const panel = (state, disabled = false) => {
    buttons.length = 0;
    return render(VirtualLibraryPanel, { library: { state, disabled, request: (...args) => calls.push(args) } });
  };
  const clear = () => buttons.find(b => b.children === "清除导入记录");
  const { state } = await previewLibrary("status");
  const legacy = { ...state, imported: undefined, bundled_sfx: undefined };
  assert.ok(validLibraryState(legacy));
  assert.ok(!validLibraryState({ ...state, imported: -1 }));
  assert.ok(!validLibraryState({ ...state, bundled_sfx: "45" }));
  assert.doesNotMatch(panel(legacy), /清除导入记录|随包精选音效/);
  const text = panel({ ...state, imported: 29885 });
  assert.match(text, /尚未添加目录.*导入记录 29,885 条 · 随包精选音效 45 条.*关联本机音乐目录/);
  assert.match(text, /不含音频和路径.*保留本机目录、原音频和精选音效/);
  assert.doesNotMatch(text, /已记录 .* 条素材|本机总库|D:\\/);
  clear().onClick();
  assert.deepEqual(calls, [["clear_imports", {}]]);
  panel(state, true);
  assert.equal(clear().disabled, true);
  let { state: local } = await previewLibrary("add", { role: "music" });
  for (let i = 0; i < 10 && local.busy; i++) local = (await previewLibrary("status")).state;
  assert.ok(!local.busy && local.counts.music > 0);
  const cleared = (await previewLibrary(...calls[0])).state;
  assert.deepEqual(cleared.roots, local.roots);
  assert.deepEqual(cleared.counts, local.counts);
  assert.match(panel(cleared), /随包精选音效 45 条/);
  assert.equal(clear(), undefined);
  assert.ok((await previewLibrary("import")).state.imported > 0);
});

test("published virtual candidates take precedence even with the same folder in both manual inputs", (t) => {
  const original = app.values;
  t.after(() => { app.values = original; });
  const path = "D:\\音乐音效";
  app.values = { ...original, music_file: path, sfx_file: path };
  const library = { enabled: true, roots: [{ online: true }], counts: { music: 8, sfx: 3 } };
  const show = (workspace = {}) => score("completed", [], {}, workspace, library);
  const both = show();
  assert.match(both, /音乐素材虚拟素材库 · 8 条手动路径备用音效素材虚拟素材库 · 3 条手动路径备用/);
  assert.doesNotMatch(both, /跳过虚拟素材库|清空路径|D:\\音乐音效/);
  assert.match(show({ includeMusic: false }), /音乐素材本次跳过音效素材虚拟素材库 · 3 条手动路径备用/);
  const running = score("running", [], { include_sfx: false }, { busy: true }, library);
  assert.match(running, /音乐素材虚拟素材库 · 8 条手动路径备用音效素材本次跳过决策模型/);
  library.enabled = false;
  assert.equal(show().split(path + "手动指定").length - 1, 2);
  library.enabled = true;
  assert.equal(show(), both);
  assert.equal(app.values.music_file, path);
  assert.equal(app.values.sfx_file, path);
});

test("empty, offline and unregistered roles fall back independently", (t) => {
  const original = app.values;
  t.after(() => { app.values = original; });
  const library = { enabled: true, roots: [{ online: true }], counts: { music: 3, sfx: 0 } };
  const show = () => score("completed", [], {}, {}, library);
  assert.match(show(), /音乐素材虚拟素材库 · 3 条音效素材系统默认虚拟库暂无可用音效/);
  app.values = { ...original, music_file: "theme.wav", sfx_file: "ding.wav" };
  assert.match(show(), /音乐素材虚拟素材库 · 3 条手动路径备用音效素材ding.wav手动指定 · 虚拟库暂无可用音效/);
  library.counts = { music: 0, sfx: 4 };
  assert.match(show(), /音乐素材theme.wav手动指定 · 虚拟库暂无可用音乐音效素材虚拟素材库 · 4 条手动路径备用/);
  library.roots[0].online = false;
  app.values.sfx_file = "  ";
  assert.match(show(), /theme.wav手动指定 · 虚拟库目录离线音效素材系统默认虚拟库目录离线/);
  library.roots = [];
  assert.match(show(), /虚拟库未添加目录/);
});

test("failed status never claims fallback, background checks retain published choices", (t) => {
  const original = app.values;
  t.after(() => { app.values = original; });
  app.values = { ...original, music_file: "demo.wav" };
  const show = library => score("completed", [], {}, {}, library);
  const unknown = show(null);
  assert.match(unknown, /音乐素材来源待确认音效素材来源待确认.*刷新状态/);
  assert.doesNotMatch(unknown, /demo.wav|手动指定|系统默认/);
  const busy = { enabled: true, busy: true, roots: [{ online: true }], counts: { music: 2, sfx: 0 } };
  assert.match(show(busy), /音乐素材虚拟素材库 · 2 条手动路径备用音效素材系统默认虚拟库正在核对/);
});
