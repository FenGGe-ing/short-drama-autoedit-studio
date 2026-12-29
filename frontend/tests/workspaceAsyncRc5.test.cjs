// node --test tests/workspaceAsyncRc5.test.cjs. Real hooks, no browser, desktop or media.
const { test } = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { resolve } = require("node:path");
const ts = require("typescript");
const React = require("react");
const { createRoot } = require("react-dom/client");
const { act } = React;
global.IS_REACT_ACT_ENVIRONMENT = true;
global.window = { HTMLIFrameElement: class {}, addEventListener() {}, removeEventListener() {}, setTimeout, clearTimeout };
const bridge = {};
const notices = [];
const mocks = {
  "@/lib/bridge": { bridge, waitForBridge: async () => true },
  "@/lib/studioTheme": { applyStudioTheme() {} },
  "@/components/liquid-glass/glass-toast": { toast: { success() {}, warning: (msg) => notices.push(msg), error: (msg) => notices.push(msg) } },
};
function load(file, modules = {}) {
  const source = readFileSync(resolve(__dirname, "../src", file), "utf8");
  const js = ts.transpileModule(source, { fileName: file, compilerOptions: {
    target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX,
  } }).outputText;
  const exports = {};
  new Function("exports", "require", js)(exports, name => modules[name] ?? mocks[name] ?? require(name));
  return exports;
}
const types = mocks["@/lib/types"] = load("lib/types.ts");
mocks["@/lib/modelApi"] = load("lib/modelApi.ts");
mocks["@/lib/utils"] = load("lib/utils.ts");
mocks["@/lib/workspaceScript"] = load("lib/workspaceScript.ts");
mocks["@/lib/timelineCatalog"] = load("lib/timelineCatalog.ts");
mocks["./timelineDetails"] = load("store/timelineDetails.ts");
mocks["./taskActivity"] = load("store/taskActivity.ts");
mocks["./workspaceScript"] = load("store/workspaceScript.ts");
const app = mocks["./appStore"] = load("store/appStore.tsx");
const { useScoreWorkspace } = load("store/scoreWorkspace.ts");
mocks["./subtitleSaveLocks"] = load("store/subtitleSaveLocks.ts");
const { useSubtitleWorkspace } = load("store/subtitleWorkspace.ts");
const initial = { preferences: { installation: "old", title: "stored", script: "stored.txt" }, runtime: types.INITIAL_RUNTIME };
const context = (...ids) => ({ ok: true, busy: false, data: {
  project_id: "p", current_timeline: ids[0], timelines: ids.map(id => ({ id, name: id })),
} });
async function mount(t, overrides = {}, child = null, subtitleActive = false) {
  notices.length = 0;
  const paths = new Map();
  Object.assign(bridge, {
    get_initial_state: async () => initial, window_set_theme: async () => ({ ok: true }),
    save_preferences: async () => ({ ok: true }),
    workspace_script_request: async (action, payload) => {
      const key = payload.scope + "/" + payload.project_id;
      if (action === "set") paths.set(key, payload.path);
      const path = paths.get(key) ?? "";
      return { ok: true, path, exists: !!path };
    },
    score_workspace_request: async action => action === "status" ? { ok: true, data: null } : context("a", "b", "c"),
    ...overrides,
  });
  const root = createRoot({ nodeType: 1, tagName: "DIV", addEventListener() {},
    ownerDocument: { nodeType: 9, addEventListener() {}, defaultView: window } });
  const state = {};
  function Probe() {
    state.app = app.useAppStore();
    state.score = useScoreWorkspace(true);
    state.sub = useSubtitleWorkspace(subtitleActive);
    return child;
  }
  t.after(async () => { await act(async () => root.unmount()); });
  await act(async () => root.render(React.createElement(app.AppProvider, null, React.createElement(Probe))));
  return state;
}

test("explicit selection cannot silently switch to an unrelated timeline", async t => {
  const s = await mount(t);
  assert.deepEqual(s.score.timelineIds, ["a"]);
  await act(async () => s.score.setTimelineIds(["b", "c"]));
  bridge.score_workspace_request = async () => context("a", "c");
  await act(async () => s.score.refresh());
  assert.deepEqual(s.score.timelineIds, ["c"]);
  bridge.score_workspace_request = async () => context("a");
  await act(async () => s.score.refresh());
  assert.deepEqual(s.score.timelineIds, []);
  assert.equal(s.score.canStart, false);
});

test("refresh follows the newest component path while the old read is pending", async t => {
  const old = Promise.withResolvers();
  const s = await mount(t, { score_workspace_request: async (action, data) =>
    action === "status" ? { ok: true, data: null } : data.installation === "old" ? old.promise : context("new") });
  await act(async () => s.app.setField("installation", "new"));
  await act(async () => old.resolve(context("old")));
  assert.deepEqual(s.score.timelineIds, ["new"]);
});

test("early edits survive initialization and do not overwrite unread settings", async t => {
  const boot = Promise.withResolvers();
  const writes = [];
  const s = await mount(t, { get_initial_state: () => boot.promise,
    save_preferences: async values => { writes.push(values); return { ok: true }; } });
  await act(async () => { s.app.setField("title", "typed"); s.app.toggleTheme(); });
  assert.equal(writes.length, 0);
  await act(async () => boot.resolve(initial));
  assert.equal(s.app.values.title, "typed");
  assert.equal(s.app.values.script, "stored.txt");
  assert.equal(writes.at(-1).title, "typed");
  assert.equal(writes.at(-1).script, "stored.txt");
});

test("a rejected preferences write warns the user", async t => {
  const s = await mount(t, { save_preferences: async () => ({ ok: false, error: "test" }) });
  await act(async () => s.app.toggleTheme());
  assert.equal(notices.length, 1);
});

test("late thumbnail response cannot unlock a running subtitle job", async t => {
  const old = Promise.withResolvers();
  const s = await mount(t, { subtitle_workspace: async action => action === "thumb" ? old.promise :
    {ok:true, busy:true, data:{ job_id:"new",status:"running",episodes:[] }} });
  const thumb = s.sub.fetch("thumb");
  await act(async () => { await s.sub.changeJob("start", {}); });
  await act(async () => { old.resolve({ok:true, busy:false, data:{}}); await thumb; });
  assert.equal(s.sub.busy, true);
});

test("out-of-order subtitle polls cannot regress progress, message or event cursor", async t => {
  const late = Promise.withResolvers();
  const cursors = [];
  const job = status => ({job_id:"job", status, episodes:[]});
  const poll = (status, seq) => ({ok:true, busy:status==="running", data:{
    job:job(status), events:[{seq, message:status}],
  }});
  const s = await mount(t, { subtitle_workspace: async (action, payload) => {
    if (action === "start") return {ok:true,busy:true,data:job("running")};
    cursors.push(payload.after);
    return cursors.length === 1 ? late.promise : poll("completed", 8);
  }});
  await act(async () => { await s.sub.changeJob("start", {}); });
  const first = s.sub.updateJob("job");
  await act(async () => { await s.sub.updateJob("job"); });
  await act(async () => { late.resolve(poll("running", 4)); await first; });
  assert.equal(s.sub.job.status, "completed");
  assert.equal(s.sub.message, "completed");
  await act(async () => { await s.sub.updateJob("job"); });
  assert.deepEqual(cursors, [0,0,8]);
});

test("early close forwards only touched fields and cannot launch a job", async t => {
  let submitted, started = false;
  const s = await mount(t, {get_initial_state:()=>new Promise(()=>{}),
    start_job:async()=>{started=true;return {ok:true}},
    window_request_close:async values=>{submitted=values;return {ok:true}}});
  await act(async () => {
    s.app.setField("title","quick");
    await s.app.startJob();
    await s.app.requestCloseWindow();
  });
  assert.deepEqual(submitted,{title:"quick"});
  assert.equal(started,false);
});

const model = mocks["@/lib/modelApi"];
const remote = {
  enabled: true, protocol: "responses", baseUrl: "https://example.invalid/v1", model: "vision",
  hasKey: true, reasoningEffort: "high",
};
const flash = { ...remote, baseUrl: "https://api.deepseek.com", model: "deepseek-flash", reasoningEffort: "auto" };
async function mountModel(t, api = model.publicModelApi(), mode = "balanced", child = null) {
  const calls = { edits: [], scores: [], preferences: [], api };
  const probe = async () => ({ modelApi: calls.api });
  const state = await mount(t, {
    get_initial_state: async () => ({
      ...initial, preferences: { ...initial.preferences, analysis_mode: mode }, environment: await probe(),
    }),
    probe_environment: probe,
    save_preferences: async value => { calls.preferences.push(value); return { ok: true, environment: await probe() }; },
    save_model_api: async () => ({ ok: true, environment: await probe() }),
    start_job: async value => { calls.edits.push(value); return { ok: true }; },
    score_workspace_request: async (action, payload) => {
      if (action === "status") return { ok: true, data: null };
      if (action === "context") return context("t1", "t2");
      calls.scores.push(payload);
      return { ok: true, busy: false, data: { job_id: "job", state: "completed", log_lines: [] } };
    },
  }, child);
  return Object.assign(state, { calls });
}

test("v040 public metadata defaults to High, rejects unknown targets and never exposes credentials", () => {
  const status = model.publicModelApi({ ...remote, reasoningEffort: undefined, apiKey: "never-copy-this" });
  assert.equal(status.reasoningEffort, "high");
  assert.equal(Object.hasOwn(status, "apiKey"), false);
  for (const effort of ["off", "low", "medium", "high", "xhigh", "max"]) {
    assert.equal(model.publicModelApi({ ...remote, reasoningEffort: effort }).reasoningEffort, effort);
  }
  for (const patch of [{ protocol: "other" }, { baseUrl: "" }, { reasoningEffort: "not-supported" }]) {
    assert.equal(model.publicModelApi({ ...remote, ...patch }).invalid, true);
  }
});

test("Flash effort is scoped to the exact official Responses target", () => {
  for (const origin of ["https://api.deepseek.com", "HTTPS://API.DEEPSEEK.COM:443"]) {
    for (const path of ["", "/", "/v1", "/responses/", "/v1/responses"]) {
      const target = { ...flash, baseUrl: origin + path, reasoningEffort: undefined };
      assert.equal(model.isDeepSeekFlash(target), true, target.baseUrl);
      assert.equal(model.publicModelApi(target).reasoningEffort, "auto");
    }
  }
  const addresses = ["http://api.deepseek.com", "https://api.deepseek.com.proxy.invalid", "https://api.deepseek.com:444",
    "https://proxy.invalid@api.deepseek.com", "https://api.deepseek.com@proxy.invalid", "https://proxy.invalid/api.deepseek.com",
    ...["/v2", "/V1", "/REsponses", "/chat/completions", "/x/../v1", "/v1//responses", "/v1?a=b", "/v1#x"].map(p => flash.baseUrl + p)];
  for (const patch of [...addresses.map(baseUrl => ({ baseUrl })), { protocol: "anthropic" },
    { model: "DeepSeek-Flash" }, { model: "deepseek-v4.1-flash" }, { model: "deepseek-flash-test" }]) {
    const target = { ...flash, ...patch };
    assert.equal(model.isDeepSeekFlash(target), false, JSON.stringify(patch));
    for (const reasoningEffort of ["auto", "none"]) {
      const status = model.publicModelApi({ ...target, reasoningEffort });
      assert.ok(status.invalid && !status.hasKey && status.reasoningEffort === "high");
    }
  }
});

test("Flash keeps explicit choices and distinguishes service defaults, disabled reasoning and legacy aliases", () => {
  const options = (isFlash, selected) => model.reasoningOptions(isFlash, selected).map(o => o.value);
  assert.deepEqual(options(false, "high"), ["off", "low", "medium", "high", "xhigh", "max"]);
  assert.deepEqual(options(true, "auto"), ["auto", "none", "max", "high", "low", "off"]);
  for (const [reasoningEffort, label] of Object.entries({
    auto: "按任务分配", none: "关闭思考", off: "服务默认（会思考）", max: "固定 Max", high: "固定 High",
    low: "固定 Low", medium: "Medium（按 High）", xhigh: "XHigh（按 High）",
  })) {
    const saved = model.publicModelApi({ ...flash, reasoningEffort });
    assert.equal(saved.reasoningEffort, reasoningEffort);
    assert.ok(options(true, reasoningEffort).includes(reasoningEffort));
    assert.ok(model.apiModelSummary(saved).includes(label));
    assert.ok(model.canUseUltra(saved));
  }
  assert.match(model.apiModelSummary({ ...remote, reasoningEffort: "off" }), /不传思考档位/);
  assert.match(model.apiSaveError("reasoning", flash), /服务默认/);
});

test("Flash preview tests stay offline, save no secrets, and update simulated episode usage", async () => {
  const { bridge: preview } = load("lib/bridge.ts", {
    "./types": types, "./modelApi": model, "../../package.json": require("../package.json"),
  });
  const saved = await preview.save_model_api({ ...flash, apiKey: "fake-credential" });
  assert.ok(saved.ok);
  assert.doesNotMatch(JSON.stringify(saved), /fake-credential/);
  const probe = await preview.test_model_api({ ...flash, reasoningEffort: "none" });
  assert.equal(probe.ok, false);
  assert.match(probe.error, /关闭思考.*不连接外部服务/);
  assert.equal((await preview.probe_environment("", "")).modelApi.reasoningEffort, "auto");
  assert.equal((await preview.save_model_api({ ...flash, model: "other" })).ok, false);
  assert.ok((await preview.save_model_api({ ...flash, reasoningEffort: "none" })).ok);
  const prefs = { ...types.DEFAULT_FORM_VALUES, script: "demo", output_root: "demo", media_root: "demo", episode_selection: "1-2" };
  assert.ok((await preview.start_job(prefs)).ok);
  const first = await preview.poll_runtime(0);
  assert.match(model.redactModelText(first.episodes[0].modelDetail), /预览示例.*关闭思考.*请求 1\/3\n输入 800 tokens · 输出 60 tokens/);
  assert.equal(first.episodes[1].modelDetail, undefined);
  assert.match((await preview.poll_runtime(0)).episodes[0].modelDetail, /请求 2\/3/);
});

test("Flash task preflight requires the saved effort and keeps settings out of job payloads", async t => {
  const s = await mountModel(t, flash, "ultra");
  await act(async () => { await s.app.startJob(); await s.score.start(); });
  assert.equal(s.calls.edits.length, 1);
  assert.equal(s.calls.scores.length, 1);
  assert.doesNotMatch(JSON.stringify([s.calls.edits, s.calls.scores]), /reasoningEffort|apiKey|modelApi/);
  s.calls.api = { ...flash, reasoningEffort: "none" };
  await act(async () => s.app.startJob());
  assert.equal(s.calls.edits.length, 1);
  assert.equal(s.app.environment.modelApi.invalid, true);
});

test("Flash settings isolate edits, test without saving and submit each manual choice", async t => {
  // Run the actual form hooks and store, capturing control props instead of mounting a DOM.
  const controls = {};
  function capture(tag, props) {
    if (tag === "select") controls.effort = props;
    if (tag === "radio") controls[props.label] = props;
    if (tag === "input") controls[props.id] = props;
    if (tag === "button") controls[[props.children].flat().filter(x => typeof x === "string").join("")] = props;
    return null;
  }
  const { ModelApiSettings } = load("views/ModelApiSettings.tsx", {
    "react/jsx-runtime": { jsx: capture, jsxs: capture }, "motion/react": { motion: { div: "div" } },
    "@/components/liquid-glass/glass-select": { GlassSelect: "select" }, "@/components/ui/input": { Input: "input" },
    "@/components/ui/button": { Button: "button" }, "@/components/ui/badge": { Badge: "badge" },
    "@/components/ui/segmented-control": { SegmentedControl: "radio" },
    "@/store/appStore": app, "@/lib/bridge": { bridge, isDesktopHost: () => true },
  });
  const s = await mountModel(t, { ...flash, model: "other", reasoningEffort: "low" }, "balanced",
    React.createElement(ModelApiSettings, { locked: false }));
  const probes = [], saves = [];
  bridge.test_model_api = async payload => { probes.push(payload); return { ok: true }; };
  bridge.save_model_api = async payload => {
    saves.push(payload);
    s.calls.api = { ...payload, hasKey: true };
    return { ok: true, environment: { modelApi: s.calls.api } };
  };
  const change = (field, value) => act(async () => controls[field].onValueChange(value));
  const click = name => act(async () => controls[name].onClick());
  await change("model-api-id", flash.model);
  assert.equal(controls.effort.value, "auto");
  await change("effort", "none");
  await change("model-api-url", remote.baseUrl);
  assert.equal(controls.effort.value, "low");
  await change("effort", "auto");
  assert.equal(controls.effort.value, "low");
  await change("model-api-url", flash.baseUrl);
  assert.equal(controls.effort.value, "none");
  await click("测试连接");
  assert.equal(probes[0].reasoningEffort, "none");
  assert.equal(saves.length, 0);
  for (const effort of ["none", "off", "max", "auto", "high", "low"]) {
    await change("effort", effort);
    assert.ok(s.app.modelApiDirty && !controls["保存设置"].disabled);
    await click("保存设置");
    assert.deepEqual(saves.at(-1), { enabled: true, protocol: flash.protocol, model: flash.model,
      baseUrl: flash.baseUrl, reasoningEffort: effort });
    assert.equal(controls.effort.value, effort);
    assert.ok(!s.app.modelApiDirty && controls["保存设置"].disabled);
  }
  await change("effort", "auto");
  await act(async () => controls["接口协议"].onChange("anthropic"));
  assert.equal(controls.effort.value, "high");
  await click("撤销修改");
  assert.equal(controls.effort.value, "low");
});

test("scoring reuses its project script only for music, without touching editor preferences", async t => {
  const s = await mountModel(t, remote, "ultra");
  const picks = [];
  bridge.pick_path = async (...args) => { picks.push(args); return { ok: true, path: "D:\\selected.docx" }; };
  assert.equal(s.app.values.script, "stored.txt");
  await act(async () => s.score.start());
  assert.equal(s.calls.scores[0].analysis_mode, "ultra");
  assert.equal(Object.hasOwn(s.calls.scores[0], "script"), false);
  await act(async () => { s.score.setTimelineIds(["t1", "t2"]); });
  await act(async () => s.score.pickScript());
  assert.deepEqual(picks[0], ["script", "file", ""]);
  await act(async () => s.score.start());
  assert.equal(s.calls.scores[1].script, "D:\\selected.docx");
  assert.deepEqual(s.calls.scores[1].timeline_ids, ["t1", "t2"]);
  assert.equal(s.score.script, "D:\\selected.docx");
  await act(async () => s.score.start());
  assert.equal(s.calls.scores[2].script, "D:\\selected.docx");
  await act(async () => { s.score.setScript("D:\\sound.txt"); s.score.setIncludeMusic(false); });
  await act(async () => { s.app.setField("analysis_mode", "thorough"); s.app.toggleTheme(); });
  await act(async () => s.score.start());
  assert.equal(s.calls.scores[3].analysis_mode, "thorough");
  assert.equal(Object.hasOwn(s.calls.scores[3], "script"), false);
  assert.equal(s.score.script, "D:\\sound.txt");
  assert.equal(s.app.values.script, "stored.txt");
  assert.doesNotMatch(JSON.stringify(s.calls.preferences), /selected\.docx|sound\.txt/);
});

test("v040 score script is cleared if the Resolve project changes", async t => {
  const s = await mountModel(t);
  await act(async () => s.score.setScript("D:\\project-a.docx"));
  assert.equal(s.score.script, "D:\\project-a.docx");
  bridge.score_workspace_request = async () => {
    const other = context("t1");
    other.data.project_id = "project-b";
    return other;
  };
  await act(async () => s.score.refresh());
  assert.equal(s.score.script, "");
  bridge.score_workspace_request = async () => context("t1");
  await act(async () => s.score.refresh());
  assert.equal(s.score.script, "D:\\project-a.docx");
});

test("an old restore or picker cannot override a newer script or a changed project", async t => {
  const restore = Promise.withResolvers();
  const s = await mount(t, { workspace_script_request: async (action, payload) => action === "get" ? restore.promise :
    { ok: true, path: payload.path, exists: true } });
  await act(async () => s.score.setScript('"D:\\new.txt"'));
  await act(async () => restore.resolve({ ok: true, path: "D:\\old.docx", exists: true }));
  assert.equal(s.score.script, "D:\\new.txt");
  const picker = Promise.withResolvers();
  bridge.pick_path = () => picker.promise;
  let pick;
  await act(async () => { pick = s.score.pickScript(); });
  bridge.score_workspace_request = async () => ({ ...context("a"), data: { ...context("a").data, project_id: "other" } });
  bridge.workspace_script_request = async () => ({ ok: true, path: "", exists: false });
  await act(async () => s.score.refresh());
  await act(async () => { picker.resolve({ ok: true, path: "D:\\wrong-project.docx" }); await pick; });
  assert.equal(s.score.script, "");
});

test("writes are ordered, clear wins, and native close waits for outstanding paths", async t => {
  const s = await mountModel(t);
  const gate = Promise.withResolvers();
  const order = [];
  bridge.workspace_script_request = async (action, payload) => {
    order.push([action, payload.path]);
    if (payload.path) await gate.promise;
    return { ok: true, path: payload.path, exists: !!payload.path };
  };
  bridge.window_request_close = async fields => {
    assert.equal(fields.script, "stored.txt");
    order.push("close");
    return { ok: true };
  };
  let close;
  await act(async () => {
    void s.score.setScript("D:\\prior.docx");
    void s.score.setScript("");
    close = s.app.requestCloseWindow();
  });
  assert.deepEqual(order, [["set", "D:\\prior.docx"]]);
  await act(async () => { gate.resolve(); await close; });
  assert.deepEqual(order, [["set", "D:\\prior.docx"], ["set", ""], "close"]);
  assert.equal(s.score.script, "");
});

test("a missing path, invalid text or failed save cannot be used by a music task", async t => {
  const s = await mountModel(t);
  const requests = [];
  bridge.workspace_script_request = async (action, payload) => {
    requests.push([action, payload]);
    if (action === "get") return { ok: true, path: "D:\\lost.txt", exists: false };
    if (payload.path) return { ok: false, path: "", exists: false, error: "无法写入路径" };
    return { ok: true, path: "", exists: false };
  };
  await act(async () => s.score.refresh());
  assert.match(s.score.scriptBinding.error, /不存在/);
  assert.equal(s.score.canStart, false);
  await act(async () => s.score.setScript("剧情内容\n不能保存为路径"));
  assert.equal(requests.length, 1);
  await act(async () => s.score.setScript("D:\\valid.docx"));
  assert.match(s.score.scriptBinding.error, /无法写入/);
  await act(async () => s.score.start());
  assert.equal(s.calls.scores.length, 0);
  await act(async () => s.score.setScript(""));
  assert.equal(s.score.canStart, true);
  assert.equal(s.app.values.script, "stored.txt");
});

test("late subtitle parses cannot replace a new mapping or cross a project change", async t => {
  let project = "first";
  const delayed = Promise.withResolvers();
  const afterSwitch = Promise.withResolvers();
  const parsed = id => ({ ok: true, busy: false, data: { id, episodes: [{ key: id, title: id }], mapping: { a: id } } });
  const s = await mount(t, { subtitle_workspace: async (action, payload) => {
    if (action === "recent") return { ok: true, busy: false, data: { jobs: [] } };
    if (action === "overview") return { ...context("a"), data: { ...context("a").data, project_id: project } };
    assert.equal(action, "parse_script");
    if (payload.path.endsWith("old.txt")) return delayed.promise;
    if (payload.path.endsWith("first.txt")) return afterSwitch.promise;
    return parsed("new");
  } }, null, true);
  let first;
  await act(async () => { first = s.sub.scriptBinding.setPath("D:\\old.txt"); });
  await act(async () => s.sub.scriptBinding.setPath("D:\\replacement.docx"));
  await act(async () => { delayed.resolve(parsed("old")); await first; });
  assert.equal(s.sub.form.script.mapping.a, "new");
  await act(async () => { first = s.sub.scriptBinding.setPath("D:\\first.txt"); });
  project = "second";
  await act(async () => s.sub.refresh());
  await act(async () => { afterSwitch.resolve(parsed("first")); await first; });
  assert.equal(s.sub.form.script, undefined);
  assert.equal(s.sub.form.scriptPath, "");
  assert.equal(s.app.values.script, "stored.txt");
});

test("v040 local ultra and unsaved API drafts cannot launch an edit or a score", async t => {
  const s = await mountModel(t, model.publicModelApi(), "ultra");
  assert.equal(s.score.canStart, false);
  await act(async () => s.app.startJob());
  await act(async () => { s.app.setField("analysis_mode", "balanced"); s.app.setModelApiDirty(true); });
  await act(async () => { await s.app.startJob(); await s.score.start(); });
  assert.equal(s.calls.edits.length, 0);
  assert.equal(s.calls.scores.length, 0);
  await act(async () => s.app.setModelApiDirty(false));
  await act(async () => s.score.start());
  assert.equal(s.calls.scores[0].analysis_mode, "balanced");
});

test("v040 changed service, effort and revoked authorization fail closed before any start", async t => {
  for (const patch of [{ baseUrl: "https://other.invalid" }, { reasoningEffort: "off" }, { enabled: false }]) {
    const s = await mountModel(t, remote);
    s.calls.api = { ...remote, ...patch };
    await act(async () => s.app.toggleTheme());
    assert.equal(s.app.environment.modelApi.baseUrl, remote.baseUrl);
    await act(async () => s.score.start());
    assert.match(s.score.error, /模型设置已变化/);
    await act(async () => s.app.startJob());
    assert.equal(s.calls.edits.length + s.calls.scores.length, 0);
  }
});

test("v040 editing the destination during a pending preflight cancels submission", async t => {
  const s = await mountModel(t, remote);
  const probe = Promise.withResolvers();
  bridge.probe_environment = () => probe.promise;
  let start;
  await act(async () => { start = s.app.startJob(); });
  await act(async () => s.app.setModelApiDirty(true));
  await act(async () => { probe.resolve({ modelApi: remote }); await start; });
  assert.equal(s.calls.edits.length, 0);
  assert.ok(notices.includes("无法开始剪辑"));
});

test("v040 confirmation rejects a different target and keeps ultra out of local preferences after disabling API", async t => {
  const s = await mountModel(t, remote, "ultra");
  let error;
  await act(async () => {
    error = await s.app.saveModelApi({ ...remote, model: "other", apiKey: "fake-credential" });
  });
  assert.match(error, /未能确认/);
  assert.equal(s.app.environment.modelApi.model, remote.model);
  s.calls.api = { ...remote, enabled: false };
  await act(async () => { error = await s.app.saveModelApi(s.calls.api); });
  assert.equal(error, "");
  assert.equal(s.app.values.analysis_mode, "thorough");
  assert.doesNotMatch(JSON.stringify(s.app.values), /fake-credential|apiKey|reasoningEffort/);
});

test("v040 episode diagnostics and logs are redacted before display or copy", async t => {
  const s = await mount(t, { get_initial_state: async () => ({ ...initial, runtime: {
    ...types.INITIAL_RUNTIME,
    episodes: [{ detail: "图片被拒绝 Authorization: Bearer private-value", modelDetail: "High · x-api-key: private-value" }],
    log: { chunk: "Authorization: Bearer private-value\n完成\napi_key=private-value", offset: 50 },
  } }) });
  assert.match(s.app.runtime.episodes[0].detail, /图片被拒绝/);
  assert.match(s.app.runtime.episodes[0].modelDetail, /High/);
  assert.doesNotMatch(JSON.stringify([s.app.runtime, s.app.logLines]), /private-value/);
});
