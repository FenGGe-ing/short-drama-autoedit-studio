// Based on workspaceAsyncRc5.test.cjs, with isolated host events and controllable timers.
// Keep React, the stores and bridge live. No DOM, WebView, task files or subprocesses.
const { readFileSync } = require("node:fs");
const { join, resolve } = require("node:path");
const { createRequire } = require("node:module");
const front = resolve(__dirname, "..");
const use = createRequire(join(front, "package.json"));
const ts = use("typescript");
const React = use("react");
const { createRoot } = use("react-dom/client");
const { act, createElement } = React;
global.IS_REACT_ACT_ENVIRONMENT = true;

const code = new Map();
function compile(name) {
  if (!code.has(name)) {
    const text = readFileSync(join(front, "src", name), "utf-8");
    const js = ts.transpileModule(text, { fileName: name, compilerOptions: {
      target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX
    }}).outputText;
    code.set(name, new Function("exports", "require", js));
  }
  return code.get(name);
}
const noView = () => null;
function createFixture({ probeResults = false } = {}) {
  const s = { traces: [], notices: [], calls: [], writes: [], closed: [], timers: new Map() };
  let id = 0;
  const native = new EventTarget();
  const previousWindow = global.window;
  const previousFrame = global.requestAnimationFrame;
  global.window = Object.assign(native, {
    HTMLIFrameElement: class {}, setTimeout(fn, ms) { s.timers.set(++id, { ms, fn }); return id; },
    clearTimeout(token) { s.timers.delete(token); },
    matchMedia: () => ({ matches: false })
  });
  global.requestAnimationFrame = () => 0;
  s.fire = async ms => {
    const entry = [...s.timers].find(([, timer]) => timer.ms === ms);
    if (!entry) throw new Error("No timer for " + ms + ". Available " + [...s.timers.values()].map(v => v.ms));
    s.timers.delete(entry[0]);
    await act(async () => { await entry[1].fn(); });
  };
  const deps = {
    "../../package.json": use("./package.json"),
    "@/lib/studioTheme": { applyStudioTheme() {} },
    "@/components/liquid-glass/glass-toast": { toast: new Proxy({}, {get: (_, level) =>
      (msg, info) => s.notices.push([level, msg, info?.description]) }) },
    "@/components/liquid-glass/glass-button-group": { GlassButtonGroup: noView, GlassButtonGroupItem: noView },
    "@/components/liquid-glass/glass-select": { GlassSelect: noView },
    "@/components/ui/studio-glass-card": { StudioGlassCard: noView },
    "@/components/ui/button": { Button: noView },
    "@/components/ui/badge": { Badge: noView, stateToBadgeTone: noView },
    "@/components/ui/progress": { ProgressBar: noView },
    "@/components/motion/primitives": { BlurSwap: noView, RollingNumber: noView },
    "@/lib/motion": {},
    "motion/react": {motion:{div:"div"}},
    "@/components/ui/segmented-control": { SegmentedControl: noView },
    "@/components/ui/switch": { Switch: noView },
    "@/components/ui/input": { Input: noView },
    "@/components/ui/workspace-script-field": { WorkspaceScriptField: noView },
    "@/views/SubtitleTailResults": { SubtitleTailResults: noView },
  };
  const load = name => {
    const mod = {};
    compile(name)(mod, key => Object.hasOwn(deps,key) ? deps[key] : use(key));
    return mod;
  };
  for (const name of ["types","utils","modelApi","workspaceScript","virtualLibrary","virtualLibraryMock","subtitleWorkspace","scoreWorkspace","timelineCatalog","bridge"]) {
    deps["@/lib/"+name] = deps["./"+name] = load("lib/"+name+".ts");
  }
  s.lib = deps["@/lib/bridge"];
  s.types = deps["./types"];
  deps["./workspaceScript"] = load("store/workspaceScript.ts");
  deps["./taskActivity"] = load("store/taskActivity.ts");
  const app = deps["@/store/appStore"] = deps["./appStore"] = load("store/appStore.tsx");
  deps["./timelineDetails"] = load("store/timelineDetails.ts");
  const { useScoreWorkspace } = load("store/scoreWorkspace.ts");
  deps["@/store/subtitleSaveLocks"] = deps["./subtitleSaveLocks"] = load("store/subtitleSaveLocks.ts");
  const { useSubtitleWorkspace } = load("store/subtitleWorkspace.ts");
  const { FloatingDock } = load("components/layout/FloatingDock.tsx");
  if (probeResults) deps["@/views/SubtitleTailResults"] = load("views/SubtitleTailResults.tsx");
  const { SubtitleTailView, SubtitleTailDock } = load("views/SubtitleTailView.tsx");
  const version = s.lib.UI_VERSION;
  const environment = { hasAsrRuntime: true, hasResolve: true, hasBundledModel: true, jobScriptExists: true,
    modelApi: deps["./modelApi"].publicModelApi() };
  const saved = { ...s.types.DEFAULT_FORM_VALUES, title: "已保存的剧名", installation:"component",
    script: "remembered.txt", media_root: "input", output_root: "separate", episode_selection:"8", plan_only:true };
  const initial = { version, environment, preferences: saved, runtime: s.types.INITIAL_RUNTIME };
  s.saved = saved;
  s.initial = initial;
  s.api = {
    async get_initial_state() { return initial; },
    async save_preferences(data) { s.writes.push({...data}); return {ok:true, environment}; },
    async window_request_close(data) { s.closed.push({...data}); return {ok:true}; },
    async window_set_theme() { return {ok:true}; },
    async probe_environment() { return environment; },
    async score_workspace_request(action) {
      if (action === "status") return {ok:true,busy:false,data:null,active_job_id:null};
      throw new Error("Unexpected score action: " + action);
    },
    async workspace_script_request() {return {ok:true, exists:false, path:""};},
    async subtitle_workspace(action) {
      if (action === "recent") return {ok:true,busy:false,data:{jobs:[]}};
      if (action === "overview") return {ok:true,busy:false,data:s.overview};
      throw new Error("Unexpected subtitle action: " + action);
    },
  };
  s.actual = new Proxy(s.api,{get(obj,key) {
    if (!obj[key]) return undefined;
    return (...args) => {s.calls.push([key,...args]);return obj[key](...args);};
  }});
  s.count = (key,action) => s.calls.filter(a => a[0]===key && (!action || a[1]===action)).length;
  s.overview = { project_id:"stable",project_name:"离线工程",current_timeline:"tl",presets:[],fallback:null,
    timelines: [{id:"tl",name:"片段一",fps:25,episode:1,kit_output:false,
      audio_tracks: [1,2].map(index=>({index,enabled:true,clip_count:4,name:"轨"+index}))}] };
  s.connect = () => {
    native.pywebview = {api:s.actual};
    native.dispatchEvent(new Event("pywebviewready"));
  };
  const root = createRoot({ nodeType: 1, tagName: "DIV", addEventListener() {},
    ownerDocument: { nodeType: 9, addEventListener() {}, defaultView: native } });
  function ResultsProbe(props) {
    s.results = deps["@/views/SubtitleTailResults"].SubtitleTailResults(props);
    return null;
  }
  function SubtitleProbe() {
    // Execute the actual view hooks and read the actual element props. Do not render any UI.
    const props = {workspace:s.sub,scoreBusy:s.score.busy};
    s.view = SubtitleTailView(props);
    s.dock = SubtitleTailDock(props);
    s.results = undefined;
    if (probeResults && s.sub.job) {
      return createElement(ResultsProbe, propsOf(s.view, p => p.job === s.sub.job && p.workspace === s.sub));
    }
    return null;
  }
  function EditProbe() {
    s.editDock = FloatingDock({subtitleBusy:s.sub.busy,scoreBusy:s.score.busy});
    return null;
  }
  function Probe() {
    s.app = app.useAppStore();
    const active = s.app.activeView;
    s.sub = useSubtitleWorkspace(s.app.ready && active === "subtitle-tail" && !s.app.runtime.busy && s.app.activity.score === "idle");
    s.score = useScoreWorkspace(active === "score");
    s.traces.push({ error:s.sub.error, busy:s.sub.busy, id:s.sub.job?.job_id });
    return active === "subtitle-tail" ? createElement(SubtitleProbe) : active === "score" ? null : createElement(EditProbe);
  }
  s.mount = async (mode = "ready") => {
    if (mode === "ready") s.connect();
    else if (mode === "empty") native.pywebview = { api:{} };
    await act(async () => root.render(createElement(app.AppProvider, null, createElement(Probe))));
  };
  s.switch = view => act(async () => { s.app.setActiveView(view); });
  s.dispose = async () => {
    try {
      await act(async () => root.unmount());
    } finally {
      global.window = previousWindow;
      global.requestAnimationFrame = previousFrame;
    }
  };
  return s;
}
function propsOf(root, test) {
  const descend = item => {
    if (Array.isArray(item)) {
      for (const el of item) { const props = descend(el); if (props) return props; }
    }
    if (!item?.props) return;
    if (test(item.props)) return item.props;
    return descend(item.props.children);
  };
  const found = descend(root);
  if (!found) throw new Error("Control not found: "+test.toString());
  return found;
}
module.exports = {createFixture,propsOf,act};
