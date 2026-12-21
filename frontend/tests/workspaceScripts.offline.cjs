// NODE_PATH provides Playwright. Point STUDIO_UI_DIR at a disposable offline Vite build.
const { chromium } = require("playwright");
const { join, resolve } = require("node:path");
const assert = require("node:assert/strict");
const dist = resolve(process.env.STUDIO_UI_DIR);
const origin = "https://scripts.invalid/";
const editor = "D:\\虚构工作区\\仅新建剪辑.docx";
const version = "v" + require("../package.json").version;
const views = {
  score: { name: "自动配乐音效", selector: "#score-script", pick: /选择多集剧本/ },
  subtitle: { name: "新建字幕尾帧", selector: "#workspace-script", pick: /选择剧本/ },
};

// sessionStorage is used only by this synthetic host to survive a page reload.
function fakeHost({ editor, version }) {
  const storage = "mock-script-paths";
  const paths = JSON.parse(sessionStorage.getItem(storage) || "{}");
  const qa = window.scriptQA = {
    paths, project: "id-a", nextPick: "", requests: [], parsed: [], faults: [],
    missing: JSON.parse(sessionStorage.getItem("mock-missing") || "[]"),
    locked: sessionStorage.getItem("mock-busy") === "true",
  };
  const environment = { hasAsrRuntime: true, hasResolve: true, hasBundledModel: true, jobScriptExists: true };
  const runtime = () => ({ busy: qa.locked, state: qa.locked ? "running" : "idle", stateLabel: "模拟任务",
    episodes: [], progress: 1, message: "", footerNotice: "" });
  const overview = () => ({
    project_id: qa.project, project_name: "两个工程同名", current_timeline: "line",
    timelines: [{ id: "line", name: "第1集", fps: 25, episode: 1, kit_output: false, audio_tracks: [] }],
    presets: [], fallback: null, fallback_ready: true,
  });
  function unexpected(action) {
    qa.faults.push(action);
    return { ok: false, busy: false, error: "意外操作" };
  }
  window.pywebview = { api: {
    async get_initial_state() {
      return { version, runtime: runtime(), environment, preferences: { ui_theme: "light", script: editor } };
    },
    async poll_runtime() { return runtime(); },
    async window_set_theme() { return { ok: true }; },
    async save_preferences(values) {
      if (values.script !== editor || JSON.stringify(values).includes("虚构分集")) qa.faults.push("editor preferences");
      return { ok: true, environment };
    },
    async pick_path(key, mode) {
      if (key !== "script" || mode !== "file") return unexpected("picker");
      return qa.nextPick ? { ok: true, path: qa.nextPick } : { ok: true, cancelled: true };
    },
    async workspace_script_request(action, payload) {
      const { project_id, scope } = payload;
      const fields = action === "get" ? "project_id,scope" : "path,project_id,scope";
      if (!["get", "set"].includes(action) || !["score", "subtitle"].includes(scope) ||
          !["id-a", "id-b"].includes(project_id) || Object.keys(payload).sort().join() !== fields) {
        return unexpected("invalid script request");
      }
      qa.requests.push({ action, ...payload });
      const key = scope + "/" + project_id;
      if (action === "set") {
        if (typeof payload.path !== "string" || (payload.path && !/^D:\\虚构分集\\.+\.(docx|txt)$/i.test(payload.path))) {
          return unexpected("unexpected path");
        }
        if (payload.path) paths[key] = payload.path;
        else delete paths[key];
        sessionStorage.setItem(storage, JSON.stringify(paths));
      }
      const path = paths[key] || "";
      return { ok: true, path, exists: !!path && !qa.missing.includes(path) };
    },
    async score_workspace_request(action) {
      if (action === "status") return { ok: true, busy: false, data: null };
      if (action === "context") return { ok: true, busy: false, data: overview() };
      return unexpected("score/" + action);
    },
    async subtitle_workspace(action, payload) {
      if (action === "recent") return { ok: true, busy: false, data: { jobs: [] } };
      if (action === "overview") return { ok: true, busy: false, data: overview() };
      if (action !== "parse_script") return unexpected("subtitle/" + action);
      qa.parsed.push(payload.path);
      if (qa.missing.includes(payload.path)) return { ok: false, busy: false, error: "剧本文件不存在" };
      const key = "episode-" + qa.parsed.length;
      return { ok: true, busy: false, data: { id: key, filename: payload.path.split("\\").pop(),
        episodes: [{ key, title: "第1集" }], mapping: { line: key } } };
    },
  } };
}

async function exercise(browser) {
  const ctx = await browser.newContext({ offline: true, serviceWorkers: "block", locale: "zh-CN",
    reducedMotion: "reduce", viewport: { width: 960, height: 740 } });
  const faults = [];
  await ctx.route("**/*", route => {
    const url = route.request().url();
    const resource = url.slice(origin.length);
    if (url.startsWith(origin) && /^(index\.html|assets\/[\w.-]+)$/.test(resource)) {
      return route.fulfill({ path: join(dist, resource) });
    }
    faults.push("unexpected network request");
    return route.abort();
  });
  const page = await ctx.newPage();
  page.on("pageerror", error => faults.push(error.message));
  page.setDefaultTimeout(5000);
  await page.addInitScript(fakeHost, { editor, version });
  const initial = async () => {
    await page.getByText(version, { exact: true }).waitFor();
    await page.waitForFunction(expected => document.querySelector("#field-script")?.value === expected, editor);
  };
  const check = async () => {
    assert.deepEqual(await page.evaluate(() => scriptQA.faults), []);
    assert.deepEqual(faults, []);
  };
  const reload = async () => { await check(); await page.reload(); await initial(); };
  const writes = () => page.evaluate(() => scriptQA.requests.filter(r => r.action === "set").length);
  const input = scope => page.locator(views[scope].selector);
  const navigate = async name => {
    await page.locator("nav button").filter({ hasText: name }).click();
    await page.getByRole("heading", { name, exact: true }).waitFor();
  };
  const open = async scope => {
    await navigate(views[scope].name);
    await input(scope).waitFor();
  };
  const expectPath = async (scope, expected, valid = true) => {
    const selector = views[scope].selector;
    await page.waitForFunction(({ selector, scope, expected }) => {
      const field = document.querySelector(selector);
      const saved = scriptQA.paths[scope + "/" + scriptQA.project] || "";
      const queried = scriptQA.requests.some(r => r.action === "get" && r.scope === scope && r.project_id === scriptQA.project);
      return queried && field && !field.disabled && field.value === expected && saved === expected;
    }, { selector, scope, expected });
    if (scope === "subtitle") {
      await page.waitForFunction(({ expected, valid }) => {
        const select = document.querySelector('select[aria-label="第1集的剧本集数"]');
        if (!expected || !valid) return !select;
        return scriptQA.parsed.at(-1) === expected && select?.value === "episode-" + scriptQA.parsed.length;
      }, { expected, valid });
    }
  };
  const clear = async scope => {
    await input(scope).locator("..").locator("button[data-glass-drop]").click();
    await expectPath(scope, "");
  };
  const drop = async (scope, paths, directory = false, mode = "normal") => {
    await input(scope).evaluate((field, { paths, directory, mode }) => {
      field.scrollIntoView({ block: "center", behavior: "instant" });
      const bounds = field.getBoundingClientRect();
      const clientX = Math.floor(bounds.left + bounds.width / 2);
      const clientY = Math.floor(bounds.top + bounds.height / 2);
      const dataTransfer = new DataTransfer();
      const files = paths.map(path => {
        const name = path.split("\\").pop();
        dataTransfer.items.add(new File([], name));
        return { path, name, isDir: directory, isFile: !directory };
      });
      for (const type of ["dragenter", "dragover", "drop"]) {
        field.dispatchEvent(new DragEvent(type, { bubbles: true, cancelable: true, dataTransfer, clientX, clientY }));
      }
      if (mode === "delayed") scriptQA.deliver = () => window.__autoeditOnFileDrop(files, clientX, clientY);
      else if (mode === "no-coordinates") window.__autoeditOnFileDrop(files, null, null);
      else window.__autoeditOnFileDrop(files, clientX, clientY);
    }, { paths, directory, mode });
  };
  const paste = async (scope, value) => {
    // A synthetic paste must not touch the user's system clipboard.
    await input(scope).evaluate((field, text) => {
      field.focus();
      field.select();
      const clipboardData = new DataTransfer();
      clipboardData.setData("text/plain", text);
      if (field.dispatchEvent(new ClipboardEvent("paste", { bubbles: true, cancelable: true, clipboardData }))) {
        Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value").set.call(field, text);
        field.dispatchEvent(new InputEvent("input", { bubbles: true, data: text, inputType: "insertFromPaste" }));
      }
      field.blur();
    }, value);
  };
  const file = suffix => "D:\\虚构分集\\" + suffix;
  const final = { score: file("配乐 1.docx"), subtitle: file("字幕 2.txt") };
  const scopes = Object.keys(views);
  await page.goto(origin + "index.html");
  await initial();
  for (const scope of scopes) {
    await open(scope);
    await expectPath(scope, "");
    const picked = file(scope + " 选取.txt");
    await page.evaluate(path => { scriptQA.nextPick = path; }, picked);
    await page.getByRole("button", { name: views[scope].pick }).click();
    await expectPath(scope, picked);
    const pasted = file(scope + " 粘贴.docx");
    await paste(scope, pasted);
    await expectPath(scope, pasted);
    await clear(scope);
    await drop(scope, [final[scope]]);
    await expectPath(scope, final[scope]);
    const before = await writes();
    await drop(scope, [file("拒绝 A.docx"), file("拒绝 B.txt")]);
    await drop(scope, [file("拒绝.txt.zip")]);
    await drop(scope, [file("目录.docx")], true);
    await page.waitForTimeout(450);
    assert.equal(await writes(), before, scope + " invalid drops wrote to host");
    assert.equal(await input(scope).inputValue(), final[scope]);
  }
  await navigate("新建剪辑");
  assert.equal(await page.locator("#field-script").inputValue(), editor);
  for (const scope of scopes) { await open(scope); await expectPath(scope, final[scope]); }
  await reload();
  for (const scope of scopes) {
    await open(scope);
    await expectPath(scope, final[scope]);
    const refresh = page.getByRole("button", { name: "刷新时间线", exact: true });
    await drop(scope, [file("延迟返回.docx")], false, "delayed");
    await page.evaluate(() => { scriptQA.project = "id-b"; });
    await refresh.click();
    await expectPath(scope, "");
    const before = await writes();
    await page.evaluate(() => scriptQA.deliver());
    assert.equal(await writes(), before);
    assert.equal(await input(scope).inputValue(), "");
    const other = file(scope + " 另一部.txt");
    await drop(scope, [other], false, "no-coordinates");
    await expectPath(scope, other);
    await page.evaluate(() => { scriptQA.project = "id-a"; });
    await refresh.click();
    await expectPath(scope, final[scope]);
    assert.equal(await page.evaluate(scope => scriptQA.paths[scope + "/id-b"], scope), other);
  }
  console.log("PASS: independent picker, paste, clear, drop, invalid drops, reload, episode mapping and same-name project isolation");
  await page.evaluate(paths => sessionStorage.setItem("mock-missing", JSON.stringify(paths)), Object.values(final));
  await reload();
  for (const scope of scopes) {
    await open(scope);
    await expectPath(scope, final[scope], false);
    await page.locator("main").getByText(/失效|不存在|找不到|未找到|无法读取|无法访问|不可用|丢失|已移动|重新选择|路径无效/).first().waitFor();
    await clear(scope);
  }
  await reload();
  for (const scope of scopes) { await open(scope); await expectPath(scope, ""); }
  await page.evaluate(() => sessionStorage.setItem("mock-busy", "true"));
  await reload();
  for (const scope of scopes) {
    await open(scope);
    assert.equal(await input(scope).isDisabled(), true);
    await drop(scope, [file("锁定中.docx")]);
    await page.waitForTimeout(450);
    assert.equal(await input(scope).inputValue(), "");
  }
  assert.equal(await writes(), 0);
  await navigate("新建剪辑");
  assert.equal(await page.locator("#field-script").inputValue(), editor);
  await check();
  await ctx.close();
  console.log("PASS: missing files, persistent clear, job locks and untouched editor script");
}

(async () => {
  const browser = await chromium.launch({ headless: true, executablePath: process.env.EDGE_BIN,
    args: ["--disable-gpu", "--disable-webgl", "--disable-background-networking", "--disable-sync", "--disable-component-update"] });
  try { await exercise(browser); } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
