// STUDIO_UI_DIR points to a disposable Vite build. All requests are fulfilled locally.
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const { join, resolve } = require("node:path");
const dist = resolve(process.env.STUDIO_UI_DIR);
const origin = "https://library.invalid/";
const capture = process.env.LIB_UI_CAPTURE;
const version = "v" + require("../package.json").version;

function mockHost(version) {
  const state = {
    enabled: false, busy: false, phase: "idle", message: "", roots: [], last_scan: "",
    counts: { total: 0, music: 0, sfx: 0, duplicates: 0, missing: 0, pending: 0, failed: 0, matched: 0 },
    progress: { done: 0, total: 0 },
  };
  const root = "D:\\离线示例\\" + "音频目录_".repeat(10) + "mixed".repeat(14);
  const rows = Array.from({ length: 11 }, (_, i) => ({
    kind: i === 0 ? "music" : "unknown", source: i === 0 ? "acoustic" : "text",
    path: root + "\\样例 " + (i + 1) + ".wav",
  }));
  const qa = window.libraryTest = { state, rows, calls: [], root, failStatus: true, failEnable: true, cancelImport: true };
  const reply = fields => structuredClone({ ok: true, state, ...fields });
  const environment = { hasAsrRuntime: true, hasBundledModel: true, hasResolve: true, jobScriptExists: true };
  window.pywebview = { api: {
    async get_initial_state() {
      return { version, environment, preferences: { ui_theme: "dark" },
        runtime: { busy: false, state: "idle", episodes: [], footerNotice: "", message: "" } };
    },
    async window_set_theme() { return { ok: true }; },
    async save_preferences() { return { ok: true, environment }; },
    async pick_path(field) { return { ok: true, path: field === "music_file" ? "D:\\自选配乐.wav" : "demo" }; },
    async score_workspace_request(action) {
      if (action === "status") return { ok: true, data: null };
      if (action === "context") return { ok: true, data: { project_id: "demo", project_name: "示例", timelines: [] } };
      throw new Error("Unexpected task request");
    },
    async virtual_library_request(...args) {
      qa.calls.push(args);
      const [action, payload] = args;
      if (action === "status") {
        if (qa.failStatus) return { ok: false, error: "状态暂时不可用" };
        if (qa.defer) {
          qa.defer = false;
          const stale = reply();
          return new Promise(resolve => { qa.release = () => resolve(stale); });
        }
      } else if (action === "add") {
        if (qa.cancelAdd) return reply({ cancelled: true });
        state.roots.push({ path: root, role: payload.role, online: true, count: 0 });
        Object.assign(state, { enabled: true, busy: true, phase: "scanning", message: "正在检查音频", progress: { done: 5, total: 20 } });
      } else if (action === "cancel") {
        Object.assign(state, { busy: false, phase: "cancelled", message: "稍后可继续扫描" });
      } else if (action === "enable") {
        if (qa.failEnable) return reply({ ok: false, error: "写入失败，请检查权限。" });
        state.enabled = payload.enabled;
      } else if (action === "scan") {
        Object.assign(state, { phase: "scanning", busy: true, progress: { done: 0, total: 0 } });
        state.message = payload.full ? "正在完整重扫" : "正在核对变化";
      } else if (action === "review") {
        if (qa.failReview) return reply({ ok: false, error: "明细读取失败" });
        return reply({ items: rows.slice(payload.offset, payload.offset + payload.limit), total: rows.length });
      } else if (action === "classify") {
        if (qa.failClassify) return reply({ ok: false, error: "分类保存失败" });
        const index = rows.findIndex(row => row.path === payload.path);
        if (index < 0) throw new Error("Unknown review row");
        rows.splice(index, 1);
        if (payload.kind !== "ignore") state.counts[payload.kind]++;
        state.counts.pending = rows.length;
      } else if (action === "remove") {
        state.roots = state.roots.filter(r => r.path !== payload.path);
        for (const key in state.counts) state.counts[key] = 0;
        state.phase = "idle";
        state.message = "";
      } else if (action === "import") {
        if (qa.cancelImport) return reply({ cancelled: true });
        state.message = "导入 4 条，保留 1 条人工分类";
      } else if (action === "export") {
        state.message = "已导出分析记录";
      } else throw new Error("Unexpected action");
      return reply();
    },
  } };
}

async function exercise(browser, preview) {
  const context = await browser.newContext({ viewport: { width: preview ? 1080 : 850, height: 640 },
    offline: true, serviceWorkers: "block", reducedMotion: "reduce", locale: "zh-CN" });
  const errors = [];
  await context.route("**/*", route => {
    const url = route.request().url();
    const resource = url.slice(origin.length);
    if (url.startsWith(origin) && /^(index\.html|assets\/[\w.-]+)$/.test(resource)) {
      return route.fulfill({ path: join(dist, resource) });
    }
    errors.push("unexpected network request");
    return route.abort();
  });
  const page = await context.newPage();
  page.setDefaultTimeout(5500);
  page.on("pageerror", e => errors.push(e.message));
  if (!preview) await page.addInitScript(mockHost, version);
  await page.goto(origin + "index.html");
  await page.addStyleTag({ content: "body{background:linear-gradient(130deg,#92a7c1,#586a7c)}" });
  await page.getByText(version, { exact: true }).waitFor();
  const navigate = async name => {
    await page.locator("nav button").filter({ hasText: name }).click();
    await page.getByRole("heading", { name, exact: true }).waitFor();
  };
  const panel = page.getByRole("region", { name: "虚拟素材库" });
  const btn = name => panel.getByRole("button", { name, exact: true });
  const read = regex => panel.getByText(regex).first().waitFor();
  const fit = async name => {
    await page.waitForTimeout(190);
    const overflow = await page.evaluate(() => [...document.querySelectorAll("main, [aria-labelledby=library-heading], [role=dialog], ul, li, [role=dialog] button, [aria-labelledby=library-heading] button")]
      // The switch's lens has an intentional canvas margin around the track.
      .filter(el => el.clientWidth > 0 && (el.getBoundingClientRect().right > innerWidth + 1 ||
        (!el.matches('[role="switch"]') && el.scrollWidth > el.clientWidth + 2)))
      .map(el => [el.tagName, el.getAttribute("role"), el.clientWidth, el.scrollWidth]));
    assert.deepEqual(overflow, [], name);
    if (capture) await page.screenshot({ path: join(capture, name + ".png") });
  };
  await navigate("素材与模板");
  if (preview) {
    await read(/仅预览/);
    await btn("添加目录").click();
    await read(/正在扫描/);
    await btn("停止扫描").click();
    await read(/已停止扫描/);
    await btn("导出记录").click();
    await read(/未读写分析文件/);
    await fit("preview");
    assert.deepEqual(errors, []);
    await context.close();
    return;
  }
  await read(/状态暂时不可用/);
  await page.evaluate(() => { libraryTest.failStatus = false; });
  await btn("刷新状态").click();
  await read(/尚未添加目录/);
  assert.equal(await page.evaluate(() => libraryTest.calls.some(([a]) => a === "review")), false);
  await fit("empty");
  const toggle = panel.getByRole("switch");
  await toggle.click();
  await read(/写入失败/);
  assert.equal(await toggle.getAttribute("aria-checked"), "false");
  await page.evaluate(() => { libraryTest.failEnable = false; });
  await toggle.click();
  await page.waitForFunction(() => libraryTest.state.enabled);
  await panel.getByRole("radio", { name: "音效", exact: true }).click();
  await page.evaluate(() => { libraryTest.cancelAdd = true; });
  await btn("添加目录").click();
  await read(/已取消添加目录/);
  await page.evaluate(() => { libraryTest.cancelAdd = false; });
  await panel.getByRole("radio", { name: "混合识别" }).click();
  await btn("添加目录").click();
  await read(/5 \/ 20/);
  assert.equal(await panel.getByRole("progressbar").getAttribute("aria-valuenow"), "25");
  for (const name of ["添加目录", "移除目录", "核对变化", "导入记录", "导出记录"]) {
    assert.equal(await btn(name).isDisabled(), true, name);
  }
  await fit("scanning");
  await btn("停止扫描").click();
  await read(/扫描已停止/);
  await btn("完整重扫").click();
  await read(/正在完整重扫/);
  assert.equal(await panel.getByRole("progressbar").count(), 0);
  await page.evaluate(() => {
    const s = libraryTest.state;
    Object.assign(s, { phase: "failed", busy: false, message: "目录已断开", last_scan: "2026-12-17 10:00" });
    s.roots[0].online = false;
    s.counts.missing = 1;
  });
  await read(/目录离线/);
  await btn("核对变化").click();
  await read(/正在核对变化/);
  await page.evaluate(() => {
    const s = libraryTest.state;
    Object.assign(s, { phase: "completed", busy: false, message: "核对结束" });
    Object.assign(s.roots[0], { online: true, count: 21 });
    Object.assign(s.counts, { total: 20, pending: 11, failed: 1, music: 8, sfx: 0, duplicates: 1, missing: 0, matched: 4 });
  });
  await read(/已记录 20 条素材/);
  await fit("ready");
  await page.evaluate(() => { libraryTest.failReview = true; });
  await btn("人工分类（11）").click();
  const dialog = page.getByRole("dialog");
  const action = name => dialog.getByRole("button", { name, exact: true });
  await dialog.getByText(/明细读取失败/).waitFor();
  await page.evaluate(() => { libraryTest.failReview = false; });
  await action("刷新列表").click();
  await dialog.getByText(/声学测量/).waitFor();
  assert.equal(await dialog.getByRole("listitem").count(), 10);
  await fit("review");
  await action("下一页").click();
  await dialog.getByText("样例 11.wav", { exact: true }).waitFor();
  await page.evaluate(() => { libraryTest.failClassify = true; });
  await action("音乐").click();
  await dialog.getByText(/分类保存失败/).waitFor();
  await page.evaluate(() => { libraryTest.failClassify = false; });
  await action("音乐").click();
  await dialog.getByText(/第 1–10 条，共 10 条/).waitFor();
  await action("音效").first().click();
  await dialog.getByText(/共 9 条/).waitFor();
  await action("忽略").first().click();
  await dialog.getByText(/共 8 条/).waitFor();
  await action("关闭详情").click();
  await dialog.waitFor({ state: "hidden" });
  await btn("导入记录").click();
  await read(/已取消导入分析记录/);
  await page.evaluate(() => { libraryTest.cancelImport = false; });
  await btn("导入记录").click();
  await read(/导入 4 条，保留 1 条人工分类/);
  await btn("导出记录").click();
  await read(/已导出分析记录/);
  await page.getByRole("button", { name: "浏览音乐（文件）" }).click();
  await page.waitForFunction(() => document.querySelector("#field-music_file")?.value.endsWith("自选配乐.wav"));
  await page.getByText("虚拟素材库 · 9 条 · 手动路径备用", { exact: true }).waitFor();
  await fit("manual-backup");
  await navigate("自动配乐音效");
  const sources = page.getByRole("region", { name: "素材与模型" });
  await sources.getByText(/虚拟素材库 · 9 条/).waitFor();
  await sources.getByText("手动路径备用").waitFor();
  await sources.getByText(/虚拟素材库 · 1 条/).waitFor();
  assert.doesNotMatch(await sources.innerText(), /自选配乐.wav|跳过虚拟素材库/);
  await sources.scrollIntoViewIfNeeded();
  await fit("score-priority");
  await page.evaluate(() => { libraryTest.state.counts.music = 10; });
  await sources.getByText(/虚拟素材库 · 10 条/).waitFor({ timeout: 9000 });
  await navigate("新建剪辑");
  await page.getByText("音乐 · 虚拟素材库 · 10 条").waitFor();
  await page.evaluate(() => { libraryTest.state.counts.music = 9; });
  await page.getByText("音乐 · 虚拟素材库 · 9 条").waitFor({ timeout: 9000 });
  await page.getByText("音效 · 虚拟素材库 · 1 条").waitFor();
  await navigate("素材与模板");
  await toggle.click();
  await page.waitForFunction(() => !libraryTest.state.enabled);
  await navigate("自动配乐音效");
  await sources.getByText(/自选配乐.wav/).waitFor();
  await sources.getByText("手动指定", { exact: true }).waitFor();
  await sources.getByText("系统默认", { exact: true }).waitFor();
  await navigate("素材与模板");
  await toggle.click();
  await page.waitForFunction(() => libraryTest.state.enabled);
  await page.waitForFunction(() => document.querySelector("#field-music_file")?.value.endsWith("自选配乐.wav"));
  await navigate("新建剪辑");
  await page.getByText("音乐 · 虚拟素材库 · 9 条").waitFor();
  await page.evaluate(() => { libraryTest.defer = true; });
  await navigate("素材与模板");
  await page.waitForFunction(() => typeof libraryTest.release === "function");
  await btn("移除目录").click();
  await read(/保留原文件和已有工程引用/);
  await btn("取消").click();
  assert.equal(await page.evaluate(() => libraryTest.calls.some(([a]) => a === "remove")), false);
  await btn("移除目录").click();
  await btn("确认移除").click();
  await read(/已解除目录登记/);
  await page.evaluate(() => libraryTest.release());
  await toggle.click();
  await page.waitForFunction(() => !libraryTest.state.enabled);
  await read(/尚未添加目录/);
  await page.getByText(/优先使用手动路径，未指定的类别使用系统默认来源/).waitFor();
  const { calls, root } = await page.evaluate(() => ({ calls: libraryTest.calls, root: libraryTest.root }));
  const commands = action => calls.filter(([a]) => a === action);
  assert.deepEqual(commands("add"), [["add", { role: "sfx" }], ["add", { role: "auto" }]]);
  assert.deepEqual(commands("scan"), [["scan", { full: true }], ["scan", { full: false }]]);
  assert.deepEqual(commands("remove"), [["remove", { path: root }]]);
  for (const a of ["status", "cancel", "import", "export"]) assert.ok(commands(a).every(args => args.length === 1));
  assert.ok(commands("review").every(([, p]) => p.limit === 10 && [0, 10].includes(p.offset)));
  assert.deepEqual(commands("classify").map(([, p]) => p.kind), ["music", "music", "sfx", "ignore"]);
  assert.deepEqual(errors, []);
  await context.close();
}

(async () => {
  const browser = await chromium.launch({ headless: true, executablePath: process.env.EDGE_BIN,
    args: ["--disable-gpu", "--disable-webgl", "--disable-background-networking", "--disable-sync", "--disable-component-update"] });
  try {
    await exercise(browser, false);
    console.log("PASS: desktop bridge fixture, all 10 actions, narrow window, recovery, stale replies and source precedence");
    await exercise(browser, true);
    console.log("PASS: standalone preview, no native bridge, files or network");
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
