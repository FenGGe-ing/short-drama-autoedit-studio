// Run against a built UI. No profile, real bridge, network requests or local media.
// The existing offline suites exercise the CSS fallback. This one requires real WebGL2.
const assert = require("node:assert/strict");
const { mkdirSync } = require("node:fs");
const { join } = require("node:path");
const { chromium } = require("playwright");
const { PNG } = require("playwright-core/lib/utilsBundle");
const origin = "https://overlays.invalid/";
const dist = process.env.STUDIO_UI_DIR || join(__dirname, "../../ui_dist");
const out = process.env.OVERLAY_OUT;
const version = "v" + require("../package.json").version;
if (out) mkdirSync(out, { recursive: true });

function host({ version, theme }) {
  const root = "D:\\测试音频";
  const files = Array.from({ length: 142 }, (_, i) => ({
    path: root + "\\配音音色\\音色样例" + (i + 1) + ".mp3", kind: "unknown", source: "unknown",
  }));
  const state = {
    enabled: true, busy: false, phase: "idle", message: "", last_scan: "",
    roots: [{ path: root, role: "auto", online: true, count: 29151 }],
    progress: { done: 0, total: 0 },
    counts: { pending: files.length, music: 23485, sfx: 5365, total: 28992, missing: 0, failed: 0, duplicates: 159, matched: 20 },
  };
  const environment = { hasBundledModel: true, hasAsrRuntime: true, hasResolve: true, jobScriptExists: true,
    modelApi: { enabled: false, protocol: "responses", model: "", baseUrl: "", hasKey: false } };
  const chunk = "测试日志，检查悬浮按钮背景。\n".repeat(120);
  const runtime = {
    log: { reset: true, chunk, offset: chunk.length, totalSize: chunk.length, hasMore: false },
    busy: false, state: "failed", progress: 50, stateLabel: "失败", jobDir: "demo",
    episodes: [{ index: 0, name: "第 1 集", episode: "1", rawState: "failed", stateLabel: "失败", detail: "测试任务，请复核。" }],
  };
  window.pywebview = { api: {
    async get_initial_state() { return { version, runtime, preferences: { ui_theme: theme }, environment }; },
    async window_set_theme() { return { ok: true }; },
    async save_preferences() { return { ok: true, environment }; },
    async probe_environment() { return environment; },
    async workspace_script_request() { return { ok: true, path: "", exists: false }; },
    async subtitle_workspace(action) {
      if (action === "recent") return { ok: true, busy: false, data: { jobs: [] } };
      if (action === "overview") return { ok: true, busy: false, data: {
        project_id: "fixture", project_name: "预览", current_timeline: "one",
        timelines: [{ id: "one", name: "第1集", fps: 25, episode: 1, kit_output: false, audio_tracks: [{ index: 1, name: "对白" }] }],
        presets: ["字幕甲", "字幕乙"], fallback: "字幕甲", fallback_ready: true,
      } };
      throw new Error("No real tasks allowed");
    },
    async virtual_library_request(action, payload) {
      if (action === "review") return { ok: true, state, items: files.slice(payload.offset, payload.offset + payload.limit), total: files.length };
      return { ok: true, state };
    },
  } };
}

async function check(browser, theme) {
  const context = await browser.newContext({ offline: true, locale: "zh-CN", serviceWorkers: "block",
    viewport: { width: 1180, height: 760 }, reducedMotion: "reduce" });
  const errors = [];
  await context.route("**/*", route => {
    const url = route.request().url();
    const name = url.slice(origin.length);
    if (url.startsWith(origin) && /^(index\.html|assets\/[\w.-]+)$/.test(name))
      return route.fulfill({ path: join(dist, name) });
    errors.push("Unexpected network request");
    return route.abort();
  });
  const page = await context.newPage();
  page.setDefaultTimeout(10000);
  page.on("pageerror", e => { console.error(e.message); errors.push(e.message); });
  await page.addInitScript(host, { version, theme });
  await page.goto(origin + "index.html");
  await page.addStyleTag({ content: "body{background:linear-gradient(130deg,#92a7c1,#586a7c)}" });
  const navigate = async label => {
    await page.locator("nav button").filter({ hasText: label }).click();
    await page.waitForFunction(s => document.querySelector("nav [aria-current]")?.textContent.includes(s), label);
    await page.waitForTimeout(420);
  };
  await page.getByText(version, { exact: true }).waitFor();
  await navigate("素材与模板");
  await page.locator("nav [data-glass-ready]").first().waitFor();
  assert.equal(await page.evaluate(() => document.documentElement.classList.contains("dark")), theme === "dark");
  const drawer = page.locator(".studio-sheet");
  const open = async () => {
    await page.getByRole("button", { name: /人工分类/ }).click();
    await drawer.getByText(/共 142 条/).waitFor();
    await page.mouse.move(30, 550);
    await page.waitForTimeout(600);
  };
  const close = async () => {
    await page.keyboard.press("Escape");
    await drawer.waitFor({ state: "detached" });
  };
  const capture = async label => {
    await page.waitForTimeout(350);
    if (out) await page.screenshot({ path: join(out, theme + "-" + label + ".png") });
    const leaked = await page.locator("[data-glass-skip][data-glass-ready], [data-glass-skip] [data-glass-ready]").count();
    assert.equal(leaked, 0, label + " unexpectedly joined the page's lens pass");
  };
  await open();
  await capture("review");
  await drawer.getByText("下一页").click();
  await drawer.getByText(/第 11–20 条/).waitFor();
  await drawer.getByText("上一页").click();
  await drawer.getByText(/第 1–10 条/).waitFor();
  await drawer.locator("ul").evaluate(el => { el.scrollTop = el.scrollHeight; });
  await drawer.getByText("音色样例10.mp3", { exact: true }).waitFor();
  await close();

  // Change the pixels behind the same drawer, including its nested buttons.
  const shots = [];
  for (const color of ["#ff00ff", "#00ff00"]) {
    await page.evaluate(color => {
      const plate = document.getElementById("plate") || document.createElement("div");
      plate.id = "plate";
      plate.style.cssText = "pointer-events:none;position:fixed;inset:0;z-index:32;background:" + color;
      document.body.append(plate);
    }, color);
    await open();
    const box = await drawer.boundingBox();
    const clip = { x: box.x + 14, y: box.y + 14, width: box.width - 28, height: box.height - 28 };
    shots.push(PNG.sync.read(await page.screenshot({ clip })).data);
    await close();
  }
  await page.evaluate(() => document.getElementById("plate").remove());
  let changes = 0;
  for (let i = 0; i < shots[0].length; i += 4)
    if ([0, 1, 2].some(c => Math.abs(shots[0][i+c] - shots[1][i+c]) > 3)) changes++;
  console.log(theme, "review pixels changed:", changes, "/", shots[0].length / 4);
  assert.equal(changes, 0, "The page was painted into the drawer");
  await navigate("进度与日志");
  await page.getByText("详情", { exact: true }).first().click();
  await drawer.getByText("详细说明").waitFor();
  await capture("episode");
  await close();
  await page.getByRole("radio", { name: /实时日志/ }).click();
  const terminal = page.locator(".surface-terminal.studio-scroll");
  await page.waitForFunction(() => document.querySelector(".surface-terminal.studio-scroll")?.scrollTop > 0);
  // Let the virtualizer finish its own requestAnimationFrame scroll and release follow mode.
  await terminal.evaluate(() => new Promise(resolve =>
    requestAnimationFrame(() => requestAnimationFrame(() => setTimeout(resolve, 80)))));
  await terminal.evaluate(el => { el.scrollTop = 0; });
  await page.locator(".studio-log-jump").waitFor();
  await capture("log");
  await page.locator(".studio-log-jump").click();
  await page.locator(".studio-log-jump").waitFor({ state: "hidden" });
  await page.evaluate(() => window.__autoeditRequestClose());
  await page.getByText("继续运行").waitFor();
  await page.waitForFunction(() => {
    const dialog = document.querySelector(".studio-dialog");
    return dialog && !dialog.hasAttribute("data-starting-style") && getComputedStyle(dialog).opacity === "1";
  });
  await capture("confirm");
  await page.getByText("继续运行").click();
  await page.getByText("继续运行").waitFor({ state: "hidden" });
  await navigate("新建字幕尾帧");
  for (const [index, label] of ["track", "preset"].entries()) {
    await page.locator("main [role=combobox]").nth(index).click();
    await page.getByRole("option").first().waitFor();
    await page.waitForTimeout(450);
    await capture(label);
    await page.getByRole("option").last().click();
    await page.getByRole("option").first().waitFor({ state: "hidden" });
  }
  await navigate("环境与高级");
  await page.getByRole("radio", { name: "API", exact: true }).click();
  await page.locator('[aria-labelledby="model-api-title"] [role=combobox]').click();
  await page.getByRole("option").first().waitFor();
  await page.waitForTimeout(500);
  await capture("select");
  await page.getByRole("option", { name: "Max", exact: true }).click();
  await page.getByText("载入已有任务", { exact: true }).hover();
  await page.locator(".studio-tooltip").first().waitFor();
  await capture("tooltip");
  await page.locator("nav button").filter({ hasText: "素材与模板" }).click();
  await page.waitForFunction(() => {
    const toast = document.querySelector("[data-glass-toast][data-front]");
    return toast && !toast.hasAttribute("data-starting-style") && getComputedStyle(toast).opacity === "1";
  });
  await capture("toast");
  assert.deepEqual(errors, []);
  console.log(theme, "PASS: drawers, log jump, dialog, docks, menus, tooltip and toast");
  await context.close();
}

(async () => {
  const browser = await chromium.launch({ headless: true, executablePath: process.env.EDGE_BIN,
    args: ["--disable-background-networking", "--disable-sync", "--disable-component-update",
      "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--enable-webgl"] });
  try {
    for (const theme of ["dark", "light"]) await check(browser, theme);
  } finally {
    await browser.close();
  }
})().catch(err => { console.error(err); process.exitCode = 1; });
