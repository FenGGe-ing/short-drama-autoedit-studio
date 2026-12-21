// After npm run build, run with Playwright on NODE_PATH. No server, network, user profile or native bridge.
const assert = require("node:assert/strict");
const { randomBytes } = require("node:crypto");
const { join } = require("node:path");
const { chromium } = require("playwright");
const dist = process.env.STUDIO_UI_DIR || join(__dirname, "../../ui_dist");
const secret = randomBytes(20).toString("hex");
const version = "v" + require("../package.json").version;
const origin = "https://studio.invalid/";
const capture = process.env.STUDIO_UI_CAPTURE;
const results = [];

function mockHost({ secret, theme, version }) {
  const local = { enabled: false, protocol: "responses", model: "", baseUrl: "https://api.openai.com/v1", hasKey: false };
  const qa = window.qa = { api: { ...local }, probes: [], saves: [], scores: [], edits: [], leaks: 0 };
  const environment = () => ({
    modelApi: { ...qa.api }, hasBundledModel: true, hasAsrRuntime: true, hasResolve: true,
    installationDetected: "demo", resolveDetected: "demo", jobScriptExists: true, bundledModelLabel: "Qwen4",
  });
  const inspect = (payload) => {
    if (/apiKey|reasoningEffort|modelApi/.test(JSON.stringify(payload)) || JSON.stringify(payload).includes(secret)) qa.leaks++;
  };
  const publicFields = ({ apiKey, ...fields }) => {
    if (JSON.stringify(fields).includes(secret)) qa.leaks++;
    return { ...fields, hasKey: apiKey === secret };
  };
  const runtime = {
    busy: false, state: "failed", stateLabel: "失败", message: "一集需复核", progress: 50, jobDir: "demo",
    episodes: [
      { index: 0, episode: "1", name: "第 1 集", rawState: "completed", stateLabel: "已完成",
        detail: "已保存剪辑计划。", modelDetail: "studio-vision · 请求 High · 服务端未确认 · 请求 6/6\n输入 4800 tokens · 输出 360 tokens" },
      { index: 1, episode: "2", name: "第 2 集", rawState: "failed", stateLabel: "失败",
        modelDetail: "studio-vision · 请求 Max · 图像输入不受支持", detail: "模型未能识别画面，".repeat(7) + "保留原剪，请复核。" },
    ],
  };
  window.pywebview = { api: {
    async get_initial_state() {
      return { version, runtime, preferences: { ui_theme: theme, script: "editor-only.docx", title: "本地样例" }, environment: environment() };
    },
    async window_set_theme() { return { ok: true }; },
    async probe_environment() { return environment(); },
    async save_preferences(fields) { inspect(fields); return { ok: true, environment: environment() }; },
    async test_model_api(fields) {
      qa.probes.push(publicFields(fields));
      if (qa.reject) throw new Error(secret);
      if (qa.fail) return { ok: false, error: "思考档位不受支持，" + secret + " Authorization: Bearer sample-private" };
      return { ok: true, message: "文字、图片和结构化输出测试通过 · studio-vision · 服务端未确认" };
    },
    async save_model_api(fields) {
      const data = publicFields(fields);
      qa.saves.push(data);
      qa.api = data.clearKey ? { ...local } : { ...data, hasKey: data.hasKey || qa.api.hasKey };
      return { ok: true, environment: environment() };
    },
    async start_job(payload) { inspect(payload); qa.edits.push(payload); return { ok: true, runtime }; },
    async pick_path(key, type, prior) {
      qa.pick = [key, type, prior];
      return { ok: true, path: "D:\\music-only.docx" };
    },
    async workspace_script_request(action, payload) {
      if (payload.scope !== "score" || payload.project_id !== "demo") throw new Error("Unexpected project");
      if (action === "set") qa.scorePath = payload.path;
      return { ok: true, path: qa.scorePath || "", exists: Boolean(qa.scorePath) };
    },
    async score_workspace_request(action, payload) {
      if (action === "status") return { ok: true, busy: false, data: null };
      if (action === "context") return { ok: true, busy: false, data: {
        project_id: "demo", project_name: "模拟工程", current_timeline: "a",
        timelines: [{ id: "a", name: "第 17 集" }, { id: "b", name: "第 18 集" }],
      } };
      inspect(payload);
      qa.scores.push(payload);
      return { ok: true, busy: false, data: { state: "failed", job_id: "demo", log_lines: [], items: [
        { source_timeline_id: "a", source_timeline_name: "第 17 集", state: "failed", error: "未写入副本",
          model_detail: "studio-vision · 图像输入被拒绝" },
      ] } };
    },
  } };
}

async function exercise(browser, theme, width, height) {
  const context = await browser.newContext({ viewport: { width, height }, offline: true, serviceWorkers: "block",
    reducedMotion: "reduce", locale: "zh-CN" });
  const errors = [];
  await context.route("**/*", route => {
    const url = route.request().url();
    const path = url.slice(origin.length);
    if (url.startsWith(origin) && /^(index\.html|assets\/[\w.-]+)$/.test(path)) return route.fulfill({ path: join(dist, path) });
    errors.push("unexpected request");
    return route.abort();
  });
  const page = await context.newPage();
  page.setDefaultTimeout(4500);
  page.on("pageerror", err => errors.push(err.name));
  page.on("console", msg => { if (msg.text().includes(secret)) errors.push("credential in console"); });
  await page.addInitScript(mockHost, { theme, version, secret });
  await page.goto(origin + "index.html");
  await page.addStyleTag({ content: "body{background:linear-gradient(140deg,#7b8aaf,#badadf 48%,#9c83a2)}" });
  const main = page.locator("main");
  const settings = page.locator('[aria-labelledby="model-api-title"]');
  const key = page.locator("#model-api-key");
  const action = name => settings.getByRole("button", { name, exact: true });
  const radio = name => page.getByRole("radio", { name, exact: true });
  const navigate = async name => {
    await page.locator("nav button").filter({ hasText: name }).click();
    await page.waitForFunction(name => document.querySelector("nav [aria-current]")?.textContent.includes(name), name);
    await page.waitForTimeout(180);
  };
  const fit = async name => {
    assert.ok(await main.evaluate(el => el.scrollWidth <= el.clientWidth + 1), name + " overflow");
    assert.ok(await page.evaluate(() => [...document.querySelectorAll("main button, main input")].every(el => {
      const r = el.getBoundingClientRect();
      return r.width < 2 || r.right < innerWidth + 1;
    })), name + " control boundary");
    if (capture) await page.screenshot({ path: join(capture, theme + "-" + name + ".png") });
    results.push(theme + " " + name);
  };
  const select = settings.locator('[role="combobox"]');
  await page.getByText(version, { exact: true }).waitFor();
  assert.equal(await radio("超精细").count(), 0);
  await navigate("环境与高级");
  await radio("API").click();
  await key.waitFor();
  await settings.getByText(/输入和输出长度由服务端决定/).waitFor();
  assert.equal(await settings.getByText(/向 Anthropic 官方查询/).count(), 0);
  await settings.evaluate(el => el.scrollIntoView({ block: "center" }));
  await page.waitForTimeout(270);
  assert.match(await select.innerText(), /High/);
  const boxes = await Promise.all([page.locator("#model-api-id"), select, key].map(el => el.boundingBox()));
  assert.ok(boxes[0].x + boxes[0].width < boxes[1].x && boxes[1].x + boxes[1].width < boxes[2].x);
  await fit("api");
  assert.ok(boxes.every(box => Math.abs(box.y - boxes[0].y) < 4 && Math.abs(box.height - 40) <= 2), JSON.stringify(boxes));
  await select.click();
  const options = page.getByRole("option");
  await options.first().waitFor();
  assert.deepEqual(await options.allInnerTexts(), ["Off", "Low", "Medium", "High", "XHigh", "Max"]);
  const contrast = await options.first().evaluate(el => {
    const luminance = color => color.match(/[\d.]+/g).slice(0, 3).reduce((sum, byte, i) => {
      const x = Number(byte) / 255;
      return sum + [0.2126, 0.7152, 0.0722][i] * (x < 0.04045 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4);
    }, 0);
    const fg = luminance(getComputedStyle(el).color);
    const bg = luminance(getComputedStyle(el.closest("[data-glass-popup]")).backgroundColor);
    return (Math.max(fg, bg) + 0.05) / (Math.min(fg, bg) + 0.05);
  });
  assert.ok(contrast >= 4.5, "fallback menu has insufficient contrast");
  await fit("efforts");
  await page.getByRole("option", { name: "Max", exact: true }).click();
  const url = page.locator("#model-api-url");
  const model = page.locator("#model-api-id");
  const defaultUrl = await url.inputValue();
  await model.fill("deepseek-v4.1-flash");
  await url.fill("https://api.deepseek.com.proxy.invalid/v1");
  assert.equal(await action("改用 deepseek-flash").count(), 0);
  await url.fill("https://api.deepseek.com/v1");
  await key.fill(secret);
  await action("测试连接").click();
  await action("保存并启用").click();
  await fit("deepseek-id");
  await action("改用 deepseek-flash").click();
  assert.equal(await model.inputValue(), "deepseek-flash");
  assert.equal(await key.evaluate((field, secret) => field.value === secret, secret), true);
  assert.match(await select.innerText(), /按任务分配（推荐）/);
  assert.ok(await page.evaluate(() => !qa.saves.length && !qa.probes.length));
  await select.click();
  await options.first().waitFor();
  assert.deepEqual(await options.allInnerTexts(), ["按任务分配（推荐）", "关闭思考", "固定 Max", "固定 High", "固定 Low", "服务默认"]);
  await fit("flash-efforts");
  await page.getByRole("option", { name: "关闭思考", exact: true }).click();
  await action("测试连接").click();
  await settings.getByText(/服务端未确认/).waitFor();
  assert.equal(await page.evaluate(() => qa.probes.at(-1).reasoningEffort), "none");
  await model.fill("deepseek-flash-other");
  assert.match(await select.innerText(), /Max/);
  await model.fill("deepseek-flash");
  assert.match(await select.innerText(), /关闭思考/);
  await url.fill(defaultUrl);
  assert.match(await select.innerText(), /Max/);
  await page.locator("#model-api-id").fill("studio-vision");
  await key.fill(secret);
  await action("测试连接").click();
  await settings.getByText(/服务端未确认/).waitFor();
  assert.equal(await key.evaluate((input, secret) => input.type === "password" && input.value === secret, secret), true);
  assert.ok(await page.evaluate(() => !qa.saves.length && !qa.api.enabled && qa.probes[1].hasKey && qa.probes[1].reasoningEffort === "max"));
  await page.evaluate(() => { qa.fail = true; });
  await action("测试连接").click();
  await settings.getByRole("alert").filter({ hasText: "思考档位不受支持" }).waitFor();
  const visible = await page.locator("body").innerText();
  assert.ok(!visible.includes(secret) && !visible.includes("sample-private"));
  await page.evaluate(() => { qa.reject = true; });
  await action("测试连接").click();
  await settings.getByText(/未能完成连接测试/).waitFor();
  await page.evaluate(() => { qa.fail = qa.reject = false; });
  await action("保存并启用").click();
  await settings.getByText(/密钥已保存/).waitFor();
  assert.ok(await page.evaluate(() => JSON.stringify(qa.probes[1]) === JSON.stringify(qa.saves[0])));
  assert.equal(await key.inputValue(), "");
  results.push(theme + " test/save isolation");
  await radio("Anthropic Messages").click();
  await settings.getByText(/向 Anthropic 官方查询/).waitFor();
  await page.locator("#model-api-id").fill("studio-vision");
  await action("测试连接").click();
  await settings.getByText(/请重新填写 API Key/).waitFor();
  assert.equal(await page.evaluate(() => qa.probes.length), 4);
  await select.click();
  await page.getByRole("option", { name: "Off", exact: true }).click();
  await key.fill(secret);
  await action("测试连接").click();
  await settings.getByText(/服务端未确认/).waitFor();
  assert.ok(await page.evaluate(() => qa.probes.at(-1).protocol === "anthropic" && qa.probes.at(-1).reasoningEffort === "off"));
  await action("保存设置").click();
  await settings.getByText(/Anthropic Messages · studio-vision · 不传思考档位/).waitFor();
  await action("测试连接").click();
  await settings.getByText(/服务端未确认/).waitFor();
  assert.ok(await page.evaluate(() => !qa.probes.at(-1).hasKey && qa.saves.length === 2));
  results.push(theme + " protocol/key boundaries");
  await navigate("新建剪辑");
  await radio("超精细").click();
  await main.evaluate(el => { el.scrollTop = el.scrollHeight; });
  await page.waitForTimeout(250);
  await fit("ultra");
  await page.getByRole("button", { name: "开始剪辑", exact: true }).click();
  await page.getByText(/保留原剪/).waitFor();
  assert.ok(await page.evaluate(() => qa.edits[0].analysis_mode === "ultra"));
  await page.getByText(/服务端未确认/).waitFor();
  await page.getByText(/请求 6\/6.*输出 360 tokens/s).waitFor();
  await page.waitForTimeout(450);
  await fit("episodes");
  await page.getByText(/保留原剪/).click();
  const drawer = page.getByRole("dialog");
  await drawer.getByText(/请求 Max.*保留原剪/s).waitFor();
  await page.keyboard.press("Escape");
  await drawer.waitFor({ state: "hidden" });
  await navigate("自动配乐音效");
  await page.getByText("模拟工程").waitFor();
  assert.equal(await radio("超精细").getAttribute("aria-checked"), "true");
  assert.equal(await page.locator("#score-script").inputValue(), "");
  await page.getByRole("button", { name: "选择多集剧本" }).click();
  await page.waitForFunction(() => document.querySelector("#score-script")?.value === "D:\\music-only.docx");
  const label = await main.getByText("分析模式", { exact: true }).boundingBox();
  assert.ok((await radio("超精细").boundingBox()).y < label.y + label.height, "analysis options wrap below label");
  await fit("score");
  await main.getByRole("button", { name: "开始配乐音效" }).click();
  await page.getByText(/图像输入被拒绝/).waitFor();
  assert.ok(await page.evaluate(() => qa.scores[0].script === "D:\\music-only.docx" && qa.scores[0].analysis_mode === "ultra"));
  assert.equal(await page.locator("#score-script").inputValue(), "D:\\music-only.docx");
  await navigate("环境与高级");
  await radio("OpenAI Responses").click();
  await url.fill("https://api.deepseek.com:443/responses");
  await model.fill("deepseek-flash");
  await key.fill(secret);
  await action("保存设置").click();
  await settings.getByText(/deepseek-flash · 按任务分配/).waitFor();
  assert.equal(await page.evaluate(() => qa.api.reasoningEffort), "auto");
  await select.click();
  await page.getByRole("option", { name: "关闭思考", exact: true }).click();
  await action("保存设置").click();
  await settings.getByText(/deepseek-flash · 关闭思考/).waitFor();
  assert.ok(await page.evaluate(() => qa.api.reasoningEffort === "none" && !qa.saves.at(-1).hasKey));
  await navigate("新建剪辑");
  await main.getByText(/deepseek-flash · 关闭思考/).waitFor();
  await navigate("环境与高级");
  assert.match(await select.innerText(), /关闭思考/);
  await radio("Anthropic Messages").click();
  assert.match(await select.innerText(), /High/);
  await action("撤销修改").click();
  assert.match(await select.innerText(), /关闭思考/);
  await radio("本地").click();
  await action("保存并切回本地").click();
  await settings.getByText(/分析模式已改为精细/).waitFor();
  await navigate("新建剪辑");
  assert.equal(await radio("精细").getAttribute("aria-checked"), "true");
  assert.ok(await page.evaluate(secret => !qa.leaks && !document.body.innerText.includes(secret) &&
    !JSON.stringify(localStorage).includes(secret), secret));
  assert.deepEqual(errors, []);
  results.push(theme + " return to local");
  await context.close();
}

(async () => {
  const browser = await chromium.launch({ headless: true, executablePath: process.env.EDGE_BIN,
    args: ["--disable-gpu", "--disable-webgl", "--disable-background-networking", "--disable-sync", "--disable-component-update"] });
  try {
    await exercise(browser, "dark", 960, 640);
    await exercise(browser, "light", 1180, 760);
    console.log("Passed", results.length, "checks", results.join(", "));
  } finally {
    await browser.close();
  }
})().catch(error => {
  console.error("Completed", results.join(", "));
  console.error(String(error.stack).replaceAll(secret, "[redacted]").slice(0, 1400));
  process.exitCode = 1;
});
