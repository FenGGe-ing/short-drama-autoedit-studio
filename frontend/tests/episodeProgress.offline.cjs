// Run with Playwright on NODE_PATH and STUDIO_UI_DIR pointing at an isolated Vite build.
const assert = require("node:assert/strict");
const { join } = require("node:path");
const { chromium } = require("playwright");
const dist = process.env.STUDIO_UI_DIR || join(__dirname, "../../ui_dist");
const version = "v" + require("../package.json").version;
const viewport = { width: 1180, height: 760 };
const origin = "https://studio.invalid/";

// Original four completed summaries from the rc.10 reproduction. The second is
// within one scrollbar's width of a line break. No runtime updates during sampling.
const summaries = [
  [470, 455, 62, 428, 6, 2, 2],
  [432, 430, 58, 408, 6, 3, 3, 2],
  [320, 320, 45, 310, 1, 2, 2],
  [484, 430, 60, 408, 6, 1, 1],
].map(([chars, saved, lines, matched, issues, songs, clips, extra]) =>
  `剧本${chars}字，已上字幕${saved}字，共${lines}条，源声逐字对应${matched}字` +
  (extra ? `，含剧本外的原声口语${extra}字` : "") +
  `。${issues} 项待复核，已标在时间线的 ${issues} 处。 配乐 ${songs} 首，共 ${clips} 个片段。 本集尾帧：剪辑插件原版。`);

function host({ version, theme, episodes }) {
  const environment = { hasBundledModel: true, hasAsrRuntime: true, hasResolve: true, jobScriptExists: true };
  const runtime = {
    busy: false, state: "completed", stateLabel: "已完成", progress: 100, episodes,
    message: `已保存 ${episodes.length}/${episodes.length} 集时间线。共享工程已回读核对。`,
    jobDir: "demo", jobDirName: "自动剪辑_离线分集回放", hasResultDir: true, hasLogFile: false,
  };
  window.pywebview = { api: {
    async get_initial_state() { return { version, runtime, preferences: { ui_theme: theme }, environment }; },
    async window_set_theme() { return { ok: true }; },
    async save_preferences() { return { ok: true, environment }; },
    async probe_environment() { return environment; },
  } };
}

async function measure(list, count) {
  const rows = [...list.querySelectorAll('button[aria-haspopup="dialog"]')];
  const row = rows[1];
  const text = row.querySelector(".line-clamp-2");
  const range = document.createRange();
  range.selectNodeContents(text);
  const frames = [];
  for (let i = 0; i < count; i++) {
    await new Promise(requestAnimationFrame);
    // Hover scales the whole button as it springs up. Compare the line break
    // and the details column in layout pixels, independent of that transform.
    const scale = row.getBoundingClientRect().width / row.offsetWidth;
    frames.push({
      width: list.clientWidth, height: list.clientHeight, scrollWidth: list.scrollWidth, scrollHeight: list.scrollHeight,
      content: list.firstElementChild.offsetHeight, summary: text.clientWidth,
      firstLine: Math.round(range.getClientRects()[0].width / scale),
      details: rows.map(b => b.querySelector(".line-clamp-2").parentElement.nextElementSibling.offsetLeft),
    });
  }
  return frames;
}

async function exercise(browser, theme, copies) {
  const context = await browser.newContext({ viewport, offline: true, serviceWorkers: "block", locale: "zh-CN" });
  const errors = [];
  await context.route("**/*", route => {
    const url = route.request().url();
    const path = url.slice(origin.length);
    if (url.startsWith(origin) && /^(index\.html|assets\/[\w.-]+)$/.test(path)) return route.fulfill({ path: join(dist, path) });
    errors.push("Unexpected request");
    return route.abort();
  });
  const page = await context.newPage();
  page.setDefaultTimeout(10000);
  page.on("pageerror", e => errors.push(e.message));
  const episodes = Array.from({ length: summaries.length * copies }, (_, index) => ({
    index, episode: String(49 + index), name: `第 ${49 + index} 集`, rawState: "completed",
    stateLabel: "已完成", detail: summaries[index % summaries.length],
  }));
  await page.addInitScript(host, { version, theme, episodes });
  await page.goto(origin + "index.html");
  await page.locator("nav button").filter({ hasText: "进度与日志" }).click();
  const list = page.locator('main .studio-scroll:has(button[aria-haspopup="dialog"])');
  const details = list.getByText("详情", { exact: true });
  const ready = async () => {
    await list.locator("button[data-glass-ready] > canvas").nth(1).waitFor();
    await page.waitForTimeout(600);
    assert.equal(await page.evaluate(() => document.documentElement.classList.contains("dark")), theme === "dark");
  };
  const check = async (label, count = 8) => {
    const frames = await list.evaluate(measure, count);
    const distinct = [...new Set(frames.map(f => JSON.stringify(f)))];
    const f = frames[0];
    console.log(theme, label, count, "frames", distinct.length, "layouts", f.width, f.height, f.summary, f.scrollHeight);
    assert.equal(distinct.length, 1, label + " layout changed " + distinct.slice(0, 3).join(" / "));
    assert.equal(f.scrollWidth, f.width, label + " horizontal overflow");
    assert.ok(Math.abs(f.scrollHeight - Math.max(f.height, f.content)) <= 1, label + " extra vertical overflow");
    return f;
  };
  const open = async index => {
    await details.nth(index).click();
    const drawer = page.locator(".studio-sheet");
    await drawer.getByText(episodes[index].name, { exact: true }).waitFor();
    await drawer.getByText(episodes[index].detail, { exact: true }).waitFor();
    await page.keyboard.press("Escape");
    await drawer.waitFor({ state: "detached" });
  };
  await ready();
  const initial = await check("idle", 17);
  if (copies === 1) {
    assert.equal(initial.scrollHeight, initial.height);
    await details.nth(1).hover();
    assert.deepEqual(await check("hover"), initial);
    await open(1);
    await page.getByRole("radio", { name: /实时日志/ }).click();
    await page.locator(".surface-terminal").waitFor();
    await page.getByRole("radio", { name: /分集状态/ }).click();
    await ready();
    assert.deepEqual(await check("return"), initial);
    const fit = viewport.height - initial.height + initial.content;
    for (const [width, height] of [[1179, 759], [1181, 761], [1180, fit - 2], [1180, fit + 2], [1180, 760]]) {
      await page.setViewportSize({ width, height });
      await page.waitForTimeout(200);
      const f = await check(`${width}×${height}`);
      if (height === fit - 2) assert.ok(f.scrollHeight > f.height);
      if (height === fit + 2) assert.equal(f.scrollHeight, f.height);
    }
    // Emulate display scaling at a fixed physical window size, then restore it.
    const session = await context.newCDPSession(page);
    for (const scale of [1.25, 1]) {
      await session.send("Emulation.setDeviceMetricsOverride", {
        width: viewport.width / scale, height: viewport.height / scale, deviceScaleFactor: scale, mobile: false,
      });
      await page.waitForTimeout(350);
      assert.equal(await page.evaluate(() => devicePixelRatio), scale);
      const f = await check(`scale ×${scale}`);
      if (scale === 1) assert.deepEqual(f, initial);
    }
  } else {
    assert.ok(initial.scrollHeight > initial.height);
    await list.hover();
    await page.mouse.wheel(0, initial.scrollHeight);
    await page.waitForFunction(el => el.scrollTop + el.clientHeight >= el.scrollHeight - 1, await list.elementHandle());
    await check("bottom");
    await open(episodes.length - 1);
    assert.ok(await list.evaluate(el => el.scrollTop > 0));
  }
  assert.deepEqual(errors, []);
  await context.close();
}

(async () => {
  // Playwright hides scrollbars by default, which masks the layout feedback loop.
  const browser = await chromium.launch({ headless: true, executablePath: process.env.EDGE_BIN,
    ignoreDefaultArgs: ["--hide-scrollbars"], args: ["--disable-background-networking", "--disable-sync",
      "--disable-component-update", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--enable-webgl"] });
  try {
    await exercise(browser, "dark", 1);
    await exercise(browser, "light", 4);
  } finally {
    await browser.close();
  }
})().catch(err => { console.error(err); process.exitCode = 1; });
