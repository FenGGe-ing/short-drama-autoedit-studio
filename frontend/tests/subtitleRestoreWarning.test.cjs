// Real React workspace, poll cursor and result elements; only the host is simulated.
const { test } = require("node:test");
const assert = require("node:assert/strict");
const { createFixture, propsOf, act } = require("./workspaceRc20.fixture.cjs");

const subtitle = { timeline_name: "字幕副本", written_cues: 5, review_markers: 1 };
const tail = { timeline_name: "尾帧副本" };
const subtitleWarning = "时间线「字幕副本」已保存，请勿重复写入。未能恢复原媒体夹。";
const tailWarning = "时间线「尾帧副本」已保存，请勿重复写入。未能恢复播放位置。";
const episode = (key, result, extra = {}) => ({
  ep_key: key, timeline_name: "原时间线" + key, status: "completed", result,
  fps: 25, audit: {}, plan: { endframe: {} }, can_edit_subtitle: true,
  can_commit_subtitle: false, can_retry_endframe: false,
  subtitle_writeback: { writable_cues: 5, pending_changes: false }, ...extra,
});
const job = (id, episodes) => ({ job_id: id, kind: "pipeline", status: "completed", episodes });
const text = node => Array.isArray(node) ? node.map(text).join("") : node?.props ? text(node.props.children) :
  typeof node === "string" || typeof node === "number" ? String(node) : "";
const warningText = s => text(propsOf(s.results, p => p["aria-label"] === "写入后恢复提醒").children);
const noWrite = s => {
  // Inspect clickable controls, not adjacent labels like “待复核 / 写入” and “尾帧已制作”.
  assert.throws(() => propsOf(s.results, p => p.onClick &&
    /^(写入可用字幕|写入尾帧|重试本集|重试尾帧)$/.test(text(p.children).trim())), /Control not found/);
  for (const action of ["start", "commit", "retry"]) assert.equal(s.count("subtitle_workspace", action), 0);
};

async function open(t, jobs, events = []) {
  const s = createFixture({ probeResults: true });
  t.after(() => s.dispose());
  const fallback = s.api.subtitle_workspace;
  s.api.subtitle_workspace = async (action, payload) => {
    if (action === "recent") return { ok: true, busy: false, data: { jobs } };
    if (action === "poll") {
      const current = jobs.find(item => item.job_id === payload.job_id);
      return { ok: true, busy: current.status === "running", data: {
        job: structuredClone(current), events: events.filter(event => event.seq > payload.after),
      } };
    }
    return fallback(action, payload);
  };
  await s.mount();
  await s.switch("subtitle-tail");
  return s;
}

test("old completed results and blank warnings show normal output without a warning panel", async t => {
  const s = await open(t, [job("old", [episode("1", { subtitle, endframe: tail }),
    episode("2", { subtitle: { ...subtitle, restore_warning: "  " } })])]);
  assert.match(text(s.results), /已写入 5 条字幕 · 字幕副本/);
  assert.match(text(s.results), /尾帧已制作 · 尾帧副本/);
  assert.doesNotMatch(text(s.results), /未能完全恢复|请勿重复写入/);
  noWrite(s);
});

test("subtitle and tail warnings persist across selection, refresh and history without any events", async t => {
  const warned = job("warned", [episode("1", { subtitle }), episode("2", {
    subtitle: { ...subtitle, restore_warning: subtitleWarning }, endframe: { ...tail, restore_warning: tailWarning },
  })]);
  const s = await open(t, [warned, job("old", [episode("2", { subtitle })])]);
  const expected = warningText(s);
  assert.ok(expected.includes("原时间线2 · 字幕：" + subtitleWarning));
  assert.ok(expected.includes("原时间线2 · 尾帧：" + tailWarning));
  assert.equal(expected.match(/请勿重复写入/g).length, 2);
  await act(async () => propsOf(s.results, p => p["aria-pressed"] === false).onClick());
  await act(async () => s.sub.refresh());
  await s.switch("assets");
  await s.switch("subtitle-tail");
  assert.equal(warningText(s), expected);
  await act(async () => s.sub.openJob("old"));
  assert.doesNotMatch(text(s.results), /未能完全恢复|请勿重复写入/);
  await act(async () => s.sub.openJob("warned"));
  assert.equal(warningText(s), expected);
  noWrite(s);
});

test("same-poll later progress and a subsequent tail write cannot replace a saved warning", async t => {
  const first = episode("1", { subtitle: { ...subtitle, restore_warning: subtitleWarning } });
  const current = { ...job("batch", [first, episode("2", {}, { status: "committing" })]), status: "running" };
  const events = [
    { seq: 1, stage: "restore_warning", ep_key: "1", message: subtitleWarning },
    { seq: 2, stage: "subtitle_commit", ep_key: "2", message: "写入并回读可用字幕。" },
  ];
  const s = await open(t, [current], events);
  assert.equal(s.sub.message, events[1].message);
  assert.ok(warningText(s).includes(subtitleWarning));
  first.result.endframe = tail;
  current.episodes[1] = episode("2", { subtitle, endframe: { ...tail, restore_warning: tailWarning } });
  current.status = "completed";
  events.push({ seq: 3, stage: "endframe", ep_key: "2", message: "后续进度" });
  await s.fire(300);
  assert.equal(s.sub.message, "后续进度");
  assert.ok(warningText(s).includes("原时间线1 · 字幕：" + subtitleWarning));
  assert.ok(warningText(s).includes("原时间线2 · 尾帧：" + tailWarning));
  noWrite(s);
});

test("tail-only review shows the saved notice even if the reason alone is supplied", async t => {
  const current = job("tail", [episode("1", { endframe: { ...tail, restore_warning: "工程已切换。" } },
    { status: "review", plan: { endframe: { freeze_duration: 10 } }, can_edit_subtitle: false })]);
  const s = await open(t, [{ ...current, kind: "endframe", status: "review" }]);
  assert.match(warningText(s), /原时间线1 · 尾帧：已保存，请勿重复写入。工程已切换。/);
  noWrite(s);
});

test("the warning does not add the saved episode to a different episode's explicit write", async t => {
  const current = job("partial", [episode("1", { subtitle: { ...subtitle, restore_warning: subtitleWarning } }),
    episode("2", {}, { status: "review", can_commit_subtitle: true })]);
  const s = await open(t, [{ ...current, kind: "subtitles", status: "review" }]);
  const before = warningText(s);
  const submit = propsOf(s.results, p => p.children === "写入可用字幕");
  assert.equal(submit.disabled, false);
  assert.equal(s.count("subtitle_workspace", "commit"), 0);
  s.api.subtitle_workspace = async action => action === "commit" ? { ok: true, busy: false, data: s.sub.job }
    : { ok: true, busy: false, data: s.overview };
  await act(async () => { await submit.onClick(); });
  assert.deepEqual(s.calls.filter(c => c[1] === "commit").map(c => c[2]),
    [{ job_id: "partial", episodes: ["2"], stage: "subtitle" }]);
  assert.equal(warningText(s), before);
});

const uncertain = (stage, extra = {}) => {
  const save = { stage, timeline_id: "candidate", timeline_name: "候选时间线", message: "工程切换，保存结果无法核实。" };
  return episode("1", { save_unconfirmed: save }, { status: "review", error: save.message, timeline_id: "tl",
    plan: { endframe: { freeze_duration: 10, frame_probe: { black_frame_warning: true } } }, ...extra });
};
const review = (...episodes) => ({ ...job("review", episodes), status: "review" });
const manualText = s => text(propsOf(s.results, p => p["aria-label"] === "保存结果待人工确认").children);

test("an unconfirmed subtitle is not a saved warning, even after refresh and reopening history", async t => {
  const s = await open(t, [review(uncertain("subtitle")), job("old", [episode("1", { subtitle })])],
    [{ seq: 1, message: "另一个步骤已完成" }]);
  const notice = manualText(s);
  assert.match(notice, /待人工确认.*勿重复写入.*原时间线1 · 字幕：候选时间线（ID candidate）/);
  assert.equal(text(s.results).split("工程切换，保存结果无法核实。").length, 2);
  assert.doesNotMatch(text(s.results), /已保存|已写入|尾帧已制作|未能完全恢复|待复核 \/ 写入/);
  assert.match(text(s.dock), /1 集待人工确认/);
  assert.throws(() => propsOf(s.results, p => p.episode?.ep_key === "1"), /Control not found/);
  noWrite(s);
  await act(async () => s.sub.refresh());
  await act(async () => s.sub.openJob("old"));
  assert.doesNotMatch(text(s.results), /待人工确认/);
  await act(async () => s.sub.openJob("review"));
  assert.equal(manualText(s), notice);
  noWrite(s);
});

test("unconfirmed tail retains the earlier confirmed subtitle but blocks continuation and stale retry flags", async t => {
  const item = uncertain("endframe", { can_commit_subtitle: true, can_retry_endframe: true });
  item.result.subtitle = { ...subtitle, restore_warning: subtitleWarning };
  const s = await open(t, [review(item)]);
  assert.match(manualText(s), /原时间线1 · 尾帧：候选时间线/);
  assert.doesNotMatch(manualText(s), /已保存/);
  assert.ok(warningText(s).includes(subtitleWarning));
  assert.match(text(s.results), /已写入 5 条字幕/);
  assert.doesNotMatch(text(s.results), /尾帧已制作/);
  noWrite(s);
  for (const [action, params] of [["commit", {}], ["commit", { episodes: [] }],
    ["commit", { stage: "endframe", episodes: ["1"], force: true }], ["retry", { episode: "1" }],
    ["adjust_tail", { episode: "1", offset: 1 }], ["save_cue", { episode: "1" }]]) {
    await assert.rejects(s.sub.fetch(action, { job_id: "review", ...params }), /待人工确认/);
    assert.equal(s.count("subtitle_workspace", action), 0);
  }
});

test("a stale batch cannot include a newly uncertain write; both fresh batches keep other eligible episodes", async t => {
  const current = review(episode("1", {}, { status: "review", can_commit_subtitle: true }),
    episode("2", {}, { status: "review", can_commit_subtitle: true }), episode("3", { subtitle }, { status: "review" }));
  const s = await open(t, [current]);
  const old = propsOf(s.results, p => p.children === "写入可用字幕");
  current.episodes[0] = uncertain("endframe", { can_commit_subtitle: true });
  current.episodes[0].result.subtitle = subtitle;
  await act(async () => s.sub.updateJob("review"));
  await act(async () => { await old.onClick(); });
  assert.match(s.sub.error, /待人工确认/);
  assert.equal(s.count("subtitle_workspace", "commit"), 0);
  const api = s.api.subtitle_workspace;
  s.api.subtitle_workspace = async (action, payload) => action === "commit" ? { ok: true, busy: false, data: s.sub.job }
    : api(action, payload);
  for (const label of ["写入可用字幕", "写入尾帧"]) {
    const button = propsOf(s.results, p => p.children === label);
    assert.equal(button.disabled, false);
    await act(async () => { await button.onClick(); });
  }
  assert.deepEqual(s.calls.filter(c => c[1] === "commit").map(c => c[2]), [
    { job_id: "review", episodes: ["2"], stage: "subtitle" },
    { job_id: "review", episodes: ["3"], stage: "endframe" },
  ]);
});

test("auto-write excludes unresolved sources and copies across history, not unrelated timelines", async t => {
  const item = uncertain("endframe");
  item.result.subtitle = { ...subtitle, timeline_id: "confirmed-sub" };
  const current = review(item);
  const s = await open(t, [current, job("other", [episode("1", { subtitle })])]);
  const start = () => propsOf(s.dock, p => Array.isArray(p.children) && p.children.includes("开始制作"));
  await act(async () => propsOf(s.view, p => p.label === "生成后自动写入").onCheckedChange(true));
  assert.equal(start().disabled, true);
  await act(async () => s.sub.openJob("other"));
  await act(async () => s.sub.refresh());
  assert.equal(start().disabled, true);
  for (const id of ["tl", "confirmed-sub", "candidate"]) {
    await assert.rejects(s.sub.fetch("start", { timelines: [id, "other"], auto_write: true }), /待人工确认/);
  }
  assert.equal(s.count("subtitle_workspace", "start"), 0);
  s.overview.timelines.push({ ...s.overview.timelines[0], id: "other" });
  await act(async () => s.sub.refresh());
  await act(async () => s.sub.setTimelines(["other"]));
  assert.equal(start().disabled, false);
  current.episodes = [episode("1", { subtitle, endframe: tail })];
  await act(async () => s.sub.openJob("review"));
  await act(async () => s.sub.setTimelines(["tl"]));
  assert.equal(start().disabled, false);
  assert.doesNotMatch(text(s.results), /待人工确认/);
});
