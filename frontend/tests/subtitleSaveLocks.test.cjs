// Exercise the real hook, results, selection and confirmation controls against an offline host.
const { test } = require("node:test");
const assert = require("node:assert/strict");
const { createFixture, propsOf, act } = require("./workspaceRc20.fixture.cjs");
const host = "subtitle_workspace";
const ok = data => ({ ok: true, busy: false, data: structuredClone(data) });
const first = { project_id: "stable", source_timeline_id: "tl", timeline_id: "copy", job_id: "original",
  stage: "endframe", message: "请核对候选副本。" };
const second = { ...first, job_id: "another", timeline_id: "copy2", stage: "subtitle" };
const item = (ep_key, timeline_id, result = {}) => ({ ep_key, timeline_id, timeline_name: "同名", result,
  status: "review", fps: 25, plan: { endframe: { freeze_duration: 10 } }, audit: {}, can_commit_subtitle: true,
  can_edit_subtitle: true, can_retry_endframe: true, subtitle_writeback: { writable_cues: 3 } });
const makeJob = (job_id, episodes, project_id = "stable") => ({ job_id, episodes, project_id, project_name: "同名工程",
  status: "review", kind: "pipeline" });
function original(lock) {
  return makeJob(lock.job_id, [item("1", lock.source_timeline_id, {
    subtitle: lock.stage === "endframe" ? { written_cues: 4, timeline_id: "known" } : undefined,
    save_unconfirmed: { stage: lock.stage, timeline_name: "候选副本", timeline_id: lock.timeline_id, message: lock.message } })]);
}
const text = el => Array.isArray(el) ? el.map(text).join("") : el?.props ? text(el.props.children) :
  typeof el === "string" || typeof el === "number" ? String(el) : "";
const ctl = (tree, label) => propsOf(tree, p => p.children === label);
const click = props => act(async () => { assert.ok(!props.disabled); await props.onClick(); });
const selectAuto = s => act(async () => propsOf(s.view, p => p.label === "生成后自动写入").onCheckedChange(true));
const start = s => propsOf(s.dock, p => Array.isArray(p.children) && p.children.includes("开始制作"));
const auto = (timeline, project = "stable") => ({ auto_write: true, timelines: [timeline], project_id: project });
const query = s => s.calls.filter(c => c[1] === "acknowledge_save");

async function mount(t, { page = ["draft", "original"], locks = [first], project = "stable", jobs = {} } = {}) {
  const s = createFixture({ probeResults: true });
  t.after(() => s.dispose());
  s.locks = locks;
  s.overview.project_id = project;
  s.overview.project_name = "同名工程";
  s.overview.timelines.push(...["copy", "clean", "copy2"].map(id => ({ ...s.overview.timelines[0], id })));
  s.jobs = { original: original(first), another: original(second),
    draft: makeJob("draft", [item("1", "tl"), item("2", "copy"), item("3", "clean")], project), ...jobs };
  s.snapshot = job_id => ({ ...s.jobs[job_id], save_unconfirmed_locks: s.locks });
  s.poll = id => ok({ job: s.snapshot(id), events: [], save_unconfirmed_locks: s.locks });
  s.complete = (lock, patch = {}) => {
    const ep = s.jobs[lock.job_id].episodes[0];
    const { message, related_timeline_ids, ...identity } = lock;
    ep.status = "cancelled";
    ep.result.save_acknowledged = { ...identity, evidence: ep.result.save_unconfirmed,
      acknowledged_at: "2026-12-29T09:00:00+00:00", ...patch };
    delete ep.result.save_unconfirmed;
    s.locks = s.locks.filter(row => row.job_id !== lock.job_id);
    return ok(s.snapshot(lock.job_id));
  };
  s.onConfirm = () => s.complete(first);
  s.onOverview = () => ok({ ...s.overview, save_unconfirmed_locks: s.locks });
  s.api[host] = async (action, payload) => {
    if (action === "recent") return ok({ jobs: page.map(job_id => ({ job_id, status: "review", kind: "pipeline" })),
      save_unconfirmed_locks: s.locks });
    if (action === "overview") return s.onOverview();
    if (action === "poll") return s.poll(payload.job_id);
    if (action === "acknowledge_save") return s.onConfirm(payload);
    if (action === "commit") return ok(s.snapshot(payload.job_id));
    if (action === "start") return ok(s.snapshot("draft"));
    throw new Error("Unexpected " + action);
  };
  await s.mount();
  await s.switch("subtitle-tail");
  return s;
}

for (const page of [["draft", "original"], ["draft"]]) test(`cold start locks before opening history: ${page}`, async t => {
  const s = await mount(t, { page });
  assert.equal(s.count(host, "poll"), 1);
  assert.equal(s.sub.job.job_id, "draft");
  assert.match(text(s.view), /stable.*原任务 original.*ID tl.*ID copy/);
  await selectAuto(s);
  assert.equal(start(s).disabled, true);
  for (const id of ["tl", "copy"]) await assert.rejects(s.sub.fetch("start", auto(id)), /待人工确认/);
  for (const action of ["retry", "save_cue", "adjust_tail"]) {
    await assert.rejects(s.sub.fetch(action, { job_id: "draft", episode: "2" }), /待人工确认/);
    assert.equal(s.count(host, action), 0);
  }
  await assert.rejects(s.sub.fetch("commit", { job_id: "draft", episodes: ["1", "3"], force: true }), /待人工确认/);
  assert.equal(s.count(host, "commit"), 0);
  assert.equal(s.count(host, "start"), 0);
  for (const label of ["写入可用字幕", "写入尾帧"]) await click(ctl(s.results, label));
  assert.deepEqual(s.calls.filter(c => c[1] === "commit").map(c => c[2].episodes), [["3"], ["3"]]);
  await act(async () => s.sub.setTimelines(["clean"]));
  assert.equal(start(s).disabled, false);
  await click(start(s));
  assert.equal(s.count(host, "start"), 1);
  await click(ctl(s.view, "打开原任务核对"));
  assert.equal(s.sub.job.job_id, "original");
  await act(async () => s.sub.openJob("draft"));
  await assert.rejects(s.sub.fetch("commit", { job_id: "draft", episodes: ["1"] }), /待人工确认/);
});

test("stable project IDs distinguish identical names and timeline IDs", async t => {
  const s = await mount(t, { project: "other" });
  await selectAuto(s);
  assert.equal(start(s).disabled, false);
  await click(start(s));
  await click(ctl(s.results, "写入可用字幕"));
  assert.deepEqual(s.calls.find(c => c[1] === "commit")[2].episodes, ["1", "2", "3"]);
  assert.doesNotMatch(text(s.view), /原任务 original/);
  await act(async () => s.sub.openJob("original"));
  assert.match(text(s.view), /请切回原工程/);
  assert.equal(ctl(s.view, "人工核对保存状态").disabled, true);
  assert.equal(query(s).length, 0);
});

test("missing, malformed, failed and stale catalog reads cannot release a protected draft", async t => {
  const s = await mount(t);
  const valid = s.onOverview;
  for (const response of [ok(s.overview), ok({ ...s.overview, save_unconfirmed_locks: [{}] }),
    { ok: false, busy: false, error: "读取失败" }]) {
    s.onOverview = () => response;
    await act(async () => s.sub.refresh());
    assert.equal(s.sub.saveLocks.length, 1);
    await assert.rejects(s.sub.fetch("start", auto("tl")));
    await assert.rejects(s.sub.fetch("commit", { job_id: "draft", episodes: ["1"] }));
  }
  const delayed = Promise.withResolvers();
  s.onOverview = () => delayed.promise;
  let pending;
  await act(async () => { pending = s.sub.refresh(); });
  s.onOverview = valid;
  await act(async () => s.sub.refresh());
  await act(async () => { delayed.resolve(ok({ ...s.overview, save_unconfirmed_locks: [] })); await pending; });
  await assert.rejects(s.sub.fetch("start", auto("copy")), /待人工确认/);
  assert.equal(s.count(host, "commit"), 0);
});

const confirmButton = s => ctl(s.view, "确认终止本集并解除此项保护");
async function prepare(s) {
  await click(ctl(s.view, "人工核对保存状态"));
  const group = propsOf(s.view, p => p["aria-label"] === "确认解除单条保护");
  const box = propsOf(group.children, p => p.type === "checkbox");
  assert.equal(box.checked, false);
  assert.equal(confirmButton(s).disabled, true);
  await act(async () => box.onChange({ currentTarget: { checked: true } }));
  return confirmButton(s);
}

test("cancel is the default; one explicit acknowledgement terminates only the original episode", async t => {
  const s = await mount(t, { page: ["original"] });
  await click(ctl(s.view, "人工核对保存状态"));
  assert.equal(ctl(s.view, "取消").autoFocus, true);
  await act(async () => confirmButton(s).onClick());
  await click(ctl(s.view, "取消"));
  assert.equal(query(s).length, 0);
  await click(await prepare(s));
  const { message, ...identity } = first;
  assert.deepEqual(query(s).map(c => c[2]), [{ ...identity, confirmed: true }]);
  assert.equal(s.sub.saveLocks.length, 0);
  assert.match(text(s.results), /已核对终止/);
  assert.match(text(s.results), /已写入 4 条字幕/);
  assert.doesNotMatch(text(s.results), /尾帧已制作|已保存|重试本集|重试尾帧/);
  await act(async () => s.sub.openJob("original"));
  await assert.rejects(s.sub.fetch("retry", { job_id: "original", episode: "1" }));
  await act(async () => s.sub.openJob("draft"));
  await click(ctl(s.results, "写入尾帧"));
  assert.deepEqual(s.calls.find(c => c[1] === "commit")[2].episodes, ["1", "2", "3"]);
  assert.equal(s.count(host, "start"), 0);
  assert.equal(s.count(host, "retry"), 0);
});

for (const outcome of ["lost", "mismatch", "cancelled", "failed"]) test(`acknowledgement recovery: ${outcome}`, async t => {
  const s = await mount(t, { page: ["original"], locks: [first, second] });
  s.onConfirm = () => {
    if (outcome === "failed") return { ok: false, busy: false, error: "原工程已切换" };
    s.complete(first, outcome === "mismatch" ? { timeline_id: "wrong" } : {});
    if (outcome === "cancelled") delete s.jobs.original.episodes[0].result.save_acknowledged;
    throw new Error("回执丢失");
  };
  await click(await prepare(s));
  assert.equal(query(s).length, 1);
  assert.equal(s.count(host, "poll"), 2);
  assert.equal(s.sub.saveLocks.some(row => row.job_id === "original"), outcome !== "lost");
  assert.ok(s.sub.saveLocks.some(row => row.job_id === "another"));
  assert.equal(text(s.results).includes("已核对终止"), outcome === "lost");
  await assert.rejects(s.sub.fetch("start", auto("tl")), /待人工确认/);
  assert.equal(s.count(host, "start"), 0);
  assert.equal(s.count(host, "commit"), 0);
});

// Public fields from the isolated SQLite / WorkspaceActions receipt. In particular,
// there is no save_unconfirmed sibling, and Python emits six fractional digits.
const job_id = "job_bbc5aff17067";
const evidence = { timeline_id: "target", timeline_name: "原输出", stage: "subtitle", message: "请先人工核对。" };
const receipt = { project_id: "p", source_timeline_id: "source", timeline_id: "target", job_id, stage: "subtitle",
  acknowledged_at: "2026-12-29T08:48:35.680514+00:00", evidence };
const reviewed = { ...item("1", "source", { save_acknowledged: receipt }), timeline_name: "旧名称", status: "cancelled",
  error: "已由用户人工核对，本集已终止，不再写入。", can_edit_subtitle: false, can_commit_subtitle: false, can_retry_endframe: false };
const actualJob = { ...makeJob(job_id, [reviewed], "p"), status: "cancelled", save_unconfirmed_locks: [] };

for (const lost of [false, true]) test(`WorkspaceActions receipt is read-only after ${lost ? "lost response" : "cold restart"}`, async t => {
  const { evidence: originalEvidence, acknowledged_at, ...identity } = receipt;
  const lock = { ...identity, message: originalEvidence.message };
  const pending = makeJob(job_id, [item("1", "source", { save_unconfirmed: originalEvidence })], "p");
  const s = await mount(t, { project: "p", page: [job_id], locks: lost ? [lock] : [],
    jobs: { [job_id]: lost ? pending : actualJob } });
  if (lost) {
    s.onConfirm = () => {
      s.jobs[job_id] = actualJob;
      s.locks = [];
      throw new Error("回执丢失");
    };
    await click(await prepare(s));
    assert.equal(s.count(host, "poll"), 2);
  }
  for (const reopen of [false, true]) {
    if (reopen) {
      await act(async () => s.sub.openJob("draft"));
      await act(async () => s.sub.openJob(job_id));
    }
    assert.match(text(s.results), /旧名称已核对终止.*字幕已人工核对，本集已终止.*目标 ID target/);
    assert.ok(text(s.results).includes(acknowledged_at));
    assert.doesNotMatch(text(s.results), /已保存|已写入|尾帧已制作|重试本集|重试尾帧|待人工确认/);
    assert.doesNotMatch(text(s.view), /解除此项保护|人工核对保存状态/);
    assert.equal(s.sub.saveLocks.length, 0);
    for (const action of ["retry", "adjust_tail", "save_cue", "commit"]) {
      await assert.rejects(s.sub.fetch(action, { job_id, episode: "1", episodes: ["1"] }));
      assert.equal(s.count(host, action), 0);
    }
  }
  assert.equal(query(s).length, Number(lost));
  assert.equal(s.count(host, "start"), 0);
});

test("a multi-episode job stays in review with a different lock while the acknowledged episode stays terminal", async t => {
  const remaining = { ...second, job_id, project_id: "p", source_timeline_id: "other-source" };
  const other = { ...original(remaining).episodes[0], ep_key: "2" };
  const job = makeJob(job_id, [reviewed, other, item("3", "clean")], "p");
  const s = await mount(t, { project: "p", page: [job_id], locks: [remaining], jobs: { [job_id]: job } });
  assert.match(text(s.results), /已核对终止.*待人工确认/);
  assert.match(text(s.dock), /1 集待人工确认/);
  await click(ctl(s.results, "写入可用字幕"));
  assert.deepEqual(s.calls.find(c => c[1] === "commit")[2].episodes, ["3"]);
  assert.deepEqual(s.sub.saveLocks, [remaining]);
  await assert.rejects(s.sub.fetch("start", auto("other-source", "p")), /待人工确认/);
});

test("ordinary cancellation is retryable and never an acknowledgement", async t => {
  const ordinary = { ...reviewed, result: {}, error: "用户停止" };
  const s = await mount(t, { project: "p", page: [job_id], locks: [], jobs: { [job_id]: makeJob(job_id, [ordinary], "p") } });
  assert.match(text(s.results), /重试本集/);
  assert.doesNotMatch(text(s.results), /已核对终止|已人工核对/);
});

test("an empty history still exposes protection; Escape and cancelled callbacks do not acknowledge", async t => {
  const s = await mount(t, { page: [] });
  assert.equal(s.count(host, "poll"), 0);
  await assert.rejects(s.sub.fetch("start", auto("tl")), /待人工确认/);
  await click(ctl(s.view, "打开原任务核对"));
  const old = await prepare(s);
  await act(async () => propsOf(s.view, p => p["aria-label"] === "确认解除单条保护").onKeyDown({ key: "Escape" }));
  await click(old);
  await assert.rejects(s.sub.fetch("acknowledge_save", { ...first, confirmed: true }));
  await act(async () => s.sub.openJob("draft"));
  await assert.rejects(s.sub.fetch("start", auto("known")), /待人工确认/);
  assert.equal(query(s).length, 0);
});

for (const outcome of ["wrong episode", "invalid evidence", "wrong stage", "invalid timestamp"]) test(`no release for ${outcome}`, async t => {
  const s = await mount(t, { page: ["original"] });
  s.onConfirm = () => {
    s.complete(first);
    const ep = s.jobs.original.episodes[0];
    const ack = ep.result.save_acknowledged;
    if (outcome === "wrong episode") ep.ep_key = "2";
    if (outcome === "invalid evidence") delete ack.evidence;
    if (outcome === "wrong stage") ack.stage = "subtitle";
    if (outcome === "invalid timestamp") ack.acknowledged_at = "yesterday";
    return ok(s.snapshot("original"));
  };
  await click(await prepare(s));
  assert.equal(s.count(host, "poll"), 2);
  assert.equal(query(s).length, 1);
  assert.deepEqual(s.sub.saveLocks, [{ ...first, related_timeline_ids: ["known"] }]);
  assert.doesNotMatch(text(s.results), /已核对终止/);
  await assert.rejects(s.sub.fetch("start", auto("copy")));
});

// Regression from the pipeline probe: tl -> confirmed (subtitle) -> tail (unconfirmed).
const pipeline = { ...first, job_id: "job_pipeline", timeline_id: "tail", related_timeline_ids: ["confirmed"] };
const tailDraft = project => ({ ...makeJob("draft", [item("4", "confirmed"), item("5", "clean"),
  item("6", "other", { subtitle: { timeline_id: "confirmed" } })], project), kind: "endframe" });
async function selectTail(s) {
  s.overview.timelines.push({ ...s.overview.timelines[0], id: "confirmed", name: "字幕_片段一", kit_output: true });
  await act(async () => s.sub.refresh());
  await click(ctl(s.view, "显示工具生成的时间线"));
  await act(async () => {
    s.sub.setForm(form => ({ ...form, mode: "endframe" }));
    s.sub.setTimelines(["confirmed"]);
  });
  await selectAuto(s);
}

test("cold pipeline lock protects the actual tail input before opening history; one acknowledgement releases only its IDs", async t => {
  const source = original(pipeline);
  const ep = source.episodes[0];
  ep.ep_key = "4";
  ep.result.subtitle = { timeline_id: "confirmed", timeline_name: "字幕_片段一", restore_warning: "已保存，原夹恢复失败" };
  const other = { ...second, related_timeline_ids: ["still-locked"] };
  const s = await mount(t, { page: ["draft"], locks: [pipeline, other], jobs: { draft: tailDraft("stable"), job_pipeline: source } });
  await selectTail(s);
  assert.equal(s.count(host, "poll"), 1);
  assert.equal(s.sub.saveLocks.length, 2);
  assert.match(text(s.view), /关联底片 字幕_片段一（ID confirmed）/);
  assert.equal(start(s).disabled, true);
  await act(async () => start(s).onClick());
  for (const id of ["tl", "tail", "confirmed"]) {
    await assert.rejects(s.sub.fetch("start", { ...auto(id), kind: "endframe" }), /待人工确认/);
  }
  for (const key of ["4", "6"]) await assert.rejects(s.sub.fetch("commit", {
    job_id: "draft", stage: "endframe", episodes: [key] }), /待人工确认/);
  assert.equal(s.count(host, "start"), 0);
  assert.equal(s.count(host, "commit"), 0);
  await click(ctl(s.results, "写入尾帧"));
  assert.deepEqual(s.calls.find(c => c[1] === "commit")[2].episodes, ["5"]);
  await click(ctl(s.view, "打开原任务核对"));
  s.onConfirm = () => s.complete(pipeline);
  await click(await prepare(s));
  assert.deepEqual(query(s).map(c => c[2]), [{ project_id: "stable", source_timeline_id: "tl", timeline_id: "tail",
    job_id: "job_pipeline", stage: "endframe", confirmed: true }]);
  assert.match(text(s.results), /原夹恢复失败.*已核对终止.*字幕_片段一/);
  assert.doesNotMatch(text(s.results), /尾帧已制作|重试尾帧/);
  assert.deepEqual(s.sub.saveLocks, [other]);
  await assert.rejects(s.sub.fetch("start", auto("tl")), /待人工确认/);
  await assert.rejects(s.sub.fetch("start", auto("still-locked")), /待人工确认/);
  await assert.rejects(s.sub.fetch("retry", { job_id: "job_pipeline", episode: "4" }));
  await act(async () => s.sub.openJob("draft"));
  assert.equal(start(s).disabled, false);
  assert.equal(s.count(host, "start"), 0);
  await click(ctl(s.results, "写入尾帧"));
  assert.deepEqual(s.calls.filter(c => c[1] === "commit").at(-1)[2].episodes, ["4", "5", "6"]);
});

test("other project may submit the same tail input ID manually and automatically", async t => {
  const s = await mount(t, { page: ["draft"], locks: [pipeline], project: "B", jobs: { draft: tailDraft("B") } });
  await selectTail(s);
  await click(ctl(s.results, "写入尾帧"));
  assert.deepEqual(s.calls.find(c => c[1] === "commit")[2].episodes, ["4", "5", "6"]);
  await click(start(s));
  const request = s.calls.find(c => c[1] === "start")[2];
  assert.deepEqual(request.timelines, ["confirmed"]);
  assert.equal(request.project_id, "B");
  assert.equal(request.kind, "endframe");
  assert.equal(request.auto_write, true);
});

test("an older or malformed projection cannot shrink previously known related IDs", async t => {
  const s = await mount(t, { page: ["draft"], locks: [pipeline], jobs: { draft: tailDraft("stable") } });
  const { related_timeline_ids, ...legacy } = pipeline;
  for (const row of [legacy, { ...legacy, related_timeline_ids: [null] }, { ...legacy, related_timeline_ids: [] }]) {
    s.locks = [row];
    await act(async () => s.sub.refresh());
    await assert.rejects(s.sub.fetch("start", auto("confirmed")));
    await assert.rejects(s.sub.fetch("commit", { job_id: "draft", stage: "endframe", episodes: ["4"] }));
  }
  assert.equal(s.count(host, "start") + s.count(host, "commit"), 0);
});

test("a later stale ordinary cancellation cannot revive an acknowledged episode", async t => {
  const s = await mount(t, { project: "p", page: [job_id], locks: [], jobs: { [job_id]: actualJob } });
  s.jobs[job_id] = { ...actualJob, episodes: [{ ...reviewed, result: {}, error: "已停止" }] };
  await act(async () => s.sub.openJob(job_id));
  assert.match(text(s.results), /已核对终止/);
  await assert.rejects(s.sub.fetch("retry", { job_id, episode: "1" }));
  assert.equal(s.count(host, "retry"), 0);
});

test("switching projects invalidates a checked confirmation before dispatch", async t => {
  const s = await mount(t, { page: ["original"] });
  const stale = await prepare(s);
  s.overview.project_id = "other";
  await act(async () => s.sub.refresh());
  await click(stale);
  assert.equal(query(s).length, 0);
  assert.equal(s.sub.saveLocks.length, 1);
});
